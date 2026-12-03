//! A small ONNX inference engine for the Pi 5 VideoCore VII GPU (wgpu on Vulkan/v3dv).
//!
//! At load time the graph is planned once: static shapes, GPU buffers, and one prepared
//! dispatch (pipeline + bind group + uniforms) per kernel launch. A frame is then one input
//! upload, one compute pass with every dispatch, and one readback. The commands of a frame never
//! change, so the next frame's are recorded while the GPU works on the current one; the input
//! and output buffers are mapped directly where the device allows it (no staging copies).
//!
//! Tensors live in one of these layouts:
//! * `Plain`: row-major in their logical (NCHW-style) shape. A plain [1,C,...] tensor may sit
//!   inside another tensor's buffer with its channels spread out (`Tens::cs`).
//! * `Img`: the model input, if it is a [1,<=3,H,W] image that only feeds convs: one `u32` per pixel
//!   with the channels as bytes, bordered with zeros like a blocked plane. The first conv unpacks
//!   it (value / 255), so the host uploads 8-bit pixels and never converts them to floats.
//! * `Blk`: a 4-D [1,C,H,W] tensor stored as [C/blk][H+2][row][blk]: planes of `blk` channels
//!   (8 in f16 mode, 4 in f32 mode: one block is always 16 bytes, one `vec4` for the kernels).
//!   Every plane has a row of zeros above and below the image and at least one block of zeros
//!   after each image row (`row` >= W + 1 blocks, a multiple of 4 so every row starts on a cache
//!   line). Convs read their padding from that border, so they need no bounds checks, and the 16
//!   pixels a QPU batch works on are 16 neighbouring blocks (4 cache lines) for every input
//!   block. Kernels only ever write image pixels, so the border stays zero (buffers start zeroed).
//!   A tensor may be a *view*: a run of planes inside a larger buffer (`off` = first channel).
//!
//! In f16 mode buffers hold IEEE halves, but the hot kernels (conv, pooling, matmul, softmax,
//! resize) bind them as `u32` words holding two halves each and compute in f32: that is what the
//! V3D does fastest (see shaders.rs). Only the generic copy / elementwise kernels use WGSL's `f16`.
//!
//! Every conv gets its own shader with all shapes baked in (shaders::Conv); identical layers share
//! one. The pipelines are compiled in parallel at load time (Mesa caches them on disk, so only the
//! first start of a model is slow).
//!
//! Planning runs twice. A dry pass (no GPU work) finds every tensor's shape and layout; then a
//! placement pass decides which blocked tensors can be written straight into the concat output
//! that will consume them, and which Split outputs are just views. Most Concat/Split copies vanish.
//! The same is done for plain tensors (plan_forward): a conv whose result is only wanted in plain
//! layout writes it that way itself, straight to its place in the Concat that collects it, and
//! applies a Sigmoid that follows that Concat. Every dispatch costs ~35 us in the kernel driver
//! on top of its work, so ops are fused into the conv kernels where possible (SiLU, residual Add,
//! Sigmoid), a Transpose feeding a MatMul is done by the MatMul kernel, and consecutive convs
//! share one kernel where their lanes allow it (`finish_ops`).
//!
//! Two subgraphs are recognised as a whole: an attention block runs in two dedicated kernels
//! (f16 mode; `attention`), and the box decode at the very end of a YOLO head is left to the CPU,
//! which does it on the read-back output (`find_decode`).
use crate::{onnx, shaders};
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use half::slice::HalfFloatSliceExt;
use wgpu::util::DeviceExt;

/// Host-side conversion of f32 data to the GPU storage format.
fn to_f16(data: &[f32]) -> Vec<half::f16> {
    let mut h = vec![half::f16::ZERO; data.len()];
    h.convert_from_f32_slice(data);
    h
}
fn to_bytes(data: &[f32], half: bool) -> Vec<u8> {
    let mut b: Vec<u8> = if half { bytemuck::cast_slice(&to_f16(data)).to_vec() } else { bytemuck::cast_slice(data).to_vec() };
    b.resize(b.len().div_ceil(16).max(1) * 16, 0);
    b
}
fn from_bytes(b: &[u8], n: usize, half: bool) -> Vec<f32> {
    let mut v = vec![0f32; n];
    if half {
        // through an aligned copy, so the conversion can run on whole slices (hardware f16 -> f32)
        let mut h = vec![half::f16::ZERO; n];
        bytemuck::cast_slice_mut::<half::f16, u8>(&mut h).copy_from_slice(&b[..2 * n]);
        h.convert_to_f32_slice(&mut v);
    } else { bytemuck::cast_slice_mut::<f32, u8>(&mut v).copy_from_slice(&b[..4 * n]); }
    v
}
/// `YVK_UBO` (default on): the conv kernels get their weights and biases as uniform buffers instead of
/// read-only storage buffers. Mesa reads both through the QPU's uniform stream, but its code for the uniform
/// buffer needs fewer registers: 15 kernels had spills before (V3D_DEBUG=shaderdb), 3 chains have a few left,
/// and most convs got 3-8% faster. v3dv also has 16 uniform-buffer bindings per shader next to its 8
/// storage-buffer ones: a fused kernel can then bind 8 tensors instead of 6.
fn ubo_on() -> bool { std::env::var("YVK_UBO").map(|v| v != "0").unwrap_or(true) }
/// `YVK_WVIEWS` (needs YVK_UBO): the weights are bound several times, each view `align` bytes
/// (the device's uniform-buffer offset alignment: 32 on v3dv, 2 weight loads) further into the buffer.
/// Every weight load starts the QPU's uniform stream at its own address, and Mesa computes that as
/// (binding's address) + (wi * 16 + constant): two additions per load, in a loop that is otherwise all
/// multiply-adds. Load K of a turn through view K / 2 is at wi * 16 (K even) or wi * 16 + 16 (K odd) of its
/// view: those two sums are shared by all loads, and one addition per load is left.
/// The layout of the weights does not change (the uniform stream is slow when a turn's loads are far apart).
/// On by default for f16 only: the f32 kernels are much slower with it (measured: 194 ms a frame instead of 109).
fn wviews_on(half: bool) -> bool { ubo_on() && std::env::var("YVK_WVIEWS").map(|v| v != "0").unwrap_or(half) }
/// `YVK_WFIRST` (default on): in a conv's loop over the input blocks, the turn's first weight load is issued
/// before the loads of x instead of after them. Mesa then starts the uniform stream while the texture unit
/// fetches x: 5 instructions less per turn of ~300 (measured: 1.7% on a 3x3 conv of 64 channels).
fn weights_first(src: String) -> String {
    if std::env::var("YVK_WFIRST").is_ok_and(|v| v == "0") { return src; }
    let mut lines: Vec<&str> = src.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].contains("for (var ci = ") {
            // the first weight load of the loop body (the body ends at the line that advances wi)
            if let Some(j) = (i + 1..lines.len()).take_while(|&j| !lines[j].trim_start().starts_with("wi += ")).find(|&j| lines[j].contains(" = w[wi + ")) {
                let l = lines.remove(j);
                lines.insert(i + 1, l);
            }
        }
        i += 1;
    }
    lines.join("\n") + "\n"
}
/// The weight loads of a conv's code (`let name = w[wi + Ku];`) through views of `w` that are `spacing`
/// elements apart (`wviews_on`; 0: no views): `wv1`, `wv2`.. Only for the tiles it was measured to help:
/// two pixels per lane and at most 8 views. (One pixel per lane, the tiles without the output split, got 30%
/// slower with views: Mesa needs more registers for them and falls back to a worse compile strategy.)
fn view_loads(code: String, spec: &shaders::Conv, spacing: usize) -> String {
    fn load(l: &str) -> Option<(&str, usize)> { l.split_once(" w[wi + ").map(|x| (x.0, x.1.split('u').next().unwrap().parse().expect("weight load offset"))) }
    if spacing == 0 || spec.p != 2 || !code.lines().filter_map(load).all(|(_, k)| k < 8 * spacing) { return code; }
    code.lines().map(|l| match load(l) {
        Some((head, k)) => {
            let (v, r) = (k / spacing, k % spacing);
            let view = if v == 0 { "w".to_string() } else { format!("wv{v}") };
            if r == 0 { format!("{head} {view}[wi];\n") } else { format!("{head} {view}[wi + {r}u];\n") }
        }
        None => format!("{l}\n"),
    }).collect()
}
/// Rewrite a conv kernel's `w` / `b` declarations as uniform buffers of `wn` / `bn` vec4 elements, and declare
/// the views of `w` that its code uses (`view_loads`; they are `spacing` elements apart), as the bindings after
/// the kernel's last one. Returns the source and the number of those extra views.
fn uniform_weights(src: String, wn: usize, bn: usize, spacing: usize) -> (String, usize) {
    if !ubo_on() { return (src, 0); }
    let (mut out, mut wty) = (String::with_capacity(src.len() + 1024), String::new());
    for l in src.lines() {
        let n = if l.contains(") var<storage, read> w: array<") { wn } else if l.contains(") var<storage, read> b: array<") { bn } else { 0 };
        if n > 0 {
            if n == wn && wty.is_empty() { wty = l.split("array<").nth(1).unwrap().trim_end_matches(">;").to_string(); }
            out += &l.replace("var<storage, read>", "var<uniform>").replace(">;", &format!(", {n}>;"));
        } else { out += l; }
        out.push('\n');
    }
    let nv = (1..8).rev().find(|v| out.contains(&format!(" wv{v}[wi"))).unwrap_or(0);
    if nv > 0 {
        // the views' bindings follow the kernel's last one (its uniform block)
        let last = out.lines().filter_map(|l| l.split("@binding(").nth(1)?.split(')').next()?.parse::<usize>().ok()).max().unwrap();
        let decl: String = (1..=nv).map(|v| format!("@group(0) @binding({}) var<uniform> wv{v}: array<{wty}, {}>;\n", last + v, wn - v * spacing)).collect();
        out = out.replacen("@compute", &(decl + "@compute"), 1);
    }
    (out, nv)
}
/// Buffer size in bytes for `elems` values (multiple of 16 so vec4 views always fit).
fn buf_bytes(elems: usize, half: bool) -> u64 { ((elems.max(8) * if half { 2 } else { 4 }).div_ceil(16) * 16) as u64 }

#[derive(Clone, Copy, PartialEq, Debug)]
enum Layout { Plain, Blk, Img }

/// `off`: element offset into the buffer (Plain), or the first channel of the view inside the
/// buffer's planes (Blk; a multiple of the block size).
/// `cs`: a plain [1,C,...] tensor may have its channels (dim 1) spread out, `cs` elements apart
/// (0 = packed as usual): that is how a tensor sits inside the concat output it was written into.
#[derive(Clone, Debug)]
struct Tens { shape: Vec<usize>, layout: Layout, buf: usize, off: usize, cs: usize }

fn prod(s: &[usize]) -> usize { s.iter().product() }
fn r4(n: usize) -> usize { n.div_ceil(4) * 4 }
fn pad4(s: &[usize]) -> [usize; 4] {
    assert!(s.len() <= 4, "rank > 4 not supported: {s:?}");
    let mut o = [1; 4];
    for (i, &d) in s.iter().rev().enumerate() { o[3 - i] = d; }
    o
}
fn contiguous(s: &[usize; 4]) -> [usize; 4] { [s[1] * s[2] * s[3], s[2] * s[3], s[3], 1] }

/// Blocks of zeros before the first plane of a blocked buffer (the top-left tap of the first pixel reads one).
const BASE: usize = 4;
/// Geometry of the blocked layout for an HxW image: channels per block, blocks per row, blocks per plane.
#[derive(Clone, Copy, Debug)]
struct Geo { chunk: usize, row: usize, plane: usize }
fn geo(h: usize, w: usize, half: bool) -> Geo {
    let row = (w + 1).div_ceil(4) * 4;
    // The plane pitch is also the distance between the blocks a conv reads one after the other.
    // Pitches close to a multiple of 4 KB make them collide in the V3D's texture cache (measured:
    // up to 30% slower convs), so keep the pitch between 1 KB and 3 KB off such a multiple.
    let mut bytes = (h + 2) * row * 16;
    let r = bytes % 4096;
    if r < 0x400 { bytes += 0x400 - r; } else if r > 0xC00 { bytes += 0x1400 - r; }
    Geo { chunk: if half { 8 } else { 4 }, row, plane: bytes / 16 }
}
/// The 8-bit image layout (`Layout::Img`, model input only): one u32 per pixel (channel c in byte c),
/// rows of `img_row` pixels with zeros after the image, a row of zeros above and below.
const IMG_BASE: usize = 16;
fn img_row(w: usize) -> usize { (w + 1).div_ceil(16) * 16 }
fn img_bytes(h: usize, w: usize) -> u64 { ((IMG_BASE + (h + 2) * img_row(w) + 16) * 4) as u64 }
/// Elements in a blocked buffer for `c` channels.
fn blk_elems(c: usize, h: usize, w: usize, half: bool) -> usize { let g = geo(h, w, half); (BASE + c.div_ceil(g.chunk) * g.plane + 4) * g.chunk }

impl Tens {
    fn plain(shape: Vec<usize>, buf: usize) -> Tens { Tens { shape, layout: Layout::Plain, buf, off: 0, cs: 0 } }
    /// Logical 4-D shape, element strides and element offset of a plain tensor.
    fn view(&self) -> ([usize; 4], [usize; 4], usize) {
        assert!(self.layout == Layout::Plain);
        let s = pad4(&self.shape);
        let mut st = contiguous(&s);
        if self.cs != 0 { st[5 - self.shape.len()] = self.cs; }
        (s, st, self.off)
    }
    /// Is this plain tensor one packed run of elements?
    fn packed(&self) -> bool { self.cs == 0 || self.cs == prod(&self.shape[2..]) }
    fn geo(&self, half: bool) -> Geo { geo(self.shape[2], self.shape[3], half) }
    /// Block index of the first plane of a blocked tensor.
    fn blk_base(&self, half: bool) -> usize { let g = self.geo(half); BASE + self.off / g.chunk * g.plane }
    /// A [1,C,H,W] tensor (either layout) as element-wise index spaces [blocks][H][W][channels of a
    /// block]: (shape, strides, offset) for the run of whole blocks and for a last partial block.
    fn pieces(&self, half: bool) -> Vec<([usize; 4], [usize; 4], usize)> {
        let (c, h, w) = (self.shape[1], self.shape[2], self.shape[3]);
        let g = geo(h, w, half);
        let piece = |c0: usize, nq: usize, nr: usize| match self.layout {
            Layout::Blk => ([nq, h, w, nr], [g.plane * g.chunk, g.row * g.chunk, g.chunk, 1], (BASE + (self.off + c0) / g.chunk * g.plane + g.row) * g.chunk),
            Layout::Plain => { let cs = if self.cs != 0 { self.cs } else { h * w }; ([nq, h, w, nr], [g.chunk * cs, w, 1, cs], self.off + c0 * cs) }
            Layout::Img => unreachable!("the 8-bit image input can only feed convs"),
        };
        let mut v = vec![];
        if c / g.chunk > 0 { v.push(piece(0, c / g.chunk, g.chunk)); }
        if c % g.chunk > 0 { v.push(piece(c / g.chunk * g.chunk, 1, c % g.chunk)); }
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum K { Copy(bool, usize), Binary(bool, usize), Resize, MaxPool, MatMul, MatMul4, MatMul8, MatMul8T, Softmax, SoftmaxV }
// Copy and Binary come as (4 values per lane?, index dimensions: 1, 2, 3 or 4).

impl K {
    /// `rw`: the inputs are bound read_write as well (a kernel may read and write different regions of one buffer).
    fn source(self, half: bool, rw: bool) -> String {
        let generic = |src: &str| {
            let src = if rw { src.replace("var<storage, read>", "var<storage, read_write>") } else { src.to_string() };
            if half { shaders::to_f16(&src) } else { src }
        };
        match self {
            K::Copy(v4, dims) => generic(&shaders::copy(v4, dims)), K::Binary(v4, dims) => generic(&shaders::binary(v4, dims)),
            K::Resize => shaders::resize(half, rw), K::MaxPool => shaders::maxpool(half, rw),
            K::MatMul4 => generic(shaders::MATMUL4), K::MatMul => generic(shaders::MATMUL), K::Softmax => generic(shaders::SOFTMAX),
            K::SoftmaxV => shaders::softmaxv(half), K::MatMul8 => shaders::matmul8(), K::MatMul8T => shaders::matmul8t(),
        }
    }
}

/// If some dimension is contiguous (stride 1) in every operand, has a size divisible by 4, and
/// every other stride/offset is a multiple of 4, return it: the op can move vec4s along it.
fn vec4_dim(shape: &[usize; 4], strides: &[[usize; 4]], offs: &[usize]) -> Option<usize> {
    if offs.iter().any(|o| o % 4 != 0) { return None; }
    (0..4).rev().find(|&d| shape[d] % 4 == 0 && shape[d] > 0
        && strides.iter().all(|st| st[d] == 1 && (0..4).all(|e| e == d || st[e] % 4 == 0 || shape[e] == 1)))
}

/// Order the dims of an index space so the one with the smallest strides varies fastest. The 16
/// lanes of a QPU batch then touch neighbouring addresses, and a TMU round costs about one cache
/// line instead of one line per lane (measured ~5x cheaper).
/// Then merge dims that are contiguous in every operand, and return how many index dimensions
/// the kernel has to split the flat index into (1 to 4): each split is a costly division.
fn lane_order<const N: usize>(shape: &mut [usize; 4], strides: &mut [[usize; 4]; N]) -> usize {
    let mut idx = [0usize, 1, 2, 3];
    let key = |d: usize| if shape[d] == 1 { usize::MAX } else { strides.iter().map(|s| s[d]).sum::<usize>() };
    idx.sort_by(|&a, &b| key(b).cmp(&key(a)));
    // (size, stride per operand), innermost first
    let mut dims: Vec<(usize, [usize; N])> = vec![];
    for &d in idx.iter().rev() {
        if shape[d] == 1 { continue; }
        let st: [usize; N] = std::array::from_fn(|o| strides[o][d]);
        match dims.last_mut() {
            Some((n, inner)) if (0..N).all(|o| st[o] == inner[o] * *n) => *n *= shape[d],
            _ => dims.push((shape[d], st)),
        }
    }
    *shape = [1; 4];
    for st in strides.iter_mut() { *st = [0; 4]; }
    for (i, (n, st)) in dims.iter().enumerate() {
        shape[3 - i] = *n;
        for o in 0..N { strides[o][3 - i] = st[o]; }
    }
    dims.len().max(1)
}

struct Op { pipe: usize, bg: wgpu::BindGroup, groups: [u32; 3], kind: &'static str, info: String }
/// A planned dispatch: its bind group is made once the pipelines are compiled.
/// `outs`: how many of the buffers, the last ones, the op writes.
/// `wviews`: (buffer, n): n more views of that (weights) buffer are bound after the uniform block (`uniform_weights`).
struct Pending { pipe: usize, bufs: Vec<usize>, outs: usize, params: Vec<u32>, groups: [u32; 3], kind: &'static str, info: String, conv: Option<Box<ConvStage>>, wviews: Option<(usize, usize)> }
/// A planned conv: turned into a kernel of its own, or a stage of a fused kernel, by `Builder::finish_ops`.
/// `x`, `y`, `r`: buffers; `xb`, `yb`: first element (block) of x / y in their bindings; `rb`: r's minus y's (wrapping).
/// `t`, `tb`: the buffer and first block of the sums that the second part of a two-part conv starts from (`Part`).
struct ConvStage { spec: shaders::Conv, name: String, x: usize, y: usize, r: Option<usize>, t: Option<usize>, xb: u32, yb: u32, rb: u32, tb: u32, w: Vec<f32>, b: Vec<f32>, mflop: f64 }

/// One part of a 1x1 conv on Concat(Resize x2 (a), b) (`Builder::upconv`): conv(concat(up(a), b)) is
/// up(conv_a(a)) + conv_b(b), so the weights of a's channels only need to be applied to a's pixels,
/// a quarter of the conv's.
#[derive(Clone)]
enum Part {
    /// The input channels `ch` of the weights, on the tensor `x` (= a); the sums (with the bias) are kept as f32.
    Low { x: String, ch: std::ops::Range<usize> },
    /// The input channels `ch`, on `x` (= b), on top of the sums `low` of the first part.
    High { x: String, ch: std::ops::Range<usize>, low: String },
}

pub struct Engine {
    pub half: bool,
    dev: wgpu::Device,
    q: wgpu::Queue,
    pipes: Vec<wgpu::ComputePipeline>,
    ops: Vec<Op>,
    bufs: Vec<wgpu::Buffer>,
    input: Tens,
    pub input_shape: Vec<usize>,
    out_buf: usize,
    pub output_shape: Vec<usize>,
    readback: wgpu::Buffer,
    pub adapter: String,
    debug: Vec<(String, usize, Vec<usize>)>,
    pub copies_saved: usize,
    pub fused: usize,
    decode: Option<DecodePat>, // box decode done on the CPU after the read-back
    timing: bool, // YVK_TIMING: print where each frame's time goes
    /// The next frame's commands: they are the same every frame, so they are recorded while the GPU is busy.
    next: std::cell::RefCell<Option<wgpu::CommandBuffer>>,
    warned: std::cell::Cell<bool>,
    dummy: Option<(wgpu::ComputePipeline, wgpu::BindGroup, usize)>, // YVK_DUMMY=n: n empty dispatches after every real one (to measure what a dispatch costs)
    in_mapped: bool,  // the input buffer is written through a mapping
    out_mapped: bool, // the output buffer is read through a mapping (else copied to `readback` first)
    top: Option<(usize, usize, usize)>, // the best class of every anchor (shaders::top): buffer, anchors, box rows
    padded: std::cell::Cell<Option<(usize, usize, usize, usize, u8)>>, // the placement of the image whose padding the input buffer holds
}

/// An 8-bit image for `Engine::run_image`: `w` x `h` pixels, interleaved channels, that sits at
/// (`px`, `py`) of the model input; the rest of the input is filled with `fill`.
pub struct Image<'a> { pub rgb: &'a [u8], pub w: usize, pub h: usize, pub px: usize, pub py: usize, pub fill: u8 }

/// One anchor of a detector output [1, 4 + classes, N] as the GPU reduces it (see `Engine::run_image_top`):
/// its best class and that class's score (the first class wins a tie), and its four box values.
pub struct TopDet { pub anchor: usize, pub score: f32, pub cls: usize, pub bbox: [f32; 4] }

/// Where a plain [1,C,...] tensor should be written: in the buffer of tensor `root` from element `off`,
/// channels `cs` elements apart, after applying activation `act` (0 none, 2 sigmoid).
#[derive(Clone, Debug)]
struct Dest { root: String, off: usize, cs: usize, act: u32 }
/// The plan for writing plain tensors straight to where a later Concat wants them (see plan_forward).
#[derive(Default)]
struct Forward {
    dest: HashMap<String, Dest>,
    roots: HashMap<String, usize>, // tensors whose buffer others write into -> elements
    alias: HashSet<String>,        // Sigmoid outputs whose inputs already hold the result
}

/// Where a blocked tensor should be written: inside group `root` (a concat output) at channel `off`.
#[derive(Clone, Debug, PartialEq)]
struct Place { root: String, off: usize }

struct Builder<'a> {
    dev: Option<&'a wgpu::Device>, // None = dry run (shapes only)
    half: bool,
    consts: &'a HashMap<String, onnx::Const>,
    bufs: Vec<wgpu::Buffer>,
    nbufs: usize,
    pend: Vec<Pending>,
    srcs: Vec<(String, String)>, // (name, WGSL) of every distinct kernel
    src_idx: HashMap<String, usize>,
    t: HashMap<String, Tens>,
    plain_cache: HashMap<(usize, usize, Vec<usize>), Tens>,
    blk_cache: HashMap<(usize, usize, Vec<usize>), Tens>,
    pad_cache: HashMap<(usize, usize, Vec<usize>), Tens>,
    place: HashMap<String, Place>,
    group_shape: HashMap<String, [usize; 3]>, // root -> (C total, H, W)
    group_buf: HashMap<String, usize>,
    copies_saved: usize,
    info: Option<String>, // description attached to the next pushed op (profiling)
    tile: Option<(usize, usize, usize)>, // YVK_TILE=p,u,c: force the conv tile (experiments)
    split: bool,                         // convs may use the output split (f16 on a GPU whose subgroups are its batches; YVK_SPLIT=0: off)
    sel: Option<Vec<usize>>,             // the next conv() computes only these output channels
    part: Option<Part>,                  // the next conv() is one part of a two-part conv
    keep: HashSet<String>,               // tensors that must exist as the graph defines them (debug dumps)
    want_plain: HashSet<String>, // conv outputs that are only used in plain layout
    fwd: Forward,
    dest_buf: HashMap<String, usize>,
    map_out: Option<String>,          // the model output, if its buffer may be created mappable
    mapped_buf: Option<usize>,        // ... and that buffer
    swap_b: HashSet<String>,          // Transpose outputs that are only the right operand of a MatMul
    swapped: HashMap<String, Tens>,   // ... and the tensors they would have transposed, if the MatMul does it itself
    fused: usize,                     // dispatches saved by fusing convs into one kernel
    decode: Option<DecodePat>,        // the box decode the CPU does on the output (see find_decode)
}

fn groups1d(n: usize) -> [u32; 3] {
    let g = n.div_ceil(256).max(1);
    if g <= 65535 { [g as u32, 1, 1] } else { [65535, g.div_ceil(65535) as u32, 1] }
}

/// The output split (shaders::Conv::sp) relies on what Mesa's v3d does: subgroup k of a workgroup is
/// its invocations 16k..16k+15. Checked once on the device, so that a driver that numbers them
/// differently just gets the kernels without the split.
fn subgroups_are_batches(dev: &wgpu::Device, q: &wgpu::Queue) -> bool {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(subgroup_id) sgid: u32) { o[g.x] = sgid; }\n";
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let n = 512u64;
    let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }] });
    let mut e = dev.create_command_encoder(&Default::default());
    {
        let mut p = e.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bg, &[]);
        p.dispatch_workgroups(2, 1, 1);
    }
    e.copy_buffer_to_buffer(&buf, 0, &rb, 0, n * 4);
    q.submit([e.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    if dev.poll(wgpu::PollType::wait_indefinitely()).is_err() { return false; }
    let Ok(m) = rb.slice(..).get_mapped_range() else { return false };
    let v: &[u32] = bytemuck::cast_slice(&m[..]);
    v.iter().enumerate().all(|(i, &s)| s == (i as u32 & 255) >> 4)
}

/// Mesa's choice of workgroups per supergroup for n workgroups of wg invocations
/// (v3d_csd_choose_workgroups_per_supergroup, for shaders without barriers).
fn mesa_wgs_per_sg(wg: usize, n: usize) -> usize {
    let (mut best, mut best_unused) = (1, 16);
    for k in 1..=16.min(n) {
        let unused = (16 - (k * wg) % 16) & 15;
        if unused == 0 { return k; }
        if unused < best_unused { (best, best_unused) = (k, unused); }
    }
    best
}

/// Estimated time of a dispatch of n workgroups of wg lanes, in "waves" (see pack_groups).
fn pack_cost(wg: usize, n: usize) -> f64 {
    let k = mesa_wgs_per_sg(wg, n);
    let sg = |wgs: usize| -> f64 {
        let b = (wgs * wg).div_ceil(16); // batches of 16 lanes
        if b <= 16 { return 0.54; } // one batch per QPU: a bit over half the time of two per QPU
        let r = b % 32;
        (b / 32) as f64 + if r == 0 { 0.0 } else if r <= 16 { 0.25 + 0.045 * r as f64 } else { 0.8 + 0.0125 * (r - 16) as f64 }
    };
    (n / k) as f64 * sg(k) + if n % k > 0 { sg(n % k) } else { 0.0 }
}

/// Workgroup size and count that keep both threads of every QPU busy (None: plain workgroups of 256).
///
/// The V3D runs a dispatch one "supergroup" at a time (Mesa never asks for more). A workgroup of 256
/// lanes is a supergroup of its own: 16 batches of 16 lanes, one per QPU, and a QPU waiting for its
/// buffer loads (TMU) has nothing else to do. Only when the workgroup size is not a multiple of 16
/// does Mesa pack several workgroups into one supergroup, and then every QPU works on two batches,
/// switching to the other one whenever it waits. Measured (tools: kbench, sizes 129..255), a
/// supergroup runs in waves of 32 batches, and a last wave with few batches costs nearly as much as a
/// full one: supergroups of 31 or 63 batches (sizes 248 x 2, 252 x 4, 244 x 4) are the good ones.
/// So: try the sizes Mesa packs by 2 or 4, predict Mesa's packing and the waves it gives, and take the
/// cheapest (ties: fewest spare lanes, which redo the last lane's work).
///
/// Not packed: kernels of at most two plain workgroups (one wave either way, and two batches per QPU
/// are then no faster than one after the other), and strided 3x3 convs with 64 or more input
/// channels, whose lanes read so much that two batches per QPU are 18-25% slower (TMU cache).
/// `YVK_PACK=0` turns packing off; `YVK_PACK=<n>` forces workgroups of n lanes and `YVK_PACK=all`
/// packs every conv over 256 lanes (experiments).
fn pack_groups(c: &shaders::Conv) -> Option<(usize, u32)> {
    let lanes = c.lanes();
    let mode = std::env::var("YVK_PACK").unwrap_or_default();
    // (kernels with an output split use a subgroup builtin: Mesa packs none of those)
    if lanes <= 256 || mode == "0" || c.sp > 1 { return None; }
    if let Ok(wg) = mode.parse::<usize>() { let wg = wg.clamp(1, 256); return Some((wg, lanes.div_ceil(wg) as u32)); }
    if mode != "all" && (lanes <= 512 || (c.k == 3 && c.s == 2 && c.cin >= 64)) { return None; }
    let plain = lanes.div_ceil(256);
    let mut best = (pack_cost(256, plain), plain * 256, 256);
    for wg in (132..256).step_by(4).filter(|wg| wg % 16 != 0) {
        let n = lanes.div_ceil(wg);
        let cand = (pack_cost(wg, n), n * wg, wg);
        if cand.0 < best.0 - 1e-9 || ((cand.0 - best.0).abs() <= 1e-9 && cand.1 < best.1) { best = cand; }
    }
    if best.2 == 256 { None } else { Some((best.2, lanes.div_ceil(best.2) as u32)) }
}

impl<'a> Builder<'a> {
    fn new(dev: Option<&'a wgpu::Device>, half: bool, consts: &'a HashMap<String, onnx::Const>, place: HashMap<String, Place>, group_shape: HashMap<String, [usize; 3]>) -> Builder<'a> {
        let tile = std::env::var("YVK_TILE").ok().and_then(|v| { let mut it = v.split(',').map(|x| x.parse::<usize>().ok()); Some((it.next()??, it.next()??, it.next()??)) });
        Builder { dev, half, consts, bufs: vec![], nbufs: 0, pend: vec![], srcs: vec![], src_idx: HashMap::new(), t: HashMap::new(),
                  plain_cache: HashMap::new(), blk_cache: HashMap::new(), pad_cache: HashMap::new(), place, group_shape, group_buf: HashMap::new(), copies_saved: 0, info: None, tile, split: false, sel: None, part: None, keep: HashSet::new(), want_plain: HashSet::new(), fwd: Forward::default(), dest_buf: HashMap::new(), map_out: None, mapped_buf: None, swap_b: HashSet::new(), swapped: HashMap::new(), fused: 0, decode: None }
    }
    fn new_buf(&mut self, elems: usize) -> usize { self.new_buf_bytes(buf_bytes(elems, self.half), wgpu::BufferUsages::empty()) }
    fn new_buf_bytes(&mut self, size: u64, extra: wgpu::BufferUsages) -> usize {
        self.nbufs += 1;
        if let Some(dev) = self.dev {
            self.bufs.push(dev.create_buffer(&wgpu::BufferDescriptor {
                label: None, size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false }));
        }
        self.nbufs - 1
    }
    fn upload(&mut self, data: &[f32]) -> usize { self.upload_as(data, self.half) }
    fn upload_as(&mut self, data: &[f32], half: bool) -> usize {
        self.nbufs += 1;
        if let Some(dev) = self.dev {
            self.bufs.push(dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: &to_bytes(data, half),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST }));
        }
        self.nbufs - 1
    }
    /// Index of the pipeline for a kernel source (identical sources share one).
    fn kernel(&mut self, name: &str, src: String) -> usize {
        if let Some(&i) = self.src_idx.get(&src) { return i; }
        self.src_idx.insert(src.clone(), self.srcs.len());
        self.srcs.push((name.to_string(), src));
        self.srcs.len() - 1
    }
    /// A kernel may read and write different regions of one buffer (in-place concat placement).
    /// wgpu forbids read-only + writable bindings of the same buffer, so such kernels bind everything read_write.
    fn dup(bufs: &[usize]) -> bool { (1..bufs.len()).any(|i| bufs[..i].contains(&bufs[i])) }
    fn push_pipe(&mut self, pipe: usize, bufs: &[usize], params: &[u32], groups: [u32; 3], kind: &'static str) {
        let mut params = params.to_vec();
        params.resize(r4(params.len()).max(4), 0);
        let info = self.info.take().unwrap_or_else(|| format!("{} {:?}", self.srcs[pipe].0, &params[..params.len().min(4)]));
        self.pend.push(Pending { pipe, bufs: bufs.to_vec(), outs: 1, params, groups, kind, info, conv: None, wviews: None });
    }
    fn push(&mut self, k: K, bufs: &[usize], params: &[u32], groups: [u32; 3], kind: &'static str) {
        if self.dev.is_none() { return; }
        let rw = Self::dup(bufs);
        let pipe = self.kernel(&format!("{k:?}"), k.source(self.half, rw));
        self.push_pipe(pipe, bufs, params, groups, kind);
    }
    /// dst[doff + i.dst_st] = f(src[soff + i.src_st]) for every 4-D index i in `shape` (op 0 copy, 1 sigmoid).
    fn copy_op(&mut self, src: usize, soff: usize, sst: [usize; 4], dst: usize, doff: usize, dst_st: [usize; 4], shape: [usize; 4], op: u32, kind: &'static str) {
        let (mut shape, mut sst, mut dst_st, mut soff, mut doff) = (shape, sst, dst_st, soff, doff);
        let mut v4 = false;
        if let Some(d) = vec4_dim(&shape, &[sst, dst_st], &[soff, doff]) {
            for e in 0..4 { if e != d { sst[e] /= 4; dst_st[e] /= 4; } }
            shape[d] /= 4; soff /= 4; doff /= 4;
            v4 = true;
        }
        let mut st = [sst, dst_st];
        let kern = K::Copy(v4, lane_order(&mut shape, &mut st));
        let [sst, dst_st] = st;
        let n = prod(&shape);
        if n == 0 { return; }
        let (o, i) = (dst_st.map(|v| v as u32), sst.map(|v| v as u32));
        let p = [n as u32, shape[1] as u32, shape[2] as u32, shape[3] as u32,
                 o[0], o[1], o[2], o[3], i[0], i[1], i[2], i[3], doff as u32, soff as u32, op, 0];
        self.push(kern, &[src, dst], &p, groups1d(n), kind);
    }
    fn copy(&mut self, src: usize, soff: usize, sst: [usize; 4], dst: usize, doff: usize, dst_st: [usize; 4], shape: [usize; 4], kind: &'static str) {
        self.copy_op(src, soff, sst, dst, doff, dst_st, shape, 0, kind)
    }
    /// Element-wise copy (op 0) / sigmoid (op 1) between two [1,C,H,W] tensors of any layouts.
    fn copy_chw(&mut self, src: &Tens, dst: &Tens, op: u32, kind: &'static str) {
        for (s, d) in src.pieces(self.half).into_iter().zip(dst.pieces(self.half)) {
            self.copy_op(src.buf, s.2, s.1, dst.buf, d.2, d.1, s.0, op, kind);
        }
    }
    /// The whole planes of a blocked tensor as one contiguous run of elements: (offset, length).
    /// Ops that map zero to zero can run over it without any index arithmetic: the borders stay zero.
    fn flat(&self, t: &Tens) -> (usize, usize) {
        let g = t.geo(self.half);
        (t.blk_base(self.half) * g.chunk, t.shape[1].div_ceil(g.chunk) * g.plane * g.chunk)
    }
    fn is_const(&self, name: &str) -> bool { self.consts.contains_key(name) && !self.t.contains_key(name) }
    fn konst(&self, name: &str) -> Result<&onnx::Const> { self.consts.get(name).with_context(|| format!("{name} is not a constant")) }
    fn get(&mut self, name: &str) -> Result<Tens> {
        if let Some(t) = self.t.get(name) { return Ok(t.clone()); }
        let c = self.konst(name)?.clone();
        let buf = self.upload(&c.f);
        let t = Tens::plain(c.shape.clone(), buf);
        self.t.insert(name.to_string(), t.clone());
        Ok(t)
    }
    fn plain(&mut self, t: &Tens) -> Tens {
        if t.layout == Layout::Plain { return t.clone(); }
        assert!(t.layout == Layout::Blk, "the 8-bit image input can only feed convs");
        let key = (t.buf, t.off, t.shape.clone());
        if let Some(c) = self.plain_cache.get(&key) { return c.clone(); }
        let o = Tens::plain(t.shape.clone(), self.new_buf(prod(&t.shape)));
        self.copy_chw(t, &o, 0, "layout");
        self.plain_cache.insert(key, o.clone());
        o
    }
    fn blk(&mut self, t: &Tens) -> Result<Tens> {
        if t.layout == Layout::Blk { return Ok(t.clone()); }
        if t.layout == Layout::Img { bail!("the 8-bit image input can only feed convs"); }
        let key = (t.buf, t.off, t.shape.clone());
        if let Some(c) = self.blk_cache.get(&key) { return Ok(c.clone()); }
        if t.shape.len() != 4 || t.shape[0] != 1 { bail!("the blocked layout needs a [1,C,H,W] tensor, got {:?}", t.shape); }
        let buf = self.new_buf(blk_elems(t.shape[1], t.shape[2], t.shape[3], self.half));
        let o = Tens { shape: t.shape.clone(), layout: Layout::Blk, buf, off: 0, cs: 0 };
        self.copy_chw(t, &o, 0, "layout");
        self.blk_cache.insert(key, o.clone());
        Ok(o)
    }
    /// A plain tensor as one packed run of elements (`whole`: that starts its buffer), copied if it is not.
    fn contig(&mut self, t: &Tens, whole: bool) -> Tens {
        let t = self.plain(t);
        if t.packed() && (!whole || t.off == 0) { return Tens { cs: 0, ..t }; }
        let o = Tens::plain(t.shape.clone(), self.new_buf(prod(&t.shape)));
        let (s4, sst, soff) = t.view();
        self.copy(t.buf, soff, sst, o.buf, 0, contiguous(&s4), s4, "layout");
        o
    }
    fn root_buf(&mut self, root: &str) -> usize {
        if let Some(&b) = self.dest_buf.get(root) { return b; }
        // the model output is read by mapping its buffer, if the device can do that
        let extra = if self.map_out.as_deref() == Some(root) { wgpu::BufferUsages::MAP_READ } else { wgpu::BufferUsages::empty() };
        let b = self.new_buf_bytes(buf_bytes(self.fwd.roots[root], self.half), extra);
        if !extra.is_empty() { self.mapped_buf = Some(b); }
        self.dest_buf.insert(root.to_string(), b);
        b
    }
    /// Storage for a new plain tensor: its planned place inside another tensor's buffer, or a buffer of its own.
    fn alloc_plain(&mut self, name: &str, shape: Vec<usize>) -> Tens {
        if let Some(d) = self.fwd.dest.get(name).cloned() { return Tens { shape, layout: Layout::Plain, buf: self.root_buf(&d.root), off: d.off, cs: d.cs }; }
        if self.fwd.roots.contains_key(name) { return Tens::plain(shape, self.root_buf(name)); }
        let n = prod(&shape);
        Tens::plain(shape, self.new_buf(n))
    }
    /// Storage for a new blocked tensor: its planned place inside a concat buffer, or a buffer of its own.
    fn alloc_blk(&mut self, name: &str, shape: Vec<usize>) -> Tens {
        let (c, h, w) = (shape[1], shape[2], shape[3]);
        // a concat output that roots a placement group lives at offset 0 of the group buffer
        let pl = self.place.get(name).cloned().or_else(|| self.group_shape.contains_key(name).then(|| Place { root: name.to_string(), off: 0 }));
        if let Some(pl) = pl {
            let [gc, gh, gw] = self.group_shape[&pl.root];
            if gh == h && gw == w && pl.off + c <= gc {
                let buf = match self.group_buf.get(&pl.root) { Some(&b) => b, None => { let b = self.new_buf(blk_elems(gc, h, w, self.half)); self.group_buf.insert(pl.root.clone(), b); b } };
                return Tens { shape, layout: Layout::Blk, buf, off: pl.off, cs: 0 };
            }
        }
        Tens { shape, layout: Layout::Blk, buf: self.new_buf(blk_elems(c, h, w, self.half)), off: 0, cs: 0 }
    }

    /// Plan a conv (+SiLU if `act`). `res` names a following `Add(conv output, r)` as (r, sum): if the
    /// kernel can do that add as well, the result is stored as `sum` and true is returned.
    fn conv(&mut self, n: &onnx::NodeProto, act: u32, out_name: &str, res: Option<(&str, &str)>) -> Result<bool> {
        let part = self.part.take();
        let x = match &part { Some(Part::Low { x, .. }) | Some(Part::High { x, .. }) => self.get(x)?, None => self.get(&n.input[0])? };
        let img = x.layout == Layout::Img;
        let x = if img { x } else { self.blk(&x)? };
        let mut w = self.konst(&n.input[1])?.clone();
        let mut bias = match n.input.get(2) { Some(b) if !b.is_empty() => self.konst(b)?.f.clone(), _ => vec![0.0; w.shape[0]] };
        // one part of a two-part conv: its input channels of the weights; the first part has the bias
        if let Some(Part::Low { ch, .. } | Part::High { ch, .. }) = &part {
            let (ci, kk) = (w.shape[1], w.shape[2] * w.shape[3]);
            w.f = (0..w.shape[0]).flat_map(|o| w.f[(o * ci + ch.start) * kk..(o * ci + ch.end) * kk].iter().copied()).collect();
            w.shape[1] = ch.len();
            if matches!(part, Some(Part::High { .. })) { bias.iter_mut().for_each(|b| *b = 0.0); }
        }
        let low = match &part { Some(Part::High { low, .. }) => Some(self.t[low].clone()), _ => None };
        let raw = matches!(part, Some(Part::Low { .. }));
        // only some of the output channels, in this order (see attention())
        if let Some(sel) = self.sel.take() {
            let per = w.f.len() / w.shape[0];
            w.f = sel.iter().flat_map(|&o| w.f[o * per..(o + 1) * per].iter().copied()).collect();
            w.shape[0] = sel.len();
            bias = sel.iter().map(|&o| bias[o]).collect();
        }
        let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
        let group = n.ai("group", 1) as usize;
        let strides = n.ints("strides"); let pads = n.ints("pads"); let dil = n.ints("dilations");
        let s = *strides.first().unwrap_or(&1) as usize;
        let pad = *pads.first().unwrap_or(&0) as usize;
        if kh != kw || strides.iter().any(|&v| v as usize != s) || pads.iter().any(|&v| v as usize != pad) || dil.iter().any(|&d| d != 1) {
            bail!("conv {}: only square kernels, uniform stride/padding, no dilation", n.name);
        }
        let k = kh;
        let (c, ih, iw) = (x.shape[1], x.shape[2], x.shape[3]);
        if ih + 2 * pad < k || iw + 2 * pad < k { bail!("conv {}: kernel {k} larger than the padded input", n.name); }
        // The blocked layout has a 1-pixel zero border. A conv that needs more padding gets a copy of
        // its input with the rest of the padding as zero pixels around the image.
        let (x, pad, ih, iw) = if pad > 1 {
            if img { bail!("conv {}: padding {pad} on the 8-bit image input", n.name); }
            let mg = pad - 1;
            let key = (x.buf, x.off, vec![c, ih, iw, mg]);
            let xp = match self.pad_cache.get(&key) {
                Some(t) => t.clone(),
                None => {
                    let buf = self.new_buf(blk_elems(c, ih + 2 * mg, iw + 2 * mg, self.half));
                    let xp = Tens { shape: vec![1, c, ih + 2 * mg, iw + 2 * mg], layout: Layout::Blk, buf, off: 0, cs: 0 };
                    let g = xp.geo(self.half);
                    for (sp, dp) in x.pieces(self.half).into_iter().zip(xp.pieces(self.half)) {
                        self.copy_op(x.buf, sp.2, sp.1, xp.buf, dp.2 + (mg * g.row + mg) * g.chunk, dp.1, sp.0, 0, "layout");
                    }
                    self.pad_cache.insert(key, xp.clone());
                    xp
                }
            };
            (xp, 1, ih + 2 * mg, iw + 2 * mg)
        } else { (x, pad, ih, iw) };
        let (oh, ow) = ((ih + 2 * pad - k) / s + 1, (iw + 2 * pad - k) / s + 1);
        if (oh - 1) * s + k > ih + 1 + pad || (ow - 1) * s + k > iw + 1 + pad { bail!("conv {}: reads beyond the border", n.name); }
        let (dense, dw) = (group == 1, group == c && cout == c && cin_g == 1);
        if !dense && !dw { bail!("conv {}: group={group} not supported", n.name); }
        if dense && cin_g != c { bail!("conv {}: weight cin {cin_g} != input C {c}", n.name); }
        let (xg, half) = (x.geo(self.half), self.half);
        let chunk = xg.chunk;
        if img && !(dense && c <= 3) { bail!("conv {}: an 8-bit image input needs a dense conv of at most 3 channels", n.name); }
        // row pitch, plane pitch and first plane of the input, in elements of its buffer binding
        let (xrow, xplane, xbase) = if img { (img_row(iw), 0, IMG_BASE) } else { (xg.row, xg.plane, x.blk_base(half)) };
        // the residual input, if this conv can add it itself
        let r = res.and_then(|(rn, _)| if self.is_const(rn) { None } else { self.t.get(rn).cloned() })
            .filter(|r| dense && r.layout == Layout::Blk && r.shape == [1, cout, oh, ow]);
        let out_name = match (&r, res) { (Some(_), Some((_, sum))) => sum, _ => out_name };
        // Tile: output channels per pass (one accumulator set), pixels per lane, input blocks per loop turn.
        // Two pixels per lane get twice the work out of every weight load, but halve the number of
        // lanes: that only pays when there are at least two workgroups of them left. Dense 3x3 convs
        // whose input window for one workgroup would not fit the GPU's cache (~256 KB) keep one pixel.
        let mut cb = if dw { chunk } else if half { if cout % 8 == 0 { 8 } else { 4 } } else if cout % 8 == 0 { 8 } else { 4 };
        if half && cb == 4 && (img || c % 8 != 0) { cb = 8; }
        let window = 256 * s * s * c * if half { 2 } else { 4 };
        let mut p = if dense && oh >= 2 && oh * ow >= 512 && !(k > 1 && window > 200_000) { 2 } else { 1 };
        let mut u = if dense && half && !img && p == 2 && cb == 8 && c / chunk >= 2 && c / chunk % 2 == 0 { 2 } else { 1 };
        // (very deep 1x1 convs with one pixel per lane: loading 4 input blocks per turn measured ~5% faster)
        if dense && half && !img && p == 1 && k == 1 && cb == 8 && c / chunk >= 48 && c / chunk % 4 == 0 { u = 4; }
        // f32 (measured): 3x3 convs of up to 64 channels with one pixel per lane are ~10% faster with two
        // input blocks per turn, depthwise convs on maps of two workgroups or more with two pixels per lane
        if dense && !half && !img && p == 1 && k == 3 && c <= 64 && c / chunk % 2 == 0 { u = 2; }
        if dw && !half && oh >= 2 && oh * ow >= 512 { p = 2; }
        // Output split (f16, shaders::Conv::sp): where one pixel per lane was the choice (a map of one
        // workgroup, or a big input window), the two halves of every workgroup share the output passes
        // instead. The lanes then have two pixels each, but a workgroup covers as many pixels as before.
        // Convs whose lanes in flight would read more than ~200 KB (strided 3x3 from 64 channels, 1x1
        // from 256) are split too, into up to 8 parts: the fewer pixels a workgroup covers, the less
        // its 16 batches read at a time, and past ~128 KB the TMU cache stops holding it (measured:
        // 3x3/s2 128->128 @24x40 5.4 -> 3.7 ms, 64->64 @48x80 4.0 -> 3.6 ms). A split conv cannot
        // take a following 1x1 into its lanes, which is why smaller windows are left alone.
        // YVK_SPLITW=<KB> / YVK_SPLITN=<parts> change the threshold / the most parts (experiments).
        let mut sp = 1;
        let (p0, u0) = (p, u);
        let split_kb: usize = std::env::var("YVK_SPLITW").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let split_max: usize = std::env::var("YVK_SPLITN").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        // bytes the lanes of a plain workgroup read, with two pixels per lane
        let flight = |sp: usize| 256 / sp * 2 * (if k > 1 { s * s } else { 1 }) * c * 2;
        if self.split && dense && half && !img && (p == 1 || flight(1) > split_kb * 1024) && cb == 8 && cout % 16 == 0 && oh >= 2 && c % chunk == 0 && c / chunk % 2 == 0 {
            (p, u, sp) = (2, 2, 2);
            // (on bigger maps: more parts until the lanes in flight read ~64 KB, and one more if only that fills every workgroup)
            let lanes = oh.div_ceil(2) * ow;
            while oh * ow > 256 && sp * 2 <= split_max && (cout / cb) % (sp * 2) == 0
                && (flight(sp) > 64 * 1024 || (lanes % (256 / sp) != 0 && lanes % (128 / sp) == 0)) { sp *= 2; }
        }
        if let Some((tp, tu, tc)) = self.tile {
            p = if oh >= tp { tp } else { 1 };
            if dense && half && (tc == 8 || tc == 16 || (tc == 4 && !img && c % 8 == 0)) && cout % tc == 0 { cb = tc; }
            u = if dense && !img && c / chunk >= tu && c / chunk % tu == 0 { tu } else { 1 };
            sp = 1;
        }
        // A conv whose result is only used in plain layout writes it that way itself, if it can:
        // straight to its place in a later concat (with that concat's sigmoid applied) if one is planned.
        let dest = self.fwd.dest.get(out_name).cloned();
        let direct = dense && r.is_none() && cout % cb == 0;
        let plain_out = direct && (dest.is_some() || self.want_plain.contains(out_name));
        let mut act = act;
        if let Some(d) = &dest { if plain_out && d.act != 0 { assert!(act == 0); act = d.act; } }
        if (raw || low.is_some()) && (plain_out || r.is_some() || !dense || img || (half && cb != 8) || c % chunk != 0) { bail!("conv {}: cannot be done in two parts", n.name); }
        if let Some(l) = &low { if k != 1 || s != 1 || l.layout != Layout::Blk || l.shape != [1, cout, oh / 2, ow / 2] || oh % 2 != 0 || ow % 2 != 0 { bail!("conv {}: its first part has the wrong shape", n.name); } }
        // (the f32 sums of a first part take two blocks' room per block in f16 mode: see shaders::Conv::raw)
        let out = if raw { Tens { shape: vec![1, cout, oh, ow], layout: Layout::Blk, buf: self.new_buf(blk_elems(cout, oh, ow, half) * if half { 2 } else { 1 }), off: 0, cs: 0 } }
                  else if plain_out { self.alloc_plain(out_name, vec![1, cout, oh, ow]) } else { self.alloc_blk(out_name, vec![1, cout, oh, ow]) };
        let ycs = if out.cs != 0 { out.cs } else { oh * ow };
        // (with two pixels per lane it stores pairs of row neighbours: they must be a whole word)
        if plain_out && sp > 1 { (p, u, sp) = (p0, u0, 1); }
        if plain_out && (p > 2 || ow % 2 != 0 || oh * ow < 512 || ycs % 2 != 0 || out.off % 2 != 0) { p = 1; u = 1; }
        let (yrow, yplane, ybase) = if plain_out { (0, 0, out.off) } else { let yg = out.geo(half); (yg.row, yg.plane, out.blk_base(half)) };
        let rw = Self::dup(&[x.buf, out.buf]) || r.as_ref().is_some_and(|r| r.buf == x.buf || r.buf == out.buf);
        let spec = shaders::Conv { half, dw, rw, res: r.is_some(), act, img, cin: c, cout, k, s, pad, oh, ow,
                                   xrow, xplane, yrow, yplane, plain: plain_out.then_some(ycs), p, c: cb, u, hp: plain_out && p == 2, sp,
                                   raw, up: low.as_ref().map(|l| { let g = l.geo(half); (g.row, g.plane) }) };
        if spec.slots() > 65535 * 256 { bail!("conv {}: output too large for a 1-D dispatch", n.name); }
        let flops = 2 * cout * oh * ow * k * k * if dense { c } else { 1 };
        self.info = Some(format!("{k}x{k}/s{s} {c:>3}->{cout:<3} @{oh}x{ow}{}{}{}{} p{p}c{cb}u{u}{} {:6.1} MFLOP", if dw { " dw" } else { "" }, if r.is_some() { " +res" } else { "" }, if plain_out { " plain" } else { "" },
                                 if raw { " part" } else if low.is_some() { " +part" } else { "" }, if sp > 1 { format!("/{sp}") } else { String::new() }, flops as f64 / 1e6));
        // weights in the order the kernel streams them
        let (wr, br) = if dense {
            let passes = cout.div_ceil(cb);
            let mut wr = vec![0f32; passes * k * k * c * cb];
            for co in 0..cout { for ci in 0..c { for ky in 0..k { for kx in 0..k {
                wr[((((co / cb) * k + ky) * k + kx) * c + ci) * cb + co % cb] = w.f[((co * c + ci) * k + ky) * k + kx];
            }}}}
            let mut br = bias.clone();
            br.resize(passes * cb, 0.0);
            (wr, br)
        } else {
            let nq = c.div_ceil(chunk);
            let mut wr = vec![0f32; nq * k * k * chunk];
            for ch in 0..c { for t in 0..k * k { wr[(ch / chunk * k * k + t) * chunk + ch % chunk] = w.f[ch * k * k + t]; } }
            let mut br = bias.clone();
            br.resize(nq * chunk, 0.0);
            (wr, br)
        };
        if self.dev.is_some() {
            let name = format!("conv{}_{k}x{k}s{s}_{c}_{cout}_{oh}x{ow}_p{p}c{cb}u{u}{}{}", if dw { "dw" } else if img { "img" } else { "" }, if sp > 1 { format!("s{sp}") } else { String::new() },
                               if raw { "_part" } else if low.is_some() { "_up" } else { "" });
            let rb = r.as_ref().map(|r| (r.blk_base(half) as u32).wrapping_sub(ybase as u32)).unwrap_or(0);
            let st = ConvStage { spec, name, x: x.buf, y: out.buf, r: r.as_ref().map(|r| r.buf), t: low.as_ref().map(|l| l.buf), xb: xbase as u32, yb: ybase as u32, rb,
                                 tb: low.as_ref().map(|l| l.blk_base(half) as u32).unwrap_or(0), w: wr, b: br, mflop: flops as f64 / 1e6 };
            let mut bufs = vec![x.buf];
            bufs.extend(r.as_ref().map(|r| r.buf));
            bufs.extend(low.as_ref().map(|l| l.buf));
            bufs.push(out.buf);
            let info = self.info.take().unwrap();
            self.pend.push(Pending { pipe: usize::MAX, bufs, outs: 1, params: vec![], groups: groups1d(st.spec.slots()), kind: if dw { "dwconv" } else { "conv" }, info, conv: Some(Box::new(st)), wviews: None });
        }
        self.info = None;
        // a planned place this conv could not write itself: copy (and activate) into it
        let out = match &dest {
            Some(d) if !plain_out => {
                let dst = self.alloc_plain(out_name, out.shape.clone());
                self.copy_chw(&out, &dst, if d.act == 2 { 1 } else { 0 }, "layout");
                dst
            }
            _ => out,
        };
        self.t.insert(out_name.to_string(), out);
        Ok(r.is_some())
    }

    /// Can `attention` do this block? (f16; the map is one workgroup of lanes and whole words of keys)
    fn attention_fits(&self, x: &Tens, a: &AttnPat) -> bool {
        let (oh, ow) = (x.shape[2], x.shape[3]);
        let n = oh * ow;
        let spec = shaders::Attn { n, oh, ow, row: 0, plane: 0, heads: a.heads, kd: a.kd, vd: a.vd };
        self.half && x.shape.len() == 4 && n <= 256 && n % 8 == 0 && oh % spec.period() == 0 && a.shape == [1, a.heads * a.vd, oh, ow]
    }
    /// A whole attention block (the nodes of `AttnPat`, from the qkv conv `ci` to the Add of the
    /// positional conv) in two kernels instead of splits, transposes, MatMuls and a Softmax.
    /// The qkv conv is planned as two convs: q and v of all heads as one blocked tensor (q is read
    /// per lane, v serves as the weights of the second kernel and is the input of the positional
    /// conv), and k as plain rows (the weights of the first kernel).
    fn attention(&mut self, m: &onnx::Model, ci: usize, a: &AttnPat) -> Result<()> {
        let n = &m.nodes[ci];
        let (h, kd, vd, per) = (a.heads, a.kd, a.vd, 2 * a.kd + a.vd);
        let mut qv: Vec<usize> = (0..h).flat_map(|i| i * per..i * per + kd).collect();
        qv.extend((0..h).flat_map(|i| i * per + 2 * kd..(i + 1) * per));
        let ks: Vec<usize> = (0..h).flat_map(|i| i * per + kd..i * per + 2 * kd).collect();
        let (nqv, nk) = (format!("{}#qv", n.output[0]), format!("{}#k", n.output[0]));
        self.sel = Some(qv);
        self.conv(n, 0, &nqv, None)?;
        self.want_plain.insert(nk.clone());
        self.sel = Some(ks);
        self.conv(n, 0, &nk, None)?;
        let (tqv, tk) = (self.t[&nqv].clone(), self.t[&nk].clone());
        let (oh, ow) = (tqv.shape[2], tqv.shape[3]);
        let nn = oh * ow;
        if tqv.layout != Layout::Blk || tk.layout != Layout::Plain || !tk.packed() || tk.off % 8 != 0 { bail!("attention: unexpected layout of q/k/v"); }
        // v is a blocked tensor of its own inside the q/v tensor
        let tv = Tens { shape: vec![1, h * vd, oh, ow], off: tqv.off + h * kd, ..tqv.clone() };
        self.t.insert(a.v4.clone(), tv.clone());
        let pe = &m.nodes[a.pe];
        self.conv(pe, 0, &pe.output[0], None)?;
        let tpe = self.t[&pe.output[0]].clone();
        if tpe.layout != Layout::Blk || tpe.shape != tv.shape { bail!("attention: unexpected layout of the positional conv"); }
        let out = self.alloc_blk(&a.sum, tv.shape.clone());
        let g = out.geo(true);
        // scratch: raw scores of one head, then exp(score - max) as f16 for every head, then 1 / sum
        let nw = nn / 8;
        let (sb, eb, zb) = (0, nn * 2 * nw, nn * 2 * nw + h * nn * nw);
        let scratch = self.new_buf_bytes(((zb + h * nn + 4) * 16) as u64, wgpu::BufferUsages::empty());
        if self.dev.is_some() {
            let spec = shaders::Attn { n: nn, oh, ow, row: g.row, plane: g.plane, heads: h, kd, vd };
            let (ba, bb) = ([tqv.buf, tk.buf, scratch], [scratch, tqv.buf, tpe.buf, out.buf]);
            if Self::dup(&ba) || Self::dup(&bb) { bail!("attention: tensors share a buffer"); }
            let name = format!("{h}x{kd}x{vd}_{oh}x{ow}");
            self.info = Some(format!("scores + softmax {h} heads, {kd} dims @{oh}x{ow} {:6.1} MFLOP", (2 * h * kd * nn * nn) as f64 / 1e6));
            let pa = self.kernel(&format!("attn_qk_{name}"), spec.qk());
            self.push_pipe(pa, &ba, &[tqv.blk_base(true) as u32, (tk.off / 8) as u32, sb as u32, eb as u32, zb as u32, a.scale.to_bits()], [1, 1, 1], "attention");
            self.info = Some(format!("values {h} heads, {vd} channels @{oh}x{ow} +res {:6.1} MFLOP", (2 * h * vd * nn * nn) as f64 / 1e6));
            let pb = self.kernel(&format!("attn_av_{name}"), spec.av());
            let (vb, yb) = (tv.blk_base(true) as u32, out.blk_base(true) as u32);
            self.push_pipe(pb, &bb, &[eb as u32, zb as u32, vb, yb, (tpe.blk_base(true) as u32).wrapping_sub(yb)], [1, 1, 1], "attention");
        }
        self.t.insert(a.sum.clone(), out);
        Ok(())
    }

    /// Plan the max-pools `chain` (`find_pools`: each reads the one before) as one kernel of one workgroup
    /// (shaders::pool_chain). False: the map is too big for that.
    fn pool_chain(&mut self, m: &onnx::Model, chain: &[usize]) -> Result<bool> {
        let n0 = &m.nodes[chain[0]];
        let x = self.get(&n0.input[0])?;
        if x.shape.len() != 4 || x.shape[0] != 1 || x.shape[2] * x.shape[3] > 256 || x.layout == Layout::Img { return Ok(false); }
        let x = self.blk(&x)?;
        let (c, h, w) = (x.shape[1], x.shape[2], x.shape[3]);
        let k = n0.ints("kernel_shape")[0] as usize;
        let g = x.geo(self.half);
        let tmp = Tens { shape: x.shape.clone(), layout: Layout::Blk, buf: self.new_buf(blk_elems(c, h, w, self.half)), off: 0, cs: 0 };
        let mut bufs: Vec<usize> = vec![];
        let half = self.half;
        let at = |t: &Tens, bufs: &mut Vec<usize>| -> (usize, usize) {
            let i = bufs.iter().position(|&b| b == t.buf).unwrap_or_else(|| { bufs.push(t.buf); bufs.len() - 1 });
            (i, t.blk_base(half))
        };
        let mut stages = vec![];
        let mut src = x;
        for &i in chain {
            let out = &m.nodes[i].output[0];
            let o = self.alloc_blk(out, vec![1, c, h, w]);
            stages.push((at(&src, &mut bufs), at(&o, &mut bufs)));
            self.t.insert(out.clone(), o.clone());
            src = o;
        }
        let tmp_at = at(&tmp, &mut bufs);
        // (the pools' input is the first buffer: everything else is written, and so is that one if a result shares it)
        let outs = bufs.len() - !stages.iter().any(|s| s.1.0 == 0) as usize;
        if self.dev.is_none() { return Ok(true); }
        let pipe = self.kernel(&format!("pools{}_{k}x{k}_{c}_{h}x{w}", chain.len()), shaders::pool_chain(self.half, k, h, w, c.div_ceil(g.chunk), g.row, g.plane, bufs.len(), &stages, tmp_at));
        let info = format!("{} max-pools {k}x{k} of {c} channels @{h}x{w}, rows then columns", chain.len());
        self.pend.push(Pending { pipe, bufs, outs, params: vec![], groups: [1, 1, 1], kind: "pool", info, conv: None, wviews: None });
        Ok(true)
    }

    /// Plan a 1x1 conv on Concat(Resize x2 (a), b) (`UpPat`, found at the Resize node `ri`) as two convs:
    /// a's channels of the weights on a itself, at its quarter of the pixels, then b's channels on top of
    /// those sums (`Part`). The Resize and the Concat are then never made. False: these tensors do not allow it.
    fn upconv(&mut self, m: &onnx::Model, ri: usize, u: &UpPat, fuse: &Fuse) -> Result<bool> {
        let (rn, cat, cv) = (&m.nodes[ri], &m.nodes[u.concat], &m.nodes[u.conv]);
        if self.keep.contains(&rn.output[0]) || self.keep.contains(&cat.output[0]) { return Ok(false); }
        let (Some(ta), Some(tb)) = (self.t.get(&u.a).cloned(), self.t.get(&u.b).cloned()) else { return Ok(false) };
        let Some(w) = self.consts.get(&cv.input[1]) else { return Ok(false) };
        let chunk = if self.half { 8 } else { 4 };
        if ta.layout != Layout::Blk || tb.layout == Layout::Img || ta.shape.len() != 4 || tb.shape.len() != 4 || ta.shape[0] != 1 || tb.shape[0] != 1 { return Ok(false); }
        let (ca, cb) = (ta.shape[1], tb.shape[1]);
        if tb.shape[2] != 2 * ta.shape[2] || tb.shape[3] != 2 * ta.shape[3] || w.shape[1] != ca + cb || ca % chunk != 0 || cb % chunk != 0 || w.shape[0] % 8 != 0 { return Ok(false); }
        let (silu, out) = match fuse.get(&u.conv) { Some(&(Some((_, mi)), _)) => (1, m.nodes[mi].output[0].clone()), _ => (0, cv.output[0].clone()) };
        if self.want_plain.contains(&out) || self.fwd.dest.contains_key(&out) || self.tile.is_some_and(|t| t.2 != 8) { return Ok(false); }
        let low = format!("{}#low", cv.output[0]);
        let (cha, chb) = if u.a_first { (0..ca, ca..ca + cb) } else { (cb..ca + cb, 0..cb) };
        self.part = Some(Part::Low { x: u.a.clone(), ch: cha });
        self.conv(cv, 0, &low, None)?;
        self.part = Some(Part::High { x: u.b.clone(), ch: chb, low });
        self.conv(cv, silu, &out, None)?;
        self.copies_saved += 2;
        Ok(true)
    }

    /// Turn the planned ops into kernels. Convs are fused where that saves dispatches (~35 us each):
    /// * a 1x1 conv whose lanes work on the same pixels as the stage before it just continues in that
    ///   stage's lanes: everything it reads from that kernel was written by its own lane;
    /// * stages that fit one workgroup (at most 256 lanes) are chained in a single-workgroup kernel,
    ///   with a barrier before every stage that reads what other lanes wrote.
    /// Ops are reordered for that where their buffers allow it.
    fn finish_ops(&mut self) {
        let ops = std::mem::take(&mut self.pend);
        let n = ops.len();
        let mode = std::env::var("YVK_FUSE").unwrap_or_default(); // 0: off, chain / point: only that kind (experiments)
        let on = mode != "0";
        let max_lines: usize = std::env::var("YVK_FUSE_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(1300);
        let max_window: usize = std::env::var("YVK_FUSE_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
        // storage-buffer bindings a kernel has for its tensors: 8 in all, 2 of them for w and b unless those are uniform buffers
        let max_binds: usize = std::env::var("YVK_FUSE_BINDS").ok().and_then(|v| v.parse().ok()).unwrap_or(if ubo_on() { 8 } else { 6 });
        // elements between two views of a kernel's weights (0: no views): the device's offset alignment, if it leaves
        // room for more than one view within a turn's 16 loads and the device has the bindings (w, b, the uniform block, 7 views)
        let wspace = self.dev.map(|d| d.limits()).filter(|l| wviews_on(self.half) && l.min_uniform_buffer_offset_alignment % 16 == 0 && l.max_uniform_buffers_per_shader_stage >= 10)
            .map(|l| l.min_uniform_buffer_offset_alignment as usize / 16).filter(|g| (2..=8).contains(g)).unwrap_or(0);
        // buffers read / written by every op (the written ones are the last `outs` buffers)
        let io: Vec<(&[usize], &[usize])> = ops.iter().map(|o| o.bufs.split_at(o.bufs.len() - o.outs)).collect();
        let hit = |a: &[usize], b: &[usize]| a.iter().any(|x| b.contains(x));
        let conflict = |i: usize, j: usize| hit(io[i].1, io[j].0) || hit(io[i].1, io[j].1) || hit(io[i].0, io[j].1);
        let bodies: Vec<usize> = ops.iter().map(|o| o.conv.as_ref().map(|c| c.spec.wgsl().lines().count()).unwrap_or(0)).collect();
        let mut done = vec![false; n];
        let mut kernels: Vec<(Vec<usize>, Vec<bool>, bool)> = vec![]; // (ops, barrier before each, single-workgroup chain)
        for first in 0..n {
            if done[first] { continue; }
            done[first] = true;
            let (mut ker, mut barrier) = (vec![first], vec![false]);
            let mut chain = false;
            if let (true, Some(c0)) = (on && !(mode == "chain" && ops[first].conv.as_ref().is_some_and(|c| c.spec.slots() > 256)) && !(mode == "point" && ops[first].conv.as_ref().is_some_and(|c| c.spec.slots() <= 256)), &ops[first].conv) {
                chain = c0.spec.slots() <= 256;
                let window0 = if c0.spec.k > 1 { 256 * c0.spec.p * c0.spec.s * c0.spec.s * c0.spec.cin * if self.half { 2 } else { 4 } } else { 0 };
                let mut group = 0; // first stage of the current barrier-free group
                let mut lines = bodies[first];
                let mut binds: HashSet<(usize, &str)> = HashSet::new();
                let tt = if self.half { "vec4<u32>" } else { "vec4<f32>" };
                let add_binds = |c: &ConvStage, b: &mut HashSet<(usize, &'static str)>| { let (xt, yt) = c.spec.types(); b.insert((c.x, xt)); b.insert((c.y, yt)); if let Some(r) = c.r { b.insert((r, yt)); } if let Some(t) = c.t { b.insert((t, tt)); } };
                add_binds(c0, &mut binds);
                loop {
                    let last = ops[*ker.last().unwrap()].conv.as_ref().unwrap();
                    let mut found = None;
                    for j in first + 1..n {
                        let Some(cj) = &ops[j].conv else { continue };
                        if done[j] || (0..j).any(|i| !done[i] && conflict(i, j)) { continue; }
                        if lines + bodies[j] > max_lines { continue; }
                        let mut b2 = binds.clone();
                        add_binds(cj, &mut b2);
                        if b2.len() > max_binds { continue; }
                        // writers of what j reads, within the current group
                        let mut writers = ker[group..].iter().map(|&i| ops[i].conv.as_ref().unwrap()).filter(|ci| io[j].0.contains(&ci.y));
                        let pointwise = cj.spec.k == 1 && cj.spec.s == 1 && !cj.spec.img;
                        let own_lane = pointwise && writers.clone().all(|ci| ci.spec.lane_key() == cj.spec.lane_key() && ci.spec.sp == 1);
                        let need_barrier = !own_lane && writers.next().is_some();
                        let has_pix = last.spec.passes_pix() && last.spec.lane_key() == cj.spec.lane_key();
                        // (the lanes of a workgroup must not touch more data than the GPU's cache holds: after a
                        // strided 3x3 conv with a big input window, a stage more made the whole kernel 10% slower)
                        let ok = if chain { cj.spec.slots() <= 256 } else { !need_barrier && has_pix && pointwise && window0 <= max_window };
                        if ok { found = Some((j, need_barrier, b2)); break; }
                    }
                    let Some((j, nb, b2)) = found else { break };
                    if nb { group = ker.len(); }
                    lines += bodies[j];
                    binds = b2;
                    ker.push(j); barrier.push(nb); done[j] = true;
                }
            }
            kernels.push((ker, barrier, chain));
        }
        let mut ops: Vec<Option<Pending>> = ops.into_iter().map(Some).collect();
        for (ker, barrier, chain) in kernels {
            let mut st: Vec<Pending> = ker.iter().map(|&i| ops[i].take().unwrap()).collect();
            if st[0].conv.is_none() { self.pend.push(st.pop().unwrap()); continue; }
            if st.len() == 1 {
                // a kernel of its own: x, w, b, y, [r], uniforms
                let po = st.pop().unwrap();
                let c = po.conv.unwrap();
                let (wb, bb) = (self.upload(&c.w), self.upload_as(&c.b, false));
                let (src, groups) = match pack_groups(&c.spec) {
                    Some((wg, n)) => (c.spec.wgsl().replace("@workgroup_size(256)", &format!("@workgroup_size({wg})")), [n, 1, 1]),
                    None => (c.spec.wgsl(), po.groups) };
                let (src, nv) = uniform_weights(view_loads(weights_first(src), &c.spec, wspace), to_bytes(&c.w, self.half).len() / 16, to_bytes(&c.b, false).len() / 16, wspace);
                let pipe = self.kernel(&c.name, src);
                let mut bufs = vec![c.x, wb, bb, c.y];
                bufs.extend(c.r);
                bufs.extend(c.t);
                self.pend.push(Pending { pipe, bufs, outs: 1, params: vec![c.xb, c.yb, c.rb, c.tb], groups, kind: po.kind, info: po.info, conv: None, wviews: Some((wb, nv)) });
                continue;
            }
            let cs: Vec<&ConvStage> = st.iter().map(|p| &**p.conv.as_ref().unwrap()).collect();
            let written: HashSet<usize> = cs.iter().map(|c| c.y).collect();
            let mut binds: Vec<(usize, &str)> = vec![];
            let mut bind = |buf: usize, ty: &'static str| -> String {
                let i = binds.iter().position(|b| *b == (buf, ty)).unwrap_or_else(|| { binds.push((buf, ty)); binds.len() - 1 });
                format!("t{i}")
            };
            let (wq, mut wall, mut ball) = (if self.half { 8 } else { 4 }, vec![], vec![]);
            let mut stages = vec![];
            for (i, c) in cs.iter().enumerate() {
                let (xt, yt) = c.spec.types();
                let (x, y) = (bind(c.x, xt), bind(c.y, yt));
                let r = c.r.map(|r| bind(r, yt)).unwrap_or_default();
                let t = c.t.map(|t| bind(t, if self.half { "vec4<u32>" } else { "vec4<f32>" })).unwrap_or_default();
                let uses_pix = |i: usize| i > 0 && cs[i - 1].spec.passes_pix() && cs[i - 1].spec.lane_key() == cs[i].spec.lane_key();
                let step = 4 * c.spec.bias_step();
                ball.resize(ball.len().div_ceil(step) * step, 0.0);
                let names = shaders::Names { x: &x, y: &y, r: &r, t: &t, xb: format!("{}u", c.xb), yb: format!("{}u", c.yb), rb: format!("{}u", c.rb), tb: format!("{}u", c.tb),
                    wi: wall.len() / wq, bi: ball.len() / 4,
                    pos: if uses_pix(i) { None } else { Some(if chain { "li".to_string() } else { "g.x".to_string() }) },
                    set_pix: i + 1 < cs.len() && uses_pix(i + 1) };
                stages.push(view_loads(c.spec.body(&names), &c.spec, wspace));
                wall.extend_from_slice(&c.w); wall.resize(wall.len().div_ceil(wq) * wq, 0.0);
                ball.extend_from_slice(&c.b); ball.resize(r4(ball.len()), 0.0);
            }
            let decl: Vec<(String, bool)> = binds.iter().map(|&(b, ty)| (ty.to_string(), written.contains(&b))).collect();
            let mut src = shaders::fused(self.half, &decl, chain, &stages, &barrier);
            let pack = if chain { None } else { pack_groups(&cs[0].spec) };
            if let Some((wg, _)) = pack { src = src.replace("@workgroup_size(256)", &format!("@workgroup_size({wg})")); }
            let name = format!("fused{}_{}", cs.len(), cs[0].name);
            let mflop: f64 = cs.iter().map(|c| c.mflop).sum();
            let short = |i: &str| i.rsplit_once(" MFLOP").map(|x| x.0).and_then(|x| x.trim_end().rsplit_once(' ')).map(|x| x.0.trim_end().to_string()).unwrap_or_else(|| i.to_string());
            let info = format!("{}: {} {:6.1} MFLOP", if chain { "chain" } else { "fused" }, st.iter().map(|p| short(&p.info)).collect::<Vec<_>>().join(" | "), mflop);
            let mut bufs: Vec<usize> = binds.iter().map(|b| b.0).collect();
            let groups = if chain { [1, 1, 1] } else if let Some((_, n)) = pack { [n, 1, 1] } else { st[0].groups };
            let kind = st[0].kind;
            drop(cs);
            let wb = self.upload(&wall);
            bufs.push(wb);
            bufs.push(self.upload_as(&ball, false));
            let (src, nv) = uniform_weights(weights_first(src), to_bytes(&wall, self.half).len() / 16, to_bytes(&ball, false).len() / 16, wspace);
            let pipe = self.kernel(&name, src);
            self.fused += st.len() - 1;
            self.pend.push(Pending { pipe, bufs, outs: 1, params: vec![1; r4(st.len())], groups, kind, info, conv: None, wviews: Some((wb, nv)) });
        }
    }

    fn binary(&mut self, n: &onnx::NodeProto, op: u32) -> Result<()> {
        let (an, bn) = (&n.input[0], &n.input[1]);
        let (ta, tb) = (self.get(an)?, self.get(bn)?);
        if op < 3 && !self.is_const(an) && !self.is_const(bn) && ta.shape == tb.shape && ta.layout == Layout::Blk && tb.layout == Layout::Blk {
            // Two blocked tensors of the same shape: the result stays blocked (and may be placed in a
            // concat). + - * keep the zero borders zero, so the op just runs over the whole planes.
            let o = self.alloc_blk(&n.output[0], ta.shape.clone());
            let ((ao, len), (bo, _), (oo, _)) = (self.flat(&ta), self.flat(&tb), self.flat(&o));
            let u = |v: usize| v as u32;
            let p = [u(len / 4), 1, 1, u(len / 4), 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, op, u(ao / 4), u(bo / 4), u(oo / 4)];
            self.push(K::Binary(true, 1), &[ta.buf, tb.buf, o.buf], &p, groups1d(len / 4), "eltwise");
            self.t.insert(n.output[0].clone(), o);
            return Ok(());
        }
        if !self.is_const(an) && !self.is_const(bn) && ta.shape == tb.shape && ta.shape.len() == 4 && ta.shape[0] == 1 && ta.layout != tb.layout
            && ta.layout != Layout::Img && tb.layout != Layout::Img {
            // One blocked and one plain tensor: the result is blocked (what the usual next op, a conv,
            // wants), computed pixel by pixel straight from both layouts.
            let o = self.alloc_blk(&n.output[0], ta.shape.clone());
            for ((pa, pb), po) in ta.pieces(self.half).into_iter().zip(tb.pieces(self.half)).zip(o.pieces(self.half)) {
                self.emit_binary(op, pa.0, (ta.buf, pa.2, pa.1), (tb.buf, pb.2, pb.1), (o.buf, po.2, po.1));
            }
            self.t.insert(n.output[0].clone(), o);
            return Ok(());
        }
        let (a, b) = (self.plain(&ta), self.plain(&tb));
        let r = a.shape.len().max(b.shape.len());
        let (a4, b4) = (pad4(&a.shape), pad4(&b.shape));
        let shape4: [usize; 4] = std::array::from_fn(|d| a4[d].max(b4[d]));
        for d in 0..4 { if (a4[d] != shape4[d] && a4[d] != 1) || (b4[d] != shape4[d] && b4[d] != 1) { bail!("{}: cannot broadcast {:?} {:?}", n.name, a.shape, b.shape); } }
        let out = self.alloc_plain(&n.output[0], shape4[4 - r..].to_vec());
        // broadcast: a size-1 dim of an operand gets stride 0
        let st = |t: &Tens| { let (s4, st, _) = t.view(); std::array::from_fn::<usize, 4, _>(|d| if s4[d] == 1 && shape4[d] != 1 { 0 } else { st[d] }) };
        let (_, os, ooff) = out.view();
        self.emit_binary(op, shape4, (a.buf, a.off, st(&a)), (b.buf, b.off, st(&b)), (out.buf, ooff, os));
        self.t.insert(n.output[0].clone(), out);
        Ok(())
    }
    /// out[i] = a[i] op b[i] over a 4-D index space; every operand is (buffer, element offset, strides).
    fn emit_binary(&mut self, op: u32, shape4: [usize; 4], a: (usize, usize, [usize; 4]), b: (usize, usize, [usize; 4]), o: (usize, usize, [usize; 4])) {
        let mut shape4 = shape4;
        let ((abuf, mut aoff, mut sa), (bbuf, mut boff, mut sb), (obuf, mut ooff, mut os)) = (a, b, o);
        let mut v4 = false;
        if let Some(d) = vec4_dim(&shape4, &[sa, sb, os], &[aoff, boff, ooff]) {
            for e in 0..4 { if e != d { sa[e] /= 4; sb[e] /= 4; os[e] /= 4; } }
            shape4[d] /= 4; aoff /= 4; boff /= 4; ooff /= 4;
            v4 = true;
        }
        let mut st = [sa, sb, os];
        let kern = K::Binary(v4, lane_order(&mut shape4, &mut st));
        let [sa, sb, os] = st;
        let len = prod(&shape4);
        let u = |v: usize| v as u32;
        let p = [u(len), u(shape4[1]), u(shape4[2]), u(shape4[3]), u(sa[0]), u(sa[1]), u(sa[2]), u(sa[3]), u(sb[0]), u(sb[1]), u(sb[2]), u(sb[3]),
                 u(os[0]), u(os[1]), u(os[2]), u(os[3]), op, u(aoff), u(boff), u(ooff)];
        self.push(kern, &[abuf, bbuf, obuf], &p, groups1d(len), "eltwise");
    }

    /// Uniforms of the pooling / resize kernels (shaders::BLK_P).
    fn blk_params(&self, x: &Tens, o: &Tens, k: usize, s: usize, pad: usize, sy: usize, sx: usize) -> [u32; 16] {
        let (xg, yg) = (x.geo(self.half), o.geo(self.half));
        [x.shape[1].div_ceil(xg.chunk), x.shape[2], x.shape[3], o.shape[2], o.shape[3], k, s, pad,
         xg.row, xg.plane, x.blk_base(self.half), yg.row, yg.plane, o.blk_base(self.half), sy, sx].map(|v| v as u32)
    }

    fn node(&mut self, n: &onnx::NodeProto) -> Result<()> {
        match n.op_type.as_str() {
            "Add" => self.binary(n, 0)?,
            "Sub" => self.binary(n, 1)?,
            "Mul" => self.binary(n, 2)?,
            "Div" => self.binary(n, 3)?,
            "Sigmoid" => {
                let x = self.get(&n.input[0])?;
                if self.fwd.alias.contains(&n.output[0]) {
                    // its producers applied the sigmoid while writing it
                    self.copies_saved += 1;
                    self.t.insert(n.output[0].clone(), x);
                } else if x.layout == Layout::Blk {
                    let o = self.alloc_blk(&n.output[0], x.shape.clone());
                    self.copy_chw(&x, &o, 1, "eltwise");
                    self.t.insert(n.output[0].clone(), o);
                } else {
                    let o = self.alloc_plain(&n.output[0], x.shape.clone());
                    let (s4, sst, soff) = x.view();
                    let (_, ost, ooff) = o.view();
                    self.copy_op(x.buf, soff, sst, o.buf, ooff, ost, s4, 1, "eltwise");
                    self.t.insert(n.output[0].clone(), o);
                }
            }
            "Conv" => { self.conv(n, 0, &n.output[0], None)?; }
            "MaxPool" => {
                let x = self.get(&n.input[0])?;
                let x = self.blk(&x)?;
                let ks = n.ints("kernel_shape"); let st = n.ints("strides"); let pads = n.ints("pads");
                let (k, s, pad) = (ks[0] as usize, *st.first().unwrap_or(&1) as usize, *pads.first().unwrap_or(&0) as usize);
                let (c, ih, iw) = (x.shape[1], x.shape[2], x.shape[3]);
                if pad >= k || ks.iter().any(|&v| v as usize != k) || st.iter().any(|&v| v as usize != s) || pads.iter().any(|&v| v as usize != pad) {
                    bail!("{}: only square pooling windows with uniform stride and padding < window", n.name);
                }
                let (oh, ow) = ((ih + 2 * pad - k) / s + 1, (iw + 2 * pad - k) / s + 1);
                let o = self.alloc_blk(&n.output[0], vec![1, c, oh, ow]);
                let p = self.blk_params(&x, &o, k, s, pad, 1, 1);
                self.push(K::MaxPool, &[x.buf, o.buf], &p, groups1d(oh * ow * p[0] as usize), "pool");
                self.t.insert(n.output[0].clone(), o);
            }
            "Concat" => {
                let ins: Vec<Tens> = n.input.iter().map(|i| self.get(i)).collect::<Result<_>>()?;
                let r = ins[0].shape.len();
                let axis = { let a = n.ai("axis", 0); if a < 0 { (a + r as i64) as usize } else { a as usize } };
                let total: usize = ins.iter().map(|t| t.shape[axis]).sum();
                let mut shape = ins[0].shape.clone();
                shape[axis] = total;
                let chunk = if self.half { 8 } else { 4 };
                // blocked if every input starts on a block boundary
                if r == 4 && axis == 1 && shape[0] == 1 && total % 8 == 0 && ins.iter().any(|t| t.layout == Layout::Blk)
                    && ins[..ins.len() - 1].iter().all(|t| t.shape[1] % chunk == 0) {
                    let o = self.alloc_blk(&n.output[0], shape.clone());
                    let mut coff = 0;
                    for t in &ins {
                        let dst = Tens { shape: t.shape.clone(), off: o.off + coff, ..o.clone() };
                        if t.layout == Layout::Blk && t.buf == o.buf && t.off == dst.off {
                            self.copies_saved += 1; // already written in place
                        } else if t.layout == Layout::Blk && t.shape[1] % chunk == 0 {
                            let ((so, len), (d, _)) = (self.flat(t), self.flat(&dst));
                            self.copy(t.buf, so, [0, 0, 0, 1], o.buf, d, [0, 0, 0, 1], [1, 1, 1, len], "concat");
                        } else {
                            self.copy_chw(t, &dst, 0, "concat");
                        }
                        coff += t.shape[1];
                    }
                    self.t.insert(n.output[0].clone(), o);
                } else {
                    let o = self.alloc_plain(&n.output[0], shape.clone());
                    let (_, ost, ooff) = o.view();
                    let ax4 = axis + 4 - r;
                    let mut off = 0;
                    for t in &ins {
                        let t = self.plain(t);
                        let (s4, sst, soff) = t.view();
                        let doff = ooff + off * ost[ax4];
                        if t.buf == o.buf && soff == doff && (0..4).all(|d| s4[d] == 1 || sst[d] == ost[d]) {
                            self.copies_saved += 1; // already written in place
                        } else {
                            self.copy(t.buf, soff, sst, o.buf, doff, ost, s4, "concat");
                        }
                        off += t.shape[axis];
                    }
                    self.t.insert(n.output[0].clone(), o);
                }
            }
            "Split" => {
                let x = self.get(&n.input[0])?;
                let r = x.shape.len();
                let axis = { let a = n.ai("axis", 0); if a < 0 { (a + r as i64) as usize } else { a as usize } };
                let sizes = split_sizes(self, n, x.shape[axis])?;
                if x.layout == Layout::Blk && axis == 1 && sizes.iter().all(|s| s % 8 == 0) {
                    // channel split of a blocked tensor: zero-copy sub-views
                    let mut start = 0;
                    for (o_name, &sz) in n.output.iter().zip(&sizes) {
                        let mut shape = x.shape.clone();
                        shape[1] = sz;
                        self.t.insert(o_name.clone(), Tens { shape, off: x.off + start, ..x.clone() });
                        self.copies_saved += 1;
                        start += sz;
                    }
                } else {
                    let x = self.plain(&x);
                    let (_, sst, _) = x.view();
                    let ax4 = axis + 4 - r;
                    let mut start = 0;
                    for (o_name, &sz) in n.output.iter().zip(&sizes) {
                        let mut shape = x.shape.clone();
                        shape[axis] = sz;
                        let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                        let s4 = pad4(&shape);
                        self.copy(x.buf, x.off + start * sst[ax4], sst, o.buf, 0, contiguous(&s4), s4, "split");
                        start += sz;
                        self.t.insert(o_name.clone(), o);
                    }
                }
            }
            "Reshape" => {
                let x = self.get(&n.input[0])?;
                let x = self.plain(&x);
                let spec = self.konst(&n.input[1])?.i.clone();
                let mut shape: Vec<usize> = spec.iter().enumerate().map(|(i, &d)| if d == 0 { x.shape[i] } else if d < 0 { 0 } else { d as usize }).collect();
                if let Some(pos) = spec.iter().position(|&d| d < 0) {
                    let known: usize = shape.iter().enumerate().filter(|&(i, _)| i != pos).map(|(_, &d)| d).product();
                    shape[pos] = prod(&x.shape) / known;
                }
                if prod(&shape) != prod(&x.shape) { bail!("{}: bad reshape {:?} -> {:?}", n.name, x.shape, shape); }
                // spread-out channels survive a reshape that keeps the channel dim
                let x = if x.packed() || (shape.len() >= 3 && shape[0] == 1 && shape[1] == x.shape[1]) { x } else { self.contig(&x, false) };
                let cs = if x.packed() { 0 } else { x.cs };
                self.t.insert(n.output[0].clone(), Tens { shape, cs, ..x });
            }
            "Transpose" => {
                let x = self.get(&n.input[0])?;
                let x = self.plain(&x);
                let r = x.shape.len();
                let perm: Vec<usize> = { let p = n.ints("perm"); if p.is_empty() { (0..r).rev().collect() } else { p.iter().map(|&v| v as usize).collect() } };
                if self.half && r >= 2 && self.swap_b.contains(&n.output[0]) && x.shape[r - 1] % 8 == 0 && x.shape[r - 2] % 8 == 0
                    && (0..r).all(|i| perm[i] == if i == r - 1 { r - 2 } else if i == r - 2 { r - 1 } else { i }) {
                    // swaps the last two dims for a MatMul: that reads it transposed instead
                    let x = self.contig(&x, true);
                    self.swapped.insert(n.output[0].clone(), x);
                    self.copies_saved += 1;
                    return Ok(());
                }
                let in_st = x.view().1[4 - r..].to_vec();
                let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
                let mut sst = [0usize; 4];
                for i in 0..r { sst[4 - r + i] = in_st[perm[i]]; }
                let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                let s4 = pad4(&shape);
                self.copy(x.buf, x.off, sst, o.buf, 0, contiguous(&s4), s4, "transpose");
                self.t.insert(n.output[0].clone(), o);
            }
            "Slice" => {
                let x = self.get(&n.input[0])?;
                let x = self.plain(&x);
                let r = x.shape.len();
                let starts = self.konst(&n.input[1])?.i.clone();
                let ends = self.konst(&n.input[2])?.i.clone();
                let axes: Vec<i64> = match n.input.get(3) { Some(a) if !a.is_empty() => self.konst(a)?.i.clone(), _ => (0..starts.len() as i64).collect() };
                let steps: Vec<i64> = match n.input.get(4) { Some(a) if !a.is_empty() => self.konst(a)?.i.clone(), _ => vec![1; starts.len()] };
                let (_, mut sst, mut soff) = x.view();
                let mut shape = x.shape.clone();
                for j in 0..starts.len() {
                    let a = if axes[j] < 0 { (axes[j] + r as i64) as usize } else { axes[j] as usize };
                    let d = x.shape[a] as i64;
                    if steps[j] <= 0 { bail!("{}: only positive slice steps", n.name); }
                    let norm = |v: i64| if v < 0 { (v + d).max(0) } else { v.min(d) };
                    let (b, e) = (norm(starts[j]), norm(ends[j]));
                    let len = if e > b { ((e - b) as usize).div_ceil(steps[j] as usize) } else { 0 };
                    let a4 = a + 4 - r;
                    soff += b as usize * sst[a4];
                    sst[a4] *= steps[j] as usize;
                    shape[a] = len;
                }
                let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                let s4 = pad4(&shape);
                self.copy(x.buf, soff, sst, o.buf, 0, contiguous(&s4), s4, "slice");
                self.t.insert(n.output[0].clone(), o);
            }
            "Resize" => {
                let x = self.get(&n.input[0])?;
                if n.astr("mode") != "nearest" { bail!("{}: only nearest resize", n.name); }
                let scales = self.konst(n.input.get(2).context("Resize without scales")?)?.f.clone();
                if scales.len() != 4 || scales[0] != 1.0 || scales[1] != 1.0 || scales[2].fract() != 0.0 || scales[3].fract() != 0.0 {
                    bail!("{}: only integer spatial upscaling, got {scales:?}", n.name);
                }
                let (sy, sx) = (scales[2] as usize, scales[3] as usize);
                let shape = vec![x.shape[0], x.shape[1], x.shape[2] * sy, x.shape[3] * sx];
                if x.layout == Layout::Blk {
                    let o = self.alloc_blk(&n.output[0], shape.clone());
                    let p = self.blk_params(&x, &o, 1, 1, 0, sy, sx);
                    self.push(K::Resize, &[x.buf, o.buf], &p, groups1d(x.shape[2] * x.shape[3] * p[0] as usize), "resize");
                    self.t.insert(n.output[0].clone(), o);
                } else {
                    let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                    let (s4, sst, soff) = x.view();
                    let (_, ost, ooff) = o.view();
                    for dy in 0..sy { for dx in 0..sx {
                        self.copy(x.buf, soff, sst, o.buf, ooff + dy * ost[2] + dx * ost[3], [ost[0], ost[1], ost[2] * sy, ost[3] * sx], s4, "resize");
                    }}
                    self.t.insert(n.output[0].clone(), o);
                }
            }
            "MatMul" => {
                if let Some(b) = self.swapped.get(&n.input[1]).cloned() {
                    // A x transpose(B), B stored [.., N, K]
                    let a = self.get(&n.input[0])?;
                    let a = self.contig(&a, true);
                    let (ra, rb) = (a.shape.len(), b.shape.len());
                    let (m, k, nn, k2) = (a.shape[ra - 2], a.shape[ra - 1], b.shape[rb - 2], b.shape[rb - 1]);
                    let (ba, bb) = (prod(&a.shape[..ra - 2]), prod(&b.shape[..rb - 2]));
                    if k == k2 && ba == bb && m % 8 == 0 {
                        let mut shape = a.shape[..ra - 2].to_vec();
                        shape.extend([m, nn]);
                        let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                        self.push(K::MatMul8T, &[a.buf, b.buf, o.buf], &[ba as u32, m as u32, k as u32, nn as u32], groups1d(ba * m / 8 * nn), "matmul");
                        self.t.insert(n.output[0].clone(), o);
                        return Ok(());
                    }
                    // no kernel for these shapes: transpose after all
                    let mut shape = b.shape.clone();
                    shape.swap(rb - 1, rb - 2);
                    let (_, mut sst, soff) = b.view();
                    sst.swap(2, 3);
                    let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                    let s4 = pad4(&shape);
                    self.copy(b.buf, soff, sst, o.buf, 0, contiguous(&s4), s4, "transpose");
                    self.t.insert(n.input[1].clone(), o);
                }
                let (a, b) = (self.get(&n.input[0])?, self.get(&n.input[1])?);
                let (a, b) = (self.contig(&a, true), self.contig(&b, true));
                let (ra, rb) = (a.shape.len(), b.shape.len());
                let (m, k, k2, nn) = (a.shape[ra - 2], a.shape[ra - 1], b.shape[rb - 2], b.shape[rb - 1]);
                let (ba, bb) = (prod(&a.shape[..ra - 2]), prod(&b.shape[..rb - 2]));
                if k != k2 || ba != bb || a.off != 0 || b.off != 0 { bail!("{}: matmul {:?} x {:?} not supported", n.name, a.shape, b.shape); }
                let mut shape = a.shape[..ra - 2].to_vec();
                shape.extend([m, nn]);
                let o = Tens::plain(shape.clone(), self.new_buf(prod(&shape)));
                if self.half && k % 8 == 0 && nn % 8 == 0 {
                    self.push(K::MatMul8, &[a.buf, b.buf, o.buf], &[ba as u32, m as u32, k as u32, nn as u32], groups1d(ba * m * nn / 8), "matmul");
                } else if m % 4 == 0 && nn % 4 == 0 {
                    self.push(K::MatMul4, &[a.buf, b.buf, o.buf], &[ba as u32, m as u32, k as u32, nn as u32], groups1d(ba * m / 4 * nn / 4), "matmul");
                } else {
                    self.push(K::MatMul, &[a.buf, b.buf, o.buf], &[ba as u32, m as u32, k as u32, nn as u32], groups1d(ba * m * nn.div_ceil(4)), "matmul");
                }
                self.t.insert(n.output[0].clone(), o);
            }
            "Softmax" => {
                let x = self.get(&n.input[0])?;
                let x = self.contig(&x, true);
                let r = x.shape.len() as i64;
                let axis = n.ai("axis", -1);
                if axis != -1 && axis != r - 1 { bail!("{}: softmax only over the last axis", n.name); }
                if x.off != 0 { bail!("{}: softmax of a view", n.name); }
                let len = *x.shape.last().unwrap();
                let rows = prod(&x.shape) / len;
                let o = Tens::plain(x.shape.clone(), self.new_buf(prod(&x.shape)));
                let chunk = if self.half { 8 } else { 4 };
                if len % chunk == 0 {
                    self.push(K::SoftmaxV, &[x.buf, o.buf], &[rows as u32, (len / chunk) as u32], groups1d(rows), "softmax");
                } else {
                    self.push(K::Softmax, &[x.buf, o.buf], &[rows as u32, len as u32], groups1d(rows), "softmax");
                }
                self.t.insert(n.output[0].clone(), o);
            }
            op => bail!("unsupported op {op} ({})", n.name),
        }
        Ok(())
    }
}

/// The graph input: an image [1,C,H,W] is uploaded straight into the blocked layout (the CPU
/// transposes it while converting the number format anyway), anything else in its logical order.
fn input_tens(shape: &[usize], buf: usize, img: bool) -> Tens {
    if img { Tens { shape: shape.to_vec(), layout: Layout::Img, buf, off: 0, cs: 0 } }
    else if shape.len() == 4 && shape[0] == 1 { Tens { shape: shape.to_vec(), layout: Layout::Blk, buf, off: 0, cs: 0 } }
    else { Tens::plain(shape.to_vec(), buf) }
}

fn split_sizes(b: &Builder, n: &onnx::NodeProto, dim: usize) -> Result<Vec<usize>> {
    Ok(match n.input.get(1) {
        Some(s) if !s.is_empty() => b.konst(s)?.i.iter().map(|&v| v as usize).collect(),
        _ => { let a = n.ints("split"); if !a.is_empty() { a.iter().map(|&v| v as usize).collect() } else { vec![dim / n.output.len(); n.output.len()] } }
    })
}

type Fuse = HashMap<usize, (Option<(usize, usize)>, Option<usize>)>;
/// Which node index produces each tensor, and what each conv kernel can do besides the conv: conv idx ->
/// (the Sigmoid and Mul of a Conv->Sigmoid->Mul chain (SiLU), an Add that is the only user of the result).
fn analyse(m: &onnx::Model) -> (HashMap<String, usize>, Fuse) {
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for n in &m.nodes { for i in &n.input { *uses.entry(i.as_str()).or_default() += 1; } }
    for o in &m.outputs { *uses.entry(o.as_str()).or_default() += 1; }
    let mut producer = HashMap::new();
    for (i, n) in m.nodes.iter().enumerate() { for o in &n.output { producer.insert(o.clone(), i); } }
    let mut fuse = HashMap::new();
    for (ci, n) in m.nodes.iter().enumerate() {
        if n.op_type != "Conv" { continue; }
        let y = &n.output[0];
        let silu = (|| {
            let si = m.nodes.iter().position(|s| s.op_type == "Sigmoid" && s.input[0] == *y)?;
            let so = &m.nodes[si].output[0];
            let mi = m.nodes.iter().position(|mm| mm.op_type == "Mul" && mm.input.len() == 2
                && ((mm.input[0] == *y && mm.input[1] == *so) || (mm.input[1] == *y && mm.input[0] == *so)))?;
            (uses.get(y.as_str()) == Some(&2) && uses.get(so.as_str()) == Some(&1)).then_some((si, mi))
        })();
        let out = match silu { Some((_, mi)) => &m.nodes[mi].output[0], None => y };
        let add = m.nodes.iter().position(|a| a.op_type == "Add" && a.input.len() == 2 && a.input.contains(out) && a.input[0] != a.input[1])
            .filter(|_| uses.get(out.as_str()) == Some(&1));
        if silu.is_some() || add.is_some() { fuse.insert(ci, (silu, add)); }
    }
    (producer, fuse)
}

/// An attention block as PyTorch exports it: qkv conv -> Reshape [1, heads, 2 kd + vd, N] -> Split (q, k, v)
/// -> softmax(transpose(q * scale) . k) -> v . transpose(attention) -> Reshape [1, heads * vd, H, W]
/// -> + conv(v reshaped the same way).
struct AttnPat { skip: Vec<usize>, pe: usize, heads: usize, kd: usize, vd: usize, scale: f32, shape: Vec<usize>, v4: String, sum: String }

fn find_attention(m: &onnx::Model, ci: usize) -> Option<AttnPat> {
    let n = &m.nodes[ci];
    if n.op_type != "Conv" || n.ai("group", 1) != 1 { return None; }
    let users = |name: &str| -> Vec<usize> {
        if m.outputs.iter().any(|o| o == name) { return vec![]; }
        m.nodes.iter().enumerate().filter(|(_, u)| u.input.iter().any(|i| i == name)).map(|(i, _)| i).collect()
    };
    let only = |name: &str, op: &str| -> Option<usize> { let u = users(name); (u.len() == 1 && m.nodes[u[0]].op_type == op).then(|| u[0]) };
    let ints = |name: &str| m.consts.get(name).map(|c| c.i.clone());
    let swaps = |i: &usize| m.nodes[*i].ints("perm") == [0, 1, 3, 2];
    let rs = only(&n.output[0], "Reshape")?;
    let sh = ints(&m.nodes[rs].input[1])?;
    let sp = only(&m.nodes[rs].output[0], "Split")?;
    let spn = &m.nodes[sp];
    let sizes = ints(spn.input.get(1)?)?;
    if sh.len() != 4 || sh[0] != 1 || spn.ai("axis", 0) != 2 || sizes.len() != 3 || spn.output.len() != 3 || sizes[0] != sizes[1] || sizes.iter().sum::<i64>() != sh[2] { return None; }
    let (q, k, v) = (&spn.output[0], &spn.output[1], &spn.output[2]);
    let mul = only(q, "Mul")?;
    let scale = m.nodes[mul].input.iter().find_map(|i| m.consts.get(i)).filter(|c| c.f.len() == 1)?.f[0];
    let tq = only(&m.nodes[mul].output[0], "Transpose").filter(swaps)?;
    let mm = only(&m.nodes[tq].output[0], "MatMul")?;
    if only(k, "MatMul")? != mm || m.nodes[mm].input[1] != *k { return None; }
    let sm = only(&m.nodes[mm].output[0], "Softmax")?;
    if !matches!(m.nodes[sm].ai("axis", -1), -1 | 3) { return None; }
    let ta = only(&m.nodes[sm].output[0], "Transpose").filter(swaps)?;
    let mv = only(&m.nodes[ta].output[0], "MatMul")?;
    let vu = users(v);
    if m.nodes[mv].input[0] != *v || vu.len() != 2 { return None; }
    let rv = *vu.iter().find(|&&i| i != mv)?;
    if m.nodes[rv].op_type != "Reshape" { return None; }
    let ro = only(&m.nodes[mv].output[0], "Reshape")?;
    let shape = ints(&m.nodes[rv].input[1])?;
    let (heads, kd, vd) = (sh[1] as usize, sizes[0] as usize, sizes[2] as usize);
    let pe = only(&m.nodes[rv].output[0], "Conv")?;
    let add = only(&m.nodes[pe].output[0], "Add")?;
    if only(&m.nodes[ro].output[0], "Add")? != add || ints(&m.nodes[ro].input[1])? != shape || shape.iter().any(|&d| d <= 0) || shape.iter().product::<i64>() != sh[1] * sizes[2] * sh[3] { return None; }
    (heads >= 1 && kd >= 8 && kd % 8 == 0 && vd >= 8 && vd % 8 == 0).then(|| AttnPat {
        skip: vec![rs, sp, mul, tq, mm, sm, ta, mv, rv, ro, pe, add], pe, heads, kd, vd, scale,
        shape: shape.iter().map(|&d| d as usize).collect(), v4: m.nodes[rv].output[0].clone(), sum: m.nodes[add].output[0].clone() })
}

/// The box decode at the end of a YOLO head, which the CPU does on the read-back output instead of the
/// GPU in eight tiny dispatches: d = [1, 4, N] distances (left-top, right-bottom) from the anchors ->
/// x1y1 = a1 - d[0..2], x2y2 = a2 + d[2..4] -> [(x1y1 + x2y2) / div, x2y2 - x1y1] * s, which is the
/// first input of the Concat that makes the model output. The GPU then just leaves d in those rows.
struct DecodePat { skip: Vec<usize>, d: String, out: String, a1: Vec<f32>, a2: Vec<f32>, div: f32, s: Vec<f32> }

impl DecodePat {
    /// Decode rows 0..4 of the output [1, C, N] in place (same operations in the same order as the graph).
    fn apply(&self, v: &mut [f32]) {
        let n = self.s.len();
        for c in 0..2 {
            for i in 0..n {
                let (x1, x2) = (self.a1[c * n + i] - v[c * n + i], self.a2[c * n + i] + v[(2 + c) * n + i]);
                v[c * n + i] = (x1 + x2) / self.div * self.s[i];
                v[(2 + c) * n + i] = (x2 - x1) * self.s[i];
            }
        }
    }
}

impl DecodePat {
    /// The same for the four values `d` of anchor `i` alone.
    fn one(&self, i: usize, d: [f32; 4]) -> [f32; 4] {
        let n = self.s.len();
        let mut o = [0f32; 4];
        for c in 0..2 {
            let (x1, x2) = (self.a1[c * n + i] - d[c], self.a2[c * n + i] + d[2 + c]);
            o[c] = (x1 + x2) / self.div * self.s[i];
            o[2 + c] = (x2 - x1) * self.s[i];
        }
        o
    }
}

fn find_decode(m: &onnx::Model, i: usize) -> Option<DecodePat> {
    let n = &m.nodes[i];
    if n.op_type != "Slice" || std::env::var("YVK_CPU_DECODE").is_ok_and(|v| v == "0") { return None; }
    let users = |name: &str| -> Vec<usize> {
        if m.outputs.iter().any(|o| o == name) { return vec![]; }
        m.nodes.iter().enumerate().filter(|(_, u)| u.input.iter().any(|i| i == name)).map(|(i, _)| i).collect()
    };
    let only = |name: &str, op: &str| -> Option<usize> { let u = users(name); (u.len() == 1 && m.nodes[u[0]].op_type == op).then(|| u[0]) };
    // (start, end, axis) of a Slice without steps
    let range = |k: usize| -> Option<[i64; 3]> {
        let s = &m.nodes[k];
        if s.op_type != "Slice" || s.input.len() != 4 { return None; }
        let one = |j: usize| m.consts.get(&s.input[j]).filter(|c| c.i.len() == 1).map(|c| c.i[0]);
        Some([one(1)?, one(2)?, one(3)?])
    };
    let d = &n.input[0];
    let du = users(d);
    if du.len() != 2 || du[0] != i || range(du[0])? != [0, 2, 1] || range(du[1])? != [2, 4, 1] { return None; }
    let (lt, rb) = (&m.nodes[du[0]].output[0], &m.nodes[du[1]].output[0]);
    let (sub, add) = (only(lt, "Sub")?, only(rb, "Add")?);
    let (sn, an) = (&m.nodes[sub], &m.nodes[add]);
    if sn.input[1] != *lt { return None; }
    let a1 = m.consts.get(&sn.input[0])?;
    let a2 = an.input.iter().find_map(|x| m.consts.get(x))?;
    let (x1, x2) = (&sn.output[0], &an.output[0]);
    let (u1, u2) = (users(x1), users(x2));
    if u1.len() != 2 || u2.len() != 2 { return None; }
    let sum = *u1.iter().find(|&&k| m.nodes[k].op_type == "Add")?;
    let dif = *u1.iter().find(|&&k| m.nodes[k].op_type == "Sub")?;
    if !u2.contains(&sum) || !u2.contains(&dif) || m.nodes[dif].input[0] != *x2 || m.nodes[dif].input[1] != *x1 { return None; }
    let div = only(&m.nodes[sum].output[0], "Div")?;
    if m.nodes[div].input[0] != m.nodes[sum].output[0] { return None; }
    let dv = m.consts.get(&m.nodes[div].input[1]).filter(|c| c.f.len() == 1)?.f[0];
    let cat = only(&m.nodes[div].output[0], "Concat")?;
    if only(&m.nodes[dif].output[0], "Concat")? != cat || m.nodes[cat].ai("axis", 0) != 1
        || m.nodes[cat].input != [m.nodes[div].output[0].clone(), m.nodes[dif].output[0].clone()] { return None; }
    let mul = only(&m.nodes[cat].output[0], "Mul")?;
    let s = m.nodes[mul].input.iter().find_map(|x| m.consts.get(x))?;
    let out = &m.nodes[mul].output[0];
    let fin = only(out, "Concat")?;
    let nn = s.f.len();
    if m.nodes[fin].input[0] != *out || m.nodes[fin].ai("axis", 0) != 1 || m.outputs != [m.nodes[fin].output[0].clone()]
        || a1.shape != [1, 2, nn] || a2.shape != [1, 2, nn] || a1.f.len() != 2 * nn || a2.f.len() != 2 * nn { return None; }
    Some(DecodePat { skip: vec![du[0], du[1], sub, add, sum, dif, div, cat, mul], d: d.clone(), out: out.clone(), a1: a1.f.clone(), a2: a2.f.clone(), div: dv, s: s.f.clone() })
}

/// The max-pools starting at node `i` that one kernel can do (`Builder::pool_chain`): odd square windows,
/// stride 1, "same" padding, each one reading the one before (up to 3: the SPPF block). YVK_POOLS=0: off.
fn find_pools(m: &onnx::Model, i: usize) -> Option<Vec<usize>> {
    let same = |n: &onnx::NodeProto, k: i64| n.op_type == "MaxPool" && n.ints("kernel_shape") == [k, k] && n.ints("strides").iter().all(|&s| s == 1)
        && n.ints("pads") == [k / 2; 4] && n.ints("dilations").iter().all(|&d| d == 1) && n.ai("ceil_mode", 0) == 0 && n.output.len() == 1;
    let n = &m.nodes[i];
    let k = *n.ints("kernel_shape").first()?;
    if k < 3 || k % 2 == 0 || k > 7 || !same(n, k) || std::env::var("YVK_POOLS").is_ok_and(|v| v == "0") { return None; }
    let mut chain = vec![i];
    while chain.len() < 3 {
        let out = &m.nodes[*chain.last().unwrap()].output[0];
        let Some(j) = (i + 1..m.nodes.len()).find(|&j| !chain.contains(&j) && same(&m.nodes[j], k) && m.nodes[j].input[0] == *out) else { break };
        chain.push(j);
    }
    Some(chain)
}

/// A 1x1 conv whose input is Concat(Resize nearest x2 (a), b) (in either order) and nothing else reads
/// the Resize or the Concat: what follows every Upsample of a YOLO neck. See `Builder::upconv`. YVK_UPCONV=0: off.
struct UpPat { concat: usize, conv: usize, a: String, b: String, a_first: bool }

fn find_upconv(m: &onnx::Model, ri: usize, fuse: &Fuse) -> Option<UpPat> {
    let n = &m.nodes[ri];
    if n.op_type != "Resize" || n.astr("mode") != "nearest" || std::env::var("YVK_UPCONV").is_ok_and(|v| v == "0") { return None; }
    if m.consts.get(n.input.get(2)?)?.f != [1.0, 1.0, 2.0, 2.0] { return None; }
    let users = |name: &str| -> Vec<usize> {
        if m.outputs.iter().any(|o| o == name) { return vec![]; }
        m.nodes.iter().enumerate().filter(|(_, u)| u.input.iter().any(|i| i == name)).map(|(i, _)| i).collect()
    };
    let only = |name: &str, op: &str| -> Option<usize> { let u = users(name); (u.len() == 1 && m.nodes[u[0]].op_type == op).then(|| u[0]) };
    let up = &n.output[0];
    let ci = only(up, "Concat")?;
    let cat = &m.nodes[ci];
    if cat.input.len() != 2 || cat.ai("axis", 0) != 1 || cat.input[0] == cat.input[1] { return None; }
    let a_first = cat.input[0] == *up;
    let vi = only(&cat.output[0], "Conv")?;
    let cv = &m.nodes[vi];
    if cv.input[0] != cat.output[0] || cv.input[1..].contains(&cat.output[0]) || cv.ai("group", 1) != 1 || cv.ints("kernel_shape") != [1, 1]
        || cv.ints("strides").iter().any(|&s| s != 1) || cv.ints("pads").iter().any(|&p| p != 0) || cv.ints("dilations").iter().any(|&d| d != 1) { return None; }
    // the conv's result has to be an ordinary blocked tensor: no residual Add in its kernel, and a Conv or Split reads it
    let f = fuse.get(&vi);
    if f.is_some_and(|f| f.1.is_some()) { return None; }
    let out = match f { Some(&(Some((_, mi)), _)) => &m.nodes[mi].output[0], _ => &cv.output[0] };
    if !users(out).iter().any(|&u| matches!(m.nodes[u].op_type.as_str(), "Conv" | "Split")) { return None; }
    Some(UpPat { concat: ci, conv: vi, a: n.input[0].clone(), b: cat.input[a_first as usize].clone(), a_first })
}

/// Run every node through the builder (handling conv(+SiLU)(+Add) fusion and attention blocks).
fn build_all(b: &mut Builder, m: &onnx::Model, fuse: &Fuse) -> Result<()> {
    let mut skip: HashSet<usize> = fuse.values().filter_map(|f| f.0).flat_map(|(s, mm)| [s, mm]).collect();
    let attn_on = b.half && std::env::var("YVK_ATTN").map(|v| v != "0").unwrap_or(true);
    for (idx, n) in m.nodes.iter().enumerate() {
        if skip.contains(&idx) { continue; }
        if let Some(p) = find_decode(m, idx) {
            let d = b.get(&p.d)?;
            if d.shape == [1, 4, p.s.len()] {
                b.t.insert(p.out.clone(), d);
                skip.extend(p.skip.iter().copied());
                b.decode = Some(p);
                continue;
            }
        }
        if let Some(chain) = find_pools(m, idx) {
            if b.pool_chain(m, &chain)? {
                skip.extend(chain[1..].iter().copied());
                continue;
            }
        }
        if let Some(u) = find_upconv(m, idx, fuse) {
            if b.upconv(m, idx, &u, fuse).with_context(|| format!("planning {} (two-part conv)", m.nodes[u.conv].name))? {
                skip.extend([u.concat, u.conv]);
                continue;
            }
        }
        if let Some(a) = if attn_on && !fuse.contains_key(&idx) { find_attention(m, idx) } else { None } {
            let x = b.get(&n.input[0])?;
            if b.attention_fits(&x, &a) {
                b.attention(m, idx, &a).with_context(|| format!("planning {} (attention)", n.name))?;
                skip.extend(a.skip.iter().copied());
                continue;
            }
        }
        if let Some(&(silu, add)) = fuse.get(&idx) {
            let mo = match silu { Some((_, mi)) => &m.nodes[mi].output[0], None => &n.output[0] };
            let res = add.map(|ai| { let a = &m.nodes[ai]; (a.input.iter().find(|i| *i != mo).unwrap().as_str(), a.output[0].as_str()) });
            let added = b.conv(n, silu.is_some() as u32, mo, res).with_context(|| format!("planning {} (fused Conv)", n.name))?;
            if added { skip.insert(add.unwrap()); }
        } else {
            b.node(n).with_context(|| format!("planning {} ({})", n.name, n.op_type))?;
        }
    }
    Ok(())
}

/// Decide in-place placements: tensors written straight into the blocked concat that consumes them.
fn plan_placement(m: &onnx::Model, dry: &HashMap<String, Tens>, producer: &HashMap<String, usize>, fuse: &Fuse)
    -> (HashMap<String, Place>, HashMap<String, [usize; 3]>) {
    let mut place: HashMap<String, Place> = HashMap::new();
    let mut groups: HashMap<String, [usize; 3]> = HashMap::new();
    let fused_out: HashMap<String, usize> = fuse.iter().filter_map(|(&ci, f)| f.0.map(|(_, mi)| (m.nodes[mi].output[0].clone(), ci))).collect();
    // ops whose blocked output can be written into a view
    let placeable = |name: &str| -> bool {
        if m.outputs.iter().any(|o| o == name) { return false; }
        let Some(t) = dry.get(name) else { return false };
        if t.layout != Layout::Blk || t.shape[1] % 8 != 0 { return false; }
        if fused_out.contains_key(name) { return true; }
        match producer.get(name) {
            Some(&i) => matches!(m.nodes[i].op_type.as_str(), "Conv" | "MaxPool" | "Resize" | "Concat" | "Add" | "Sub" | "Mul" | "Sigmoid"),
            None => false,
        }
    };
    for n in m.nodes.iter().rev() {
        if n.op_type != "Concat" { continue; }
        let out = &n.output[0];
        let Some(ot) = dry.get(out) else { continue };
        if ot.layout != Layout::Blk { continue; }
        let (root, base) = match place.get(out) { Some(p) => (p.root.clone(), p.off), None => {
            groups.insert(out.clone(), [ot.shape[1], ot.shape[2], ot.shape[3]]);
            (out.clone(), 0)
        }};
        // channel offset of every input inside this concat
        let mut offs = vec![];
        let mut off = base;
        for i in &n.input { offs.push(off); off += dry.get(i).map(|t| t.shape[1]).unwrap_or(0); }
        let mut handled_split: HashSet<String> = HashSet::new();
        for (k, i) in n.input.iter().enumerate() {
            let Some(t) = dry.get(i) else { continue };
            if offs[k] % 8 != 0 || t.shape[1] % 8 != 0 { continue; }
            if let Some(&pi) = producer.get(i) {
                let pn = &m.nodes[pi];
                if pn.op_type == "Split" && dry.get(&pn.input[0]).map(|x| x.layout == Layout::Blk).unwrap_or(false) {
                    // Place the split's input so its slices land exactly where this concat wants them:
                    // every split output must be an input of this concat at the matching offset.
                    let x = &pn.input[0];
                    if handled_split.contains(x) || place.contains_key(x) || !placeable(x) { continue; }
                    let mut start = 0;
                    let mut ok = true;
                    let xbase = offs[k] as i64 - pn.output.iter().take_while(|o| *o != i).map(|o| dry[o].shape[1]).sum::<usize>() as i64;
                    for o in &pn.output {
                        let pos = n.input.iter().position(|q| q == o);
                        if pos.map(|p| offs[p] as i64) != Some(xbase + start as i64) { ok = false; break; }
                        start += dry[o].shape[1];
                    }
                    if ok && xbase >= 0 { place.insert(x.clone(), Place { root: root.clone(), off: xbase as usize }); }
                    handled_split.insert(x.clone());
                    continue;
                }
            }
            if !place.contains_key(i) && placeable(i) { place.insert(i.clone(), Place { root: root.clone(), off: offs[k] }); }
        }
    }
    (place, groups)
}

/// Plan which plain tensors are written straight to their place in a later Concat's output, so the
/// concat has nothing left to copy: its inputs get a `Dest` if their producer can honour one (a
/// conv, or a Reshape / Concat that passes it on). A Sigmoid whose input is made of conv results
/// only is handed to those convs as their activation.
fn plan_forward(m: &onnx::Model, dry: &HashMap<String, Tens>, producer: &HashMap<String, usize>, fuse: &Fuse) -> Forward {
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for n in &m.nodes { for i in &n.input { *uses.entry(i.as_str()).or_default() += 1; } }
    for o in &m.outputs { *uses.entry(o.as_str()).or_default() += 1; }
    let fused_out: HashSet<&str> = fuse.values().filter_map(|f| f.0).map(|(_, mi)| m.nodes[mi].output[0].as_str()).collect();
    let fused_conv: HashSet<usize> = fuse.iter().filter(|(_, f)| f.0.is_some()).map(|(&ci, _)| ci).collect();
    // box decodes left to the CPU (result -> input, where the dry run did so): the input then has that one user
    let ident: HashMap<String, String> = (0..m.nodes.len()).filter_map(|i| find_decode(m, i)).filter(|p| dry.get(&p.d).is_some_and(|t| t.shape == [1, 4, p.s.len()]))
        .map(|p| (p.out, p.d)).collect();
    for d in ident.values() { if let Some((k, _)) = m.nodes.iter().flat_map(|n| n.input.iter()).map(|i| (i.as_str(), ())).find(|(i, _)| *i == d.as_str()) { uses.insert(k, 1); } }
    let axis_of = |n: &onnx::NodeProto, r: usize| { let a = n.ai("axis", 0); if a < 0 { (a + r as i64) as usize } else { a as usize } };
    // a plain concat of [1,C,...] tensors along the channels, or of [1,C,N] tensors along N
    let concat_ok = |n: &onnx::NodeProto| -> bool {
        let Some(t) = dry.get(&n.output[0]) else { return false };
        let r = t.shape.len();
        t.layout == Layout::Plain && (r == 3 || r == 4) && t.shape[0] == 1 && (axis_of(n, r) == 1 || (r == 3 && axis_of(n, r) == 2))
    };
    let reshape_ok = |n: &onnx::NodeProto| -> bool {
        let (Some(x), Some(o)) = (dry.get(&n.input[0]), dry.get(&n.output[0])) else { return false };
        x.shape.len() >= 3 && o.shape.len() >= 3 && x.shape[0] == 1 && o.shape[0] == 1 && x.shape[1] == o.shape[1]
    };
    // can the producer of `name` write it to a given place (applying `act`)?
    fn honours(name: &str, act: u32, m: &onnx::Model, producer: &HashMap<String, usize>, uses: &HashMap<&str, usize>, fused_out: &HashSet<&str>, fused_conv: &HashSet<usize>,
               concat_ok: &dyn Fn(&onnx::NodeProto) -> bool, reshape_ok: &dyn Fn(&onnx::NodeProto) -> bool, plain_ok: &dyn Fn(&str) -> bool) -> bool {
        if uses.get(name) != Some(&1) { return false; }
        if fused_out.contains(name) { return act == 0; } // Conv+SiLU
        let Some(&pi) = producer.get(name) else { return false };
        let pn = &m.nodes[pi];
        let rec = |i: &str| honours(i, act, m, producer, uses, fused_out, fused_conv, concat_ok, reshape_ok, plain_ok);
        match pn.op_type.as_str() {
            "Conv" => !fused_conv.contains(&pi),
            "Reshape" => reshape_ok(pn) && rec(&pn.input[0]),
            "Concat" => concat_ok(pn) && (act == 0 || pn.input.iter().all(|i| rec(i))),
            // element-wise results in plain layout can be written anywhere
            "Sigmoid" | "Add" | "Sub" | "Mul" | "Div" => act == 0 && plain_ok(name),
            _ => false,
        }
    }
    let plain_ok = |name: &str| dry.get(name).is_some_and(|t| t.layout == Layout::Plain && t.shape.len() >= 3 && t.shape[0] == 1);
    let hon = |name: &str, act: u32| honours(name, act, m, producer, &uses, &fused_out, &fused_conv, &concat_ok, &reshape_ok, &plain_ok);
    let mut f = Forward::default();
    for n in m.nodes.iter().rev() {
        let o = &n.output[0];
        let Some(ot) = dry.get(o) else { continue };
        // the result of a box decode that is left to the CPU is its input: that goes where the result would
        if let Some(din) = ident.get(o) {
            if let Some(d) = f.dest.get(o).cloned() { if hon(din, d.act) { f.dest.insert(din.clone(), d); } }
            continue;
        }
        // where this node's own result goes: its planned place, or a buffer of its own
        let own = Dest { root: o.clone(), off: 0, cs: if ot.shape.len() >= 2 { prod(&ot.shape[2..]) } else { 0 }, act: 0 };
        let d = f.dest.get(o).cloned().unwrap_or(own);
        let is_root = d.root == *o;
        match n.op_type.as_str() {
            "Concat" if concat_ok(n) => {
                let axis = axis_of(n, ot.shape.len());
                let (mut pos, mut any) = (0, false);
                for i in &n.input {
                    let Some(it) = dry.get(i) else { break };
                    if hon(i, d.act) && !f.dest.contains_key(i) {
                        f.dest.insert(i.clone(), Dest { off: d.off + pos * if axis == 1 { d.cs } else { 1 }, ..d.clone() });
                        any = true;
                    }
                    pos += it.shape[axis];
                }
                if any && is_root { f.roots.insert(o.clone(), prod(&ot.shape)); }
            }
            "Sigmoid" if ot.layout == Layout::Plain && ot.shape.len() >= 3 && ot.shape[0] == 1 && d.act == 0 && hon(&n.input[0], 2) => {
                f.dest.insert(n.input[0].clone(), Dest { act: 2, ..d.clone() });
                f.alias.insert(o.clone());
                if is_root { f.roots.insert(o.clone(), prod(&ot.shape)); }
            }
            "Reshape" if !is_root && reshape_ok(n) && hon(&n.input[0], d.act) => { f.dest.insert(n.input[0].clone(), d); }
            _ => {}
        }
    }
    f
}

/// Compile every kernel, on all CPU cores (Mesa needs up to ~0.3 s for a big conv kernel the
/// first time; afterwards its on-disk shader cache makes this quick).
fn compile(dev: &wgpu::Device, srcs: &[(String, String)]) -> Vec<wgpu::ComputePipeline> {
    let checked = std::env::var("YVK_CHECKED").is_ok();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<wgpu::ComputePipeline>>> = srcs.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        // (YVK_COMPILE_THREADS=1: in order, to match Mesa's V3D_DEBUG output to the kernels)
        let threads = std::env::var("YVK_COMPILE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        for _ in 0..std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(threads) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((_, src)) = srcs.get(i) else { break };
                let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.as_str().into()) };
                // The planner only emits in-bounds accesses, so skip naga's per-access index clamps (YVK_CHECKED=1 keeps them).
                let sm = if checked { dev.create_shader_module(desc) }
                         else { unsafe { dev.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) } };
                let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
                *out[i].lock().unwrap() = Some(pipe);
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

impl Engine {
    /// `half`: store tensors and do the arithmetic in f16 (needs the SHADER_F16 feature).
    pub fn load(path: &str, debug_names: &[String], half: bool) -> Result<Engine> {
        let m = onnx::load(path)?;
        let (in_name, in_shape) = m.inputs.first().context("model has no input")?.clone();
        let (producer, fuse) = analyse(&m);

        // Transposes that only feed the right side of a MatMul whose left side has a multiple of 8 rows.
        let mut swap_b = HashSet::new();
        for n in m.nodes.iter().filter(|n| n.op_type == "Transpose") {
            let users: Vec<_> = m.nodes.iter().filter(|u| u.input.contains(&n.output[0])).collect();
            if users.len() == 1 && users[0].op_type == "MatMul" && users[0].input[1] == n.output[0] && users[0].input[0] != n.output[0] && !m.outputs.contains(&n.output[0])
                && !debug_names.contains(&n.output[0]) && std::env::var("YVK_MATMULT").map(|v| v != "0").unwrap_or(true) { swap_b.insert(n.output[0].clone()); }
        }
        // Pass 1 (dry): shapes and layouts only.
        let mut dry = Builder::new(None, half, &m.consts, HashMap::new(), HashMap::new());
        dry.swap_b = swap_b.clone();
        dry.keep = debug_names.iter().cloned().collect();
        let ib = dry.new_buf(0);
        // An image that only feeds convs is kept as 8-bit pixels on the GPU (YVK_U8IN=0: as floats).
        let img = in_shape.len() == 4 && in_shape[0] == 1 && in_shape[1] <= 3 && std::env::var("YVK_U8IN").map(|v| v != "0").unwrap_or(true)
            && m.nodes.iter().filter(|n| n.input.contains(&in_name)).all(|n| n.op_type == "Conv" && n.ai("group", 1) == 1 && !n.input[1..].contains(&in_name) && n.ints("pads").iter().all(|&p| p <= 1))
            && !debug_names.contains(&in_name) && !m.outputs.contains(&in_name);
        dry.t.insert(in_name.clone(), input_tens(&in_shape, ib, img));
        build_all(&mut dry, &m, &fuse)?;
        let (place, group_shape) = plan_placement(&m, &dry.t, &producer, &fuse);
        if std::env::var("YVK_PLACE").is_ok() {
            let mut v: Vec<_> = place.iter().collect();
            v.sort_by_key(|(k, _)| (*k).clone());
            for (k, p) in v { eprintln!("place {k:50} -> {} @{}", p.root, p.off); }
            eprintln!("{} placements, {} groups", place.len(), group_shape.len());
        }

        // Pass 2: real GPU plan.
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).context("no Vulkan adapter")?;
        let info = ad.get_info();
        if info.device_type == wgpu::DeviceType::Cpu { bail!("only a software Vulkan device ({}) was found", info.name); }
        if half && !ad.features().contains(wgpu::Features::SHADER_F16) { bail!("this GPU has no f16 shader support"); }
        let mut required_features = if half { wgpu::Features::SHADER_F16 } else { wgpu::Features::empty() };
        // Map the input and output buffers themselves instead of copying through staging buffers (YVK_MAP=0: copy).
        let mappable = ad.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) && std::env::var("YVK_MAP").map(|v| v != "0").unwrap_or(true);
        if mappable { required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS; }
        let split = std::env::var("YVK_SPLIT").map(|v| v != "0").unwrap_or(true);
        let subgroups = half && split && ad.features().contains(wgpu::Features::SUBGROUP);
        if subgroups { required_features |= wgpu::Features::SUBGROUP; }
        let (dev, q) = crate::gpu::open_device(&ad, required_features)?;
        let mut b = Builder::new(Some(&dev), half, &m.consts, place, group_shape);
        b.split = subgroups && subgroups_are_batches(&dev, &q);
        b.swap_b = swap_b;
        b.keep = debug_names.iter().cloned().collect();
        if mappable { b.map_out = m.outputs.first().cloned(); }
        // (YVK_FORWARD=0, or debug tensors, which must hold what the graph says: every Concat copies)
        if debug_names.is_empty() && std::env::var("YVK_FORWARD").map(|v| v != "0").unwrap_or(true) {
            b.fwd = plan_forward(&m, &dry.t, &producer, &fuse);
            if std::env::var("YVK_PLACE").is_ok() {
                let mut v: Vec<_> = b.fwd.dest.iter().collect();
                v.sort_by_key(|(k, _)| (*k).clone());
                for (k, d) in v { eprintln!("forward {k:50} -> {} @{} cs {} act {}", d.root, d.off, d.cs, d.act); }
            }
        }
        // conv results that every user wants in plain layout (YVK_PLAINCONV=0: always blocked + a layout copy)
        if std::env::var("YVK_PLAINCONV").map(|v| v != "0").unwrap_or(true) {
            for (i, n) in m.nodes.iter().enumerate() {
                if n.op_type != "Conv" { continue; }
                let name = match fuse.get(&i) { Some(&(Some((_, mi)), _)) => &m.nodes[mi].output[0], _ => &n.output[0] };
                let mut users = m.nodes.iter().filter(|u| u.input.contains(name)).peekable();
                if users.peek().is_some() && users.all(|u| matches!(u.op_type.as_str(), "Reshape" | "Transpose" | "Slice" | "Softmax" | "MatMul")) { b.want_plain.insert(name.clone()); }
            }
        }
        let input = input_tens(&in_shape, 0, img);
        let ibuf = match input.layout {
            Layout::Img => b.new_buf_bytes(img_bytes(in_shape[2], in_shape[3]), if mappable { wgpu::BufferUsages::MAP_WRITE } else { wgpu::BufferUsages::empty() }),
            Layout::Blk => b.new_buf(blk_elems(in_shape[1], in_shape[2], in_shape[3], half)),
            Layout::Plain => b.new_buf(prod(&in_shape)),
        };
        let input = Tens { buf: ibuf, ..input };
        b.t.insert(in_name, input.clone());
        build_all(&mut b, &m, &fuse)?;

        let out_name = m.outputs.first().context("model has no output")?;
        let out = b.get(out_name)?;
        let out = b.contig(&out, true);
        let (in_mapped, out_mapped) = (mappable && input.layout == Layout::Img, b.mapped_buf == Some(out.buf));
        // A detector output [1, 4 + classes, N]: one more kernel finds every anchor's best class, and a host
        // that only wants that reads 6 values per anchor through a mapping instead of all of them
        // (run_image_top; the read-back and scan of the whole output cost the CPU ~1.4 ms). YVK_TOP=0: off.
        let lw = if half { 8 } else { 4 };
        let top = (mappable && std::env::var("YVK_TOP").map(|v| v != "0").unwrap_or(true) && out.shape.len() == 3 && out.shape[0] == 1
                   && out.shape[1] > 4 && out.shape[1] - 4 <= 65535 && out.shape[2] % lw == 0).then(|| {
            let (nb, nc, n) = (4, out.shape[1] - 4, out.shape[2] / lw);
            let buf = b.new_buf_bytes(((2 + nb) * n * 16) as u64, wgpu::BufferUsages::MAP_READ);
            let pipe = b.kernel("top", shaders::top(half));
            b.info = Some(format!("best class of {} anchors", out.shape[2]));
            b.push_pipe(pipe, &[out.buf, buf], &[n as u32, nc as u32, nb as u32, nb as u32], groups1d(n), "top");
            (buf, out.shape[2], nb)
        });
        let mut debug = vec![];
        for name in debug_names {
            let t = b.get(name).with_context(|| format!("debug tensor {name} not found"))?;
            let t = b.contig(&t, true);
            debug.push((name.clone(), t.buf, t.shape.clone()));
        }
        let readback = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: buf_bytes(prod(&out.shape), half),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        b.finish_ops();
        let (copies_saved, fused, decode) = (b.copies_saved, b.fused, b.decode.take());
        let (pend, srcs, bufs) = (b.pend, b.srcs, b.bufs);

        if let Ok(dir) = std::env::var("YVK_DUMP_WGSL") {
            for (i, (name, src)) in srcs.iter().enumerate() { let _ = std::fs::write(format!("{dir}/{i:03}_{}.wgsl", name.replace(['(', ')', ','], "").replace(' ', "_")), src); }
        }
        let pipes = compile(&dev, &srcs);
        let ops = pend.into_iter().map(|po| {
            let ub = (!po.params.is_empty()).then(|| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&po.params), usage: wgpu::BufferUsages::UNIFORM }));
            let mut entries: Vec<wgpu::BindGroupEntry> = po.bufs.iter().enumerate()
                .map(|(i, &b)| wgpu::BindGroupEntry { binding: i as u32, resource: bufs[b].as_entire_binding() }).collect();
            if let Some(ub) = &ub { entries.push(wgpu::BindGroupEntry { binding: po.bufs.len() as u32, resource: ub.as_entire_binding() }); }
            if let Some((wb, nv)) = po.wviews {
                let step = dev.limits().min_uniform_buffer_offset_alignment as u64;
                for v in 1..=nv as u64 { entries.push(wgpu::BindGroupEntry { binding: po.bufs.len() as u32 + v as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &bufs[wb], offset: v * step, size: None }) }); }
            }
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[po.pipe].get_bind_group_layout(0), entries: &entries });
            Op { pipe: po.pipe, bg, groups: po.groups, kind: po.kind, info: po.info }
        }).collect();
        let dummy = std::env::var("YVK_DUMMY").ok().and_then(|v| v.parse::<usize>().ok()).map(|n| {
            let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> d: array<u32>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x == 99999u) { d[0] = 1u; } }".into()) });
            let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }] });
            (pipe, bg, n)
        });
        Ok(Engine { half, dev, q, pipes, ops, bufs, dummy, input, input_shape: in_shape, out_buf: out.buf, output_shape: out.shape,
                    readback, adapter: format!("{} ({:?})", info.name, info.backend), debug, copies_saved, fused, decode, timing: std::env::var("YVK_TIMING").is_ok(),
                    next: Default::default(), warned: Default::default(), in_mapped, out_mapped, top, padded: Default::default() })
    }

    /// Write the model input (logical NCHW order) to the GPU input buffer in its layout and number format.
    fn upload_input(&self, input: &[f32]) {
        let t = &self.input;
        let buf = &self.bufs[t.buf];
        if t.layout == Layout::Plain { return self.q.write_buffer(buf, 0, &to_bytes(input, self.half)); }
        let (c, h, w) = (t.shape[1], t.shape[2], t.shape[3]);
        let hw = h * w;
        if t.layout == Layout::Img {
            // 8-bit pixels: the values are expected to be n/255 (anything else is rounded to that)
            let row = img_row(w);
            let mut v = vec![0u32; h * row];
            let mut off = 0f32;
            for ch in 0..c { for (out, xs) in v.chunks_exact_mut(row).zip(input[ch * hw..(ch + 1) * hw].chunks_exact(w)) {
                for (o, x) in out.iter_mut().zip(xs) {
                    let b = (x * 255.0).round().clamp(0.0, 255.0);
                    off = off.max((x * 255.0 - b).abs());
                    *o |= (b as u32) << (8 * ch);
                }
            }}
            if off > 0.01 && !self.warned.replace(true) {
                eprintln!("warning: the input is not an 8-bit image scaled to 0..1 (off by up to {:.3}/255): it is rounded to one. YVK_U8IN=0 keeps float inputs exact.", off);
            }
            return self.write_pixels(&v);
        }
        // Blocked: the image rows of every plane, with their (zero) padding blocks, in one write per plane.
        let g = t.geo(self.half);
        let rowe = g.row * g.chunk;
        for q in 0..c.div_ceil(g.chunk) {
            let nch = (c - q * g.chunk).min(g.chunk);
            let at = ((t.blk_base(self.half) + q * g.plane + g.row) * 16) as u64;
            let src = &input[q * g.chunk * hw..(q * g.chunk + nch) * hw];
            let mut v = vec![0f32; h * rowe];
            for ch in 0..nch { for (row, xs) in v.chunks_exact_mut(rowe).zip(src[ch * hw..(ch + 1) * hw].chunks_exact(w)) {
                for (px, x) in row.chunks_exact_mut(g.chunk).zip(xs) { px[ch] = *x; }
            }}
            if self.half { self.q.write_buffer(buf, at, bytemuck::cast_slice(&to_f16(&v))); } else { self.q.write_buffer(buf, at, bytemuck::cast_slice(&v)); }
        }
    }

    /// Write an 8-bit image as the model input, scaled to 0..1 (see `Image`).
    fn upload_image(&self, img: &Image) {
        let t = &self.input;
        let (c, h, w) = (t.shape[1], t.shape[2], t.shape[3]);
        assert!(img.rgb.len() == c * img.w * img.h && img.px + img.w <= w && img.py + img.h <= h, "the image does not fit the model input");
        // one input pixel as the channels' bytes in a u32
        let pack = |px: &[u8]| px.iter().rev().fold(0u32, |a, &b| a << 8 | b as u32);
        let gray = pack(&vec![img.fill; c]);
        let geo = (img.w, img.h, img.px, img.py, img.fill);
        let row = img_row(w);
        let at = ((IMG_BASE + row) * 4) as u64;
        if t.layout == Layout::Img && self.in_mapped && std::env::var("YVK_UPLOAD").map(|v| v != "0").unwrap_or(true) {
            // Packed straight into the mapped input buffer, in one pass over the image (YVK_UPLOAD=0: through
            // a copy). The padding around the image is still there from the last frame if the image sits where
            // that one did. (The GPU is idle between frames, so the mapping is granted at once.)
            let buf = &self.bufs[t.buf];
            let slice = buf.slice(at..at + (h * row * 4) as u64);
            slice.map_async(wgpu::MapMode::Write, |_| {});
            if self.dev.poll(wgpu::PollType::wait_indefinitely()).is_ok() {
                if let Ok(mut m) = slice.get_mapped_range_mut() {
                    let same = self.padded.replace(Some(geo)) == Some(geo);
                    let ptr = m.slice(..).as_raw_element_ptr().as_ptr();
                    if ptr as usize % 4 == 0 && m.len() == h * row * 4 {
                        // (the mapping as pixels; it is write-only memory, and the loop below only stores to it)
                        let px = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u32, h * row) };
                        for (y, dst) in px.chunks_exact_mut(row).enumerate() {
                            let dst = &mut dst[..w];
                            if y < img.py || y >= img.py + img.h { if !same { dst.fill(gray); } continue; }
                            if !same { dst[..img.px].fill(gray); dst[img.px + img.w..].fill(gray); }
                            let src = &img.rgb[(y - img.py) * img.w * c..][..img.w * c];
                            let dst = &mut dst[img.px..img.px + img.w];
                            if c == 3 { for (o, p) in dst.iter_mut().zip(src.chunks_exact(3)) { *o = p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16; } }
                            else { for (o, p) in dst.iter_mut().zip(src.chunks_exact(c)) { *o = pack(p); } }
                        }
                        drop(m);
                        return buf.unmap();
                    }
                }
            }
            buf.unmap();
            self.padded.set(None);
        }
        // the whole input: the image inside its padding
        let mut full = vec![img.fill; c * h * w];
        for (dst, src) in full.chunks_exact_mut(w * c).skip(img.py).zip(img.rgb.chunks_exact(img.w * c)) { dst[img.px * c..(img.px + img.w) * c].copy_from_slice(src); }
        if t.layout != Layout::Img {
            let mut v = vec![0f32; c * h * w];
            for (i, px) in full.chunks_exact(c).enumerate() { for ch in 0..c { v[ch * h * w + i] = px[ch] as f32 / 255.0; } }
            return self.upload_input(&v);
        }
        let mut v = vec![0u32; h * row];
        for (out, xs) in v.chunks_exact_mut(row).zip(full.chunks_exact(w * c)) {
            for (o, px) in out.iter_mut().zip(xs.chunks_exact(c)) { *o = pack(px); }
        }
        self.write_pixels(&v);
    }

    /// Store the image rows of the 8-bit input layout (`h` rows of `img_row(w)` pixels).
    fn write_pixels(&self, v: &[u32]) {
        self.padded.set(None);
        let buf = &self.bufs[self.input.buf];
        let at = ((IMG_BASE + img_row(self.input.shape[3])) * 4) as u64;
        if self.in_mapped {
            // the GPU is idle between frames, so the mapping is granted at once
            let slice = buf.slice(at..at + (v.len() * 4) as u64);
            slice.map_async(wgpu::MapMode::Write, |_| {});
            if self.dev.poll(wgpu::PollType::wait_indefinitely()).is_ok() {
                if let Ok(mut m) = slice.get_mapped_range_mut() {
                    m.copy_from_slice(bytemuck::cast_slice(v));
                    drop(m);
                    return buf.unmap();
                }
            }
            buf.unmap();
        }
        self.q.write_buffer(buf, at, bytemuck::cast_slice(v));
    }

    pub fn num_dispatches(&self) -> usize { self.ops.len() }
    pub fn gpu_memory_mb(&self) -> f64 { self.bufs.iter().map(|b| b.size()).sum::<u64>() as f64 / 1e6 }

    fn encode(&self, e: &mut wgpu::CommandEncoder, ops: &[Op]) {
        let mut p = e.begin_compute_pass(&Default::default());
        for op in ops {
            p.set_pipeline(&self.pipes[op.pipe]);
            p.set_bind_group(0, &op.bg, &[]);
            p.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            if let Some((pipe, bg, n)) = &self.dummy {
                p.set_pipeline(pipe); p.set_bind_group(0, bg, &[]);
                for _ in 0..*n { p.dispatch_workgroups(1, 1, 1); }
            }
        }
    }

    fn read(&self, buf: usize, n: usize) -> Result<Vec<f32>> {
        let size = buf_bytes(n, self.half);
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.bufs[buf], 0, &rb, 0, size);
        self.q.submit([e.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely())?;
        let v = from_bytes(&rb.slice(..).get_mapped_range().unwrap()[..], n, self.half);
        Ok(v)
    }

    /// Run one frame. `input` is the model input in its logical (NCHW) layout.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        self.upload_input(input);
        self.finish(t0)
    }

    /// Run one frame on an 8-bit image; the model sees it scaled to 0..1.
    pub fn run_image(&self, img: &Image) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        self.upload_image(img);
        self.finish(t0)
    }

    /// Does the model have a detector output that `run_image_top` can reduce?
    pub fn has_top(&self) -> bool { self.top.is_some() }

    /// Run one frame like `run_image`, but read back only every anchor's best class, and the boxes of
    /// the anchors whose best score is at least `conf`: those anchors are returned, in order.
    pub fn run_image_top(&self, img: &Image, conf: f32) -> Result<Vec<TopDet>> {
        let t0 = Instant::now();
        self.upload_image(img);
        let t1 = Instant::now();
        let cmds = self.next.borrow_mut().take().unwrap_or_else(|| self.record());
        self.q.submit([cmds]);
        let t2 = Instant::now();
        *self.next.borrow_mut() = Some(self.record()); // for the next frame, while the GPU works on this one
        let t3 = Instant::now();
        let top = self.read_top(conf, Some(t3))?;
        if self.timing {
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
            eprintln!("run: upload input {:.2} ms, submit {:.2} ms, record next {:.2} ms, GPU wait + read best classes {:.2} ms", ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, Instant::now()));
        }
        Ok(top)
    }

    /// The reduced output of the frame that was run last (waits for it to finish): see `run_image_top`.
    pub fn read_top(&self, conf: f32, t: Option<Instant>) -> Result<Vec<TopDet>> {
        let (buf, n, nb) = self.top.context("the model has no detector output to reduce (or YVK_TOP=0)")?;
        let es = if self.half { 2 } else { 4 }; // bytes per value
        let row = n * es;                       // ... and per row of the result (the classes: as many)
        let b = &self.bufs[buf];
        let slice = b.slice(..((2 + nb) * row) as u64);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely())?;
        let tw = Instant::now();
        let m = slice.get_mapped_range().unwrap();
        // The mapping is uncached GPU memory (~0.6 GB/s to read): the scores and classes are copied out
        // in one go, and of the boxes only those of the anchors that are wanted are read at all.
        let head: Vec<u8> = m[..2 * row].to_vec();
        let score = from_bytes(&head[..row], n, self.half);
        let mut dets = vec![];
        for i in (0..n).filter(|&i| score[i] >= conf) {
            let cls = if self.half { u16::from_le_bytes([head[row + 2 * i], head[row + 2 * i + 1]]) as usize }
                      else { u32::from_le_bytes(head[row + 4 * i..row + 4 * i + 4].try_into().unwrap()) as usize };
            let d: [f32; 4] = std::array::from_fn(|k| {
                let at = (2 + k) * row + i * es;
                if self.half { half::f16::from_le_bytes([m[at], m[at + 1]]).to_f32() } else { f32::from_le_bytes(m[at..at + 4].try_into().unwrap()) }
            });
            dets.push(TopDet { anchor: i, score: score[i], cls, bbox: match &self.decode { Some(p) if nb == 4 => p.one(i, d), _ => d } });
        }
        drop(m);
        b.unmap();
        if let (true, Some(t)) = (self.timing, t) { eprintln!("     GPU wait {:.2} ms, read best classes {:.3} ms", (tw - t).as_secs_f64() * 1e3, tw.elapsed().as_secs_f64() * 1e3); }
        Ok(dets)
    }

    /// The commands of one frame: every dispatch, then the copy of the output to the readback buffer.
    fn record(&self) -> wgpu::CommandBuffer {
        let mut e = self.dev.create_command_encoder(&Default::default());
        self.encode(&mut e, &self.ops);
        if !self.out_mapped { e.copy_buffer_to_buffer(&self.bufs[self.out_buf], 0, &self.readback, 0, buf_bytes(prod(&self.output_shape), self.half)); }
        e.finish()
    }

    fn finish(&self, t0: Instant) -> Result<Vec<f32>> {
        let t1 = Instant::now();
        let n = prod(&self.output_shape);
        let cmds = self.next.borrow_mut().take().unwrap_or_else(|| self.record());
        self.q.submit([cmds]);
        let t2 = Instant::now();
        *self.next.borrow_mut() = Some(self.record()); // for the next frame, while the GPU works on this one
        let t3 = Instant::now();
        let rb = if self.out_mapped { &self.bufs[self.out_buf] } else { &self.readback };
        let slice = rb.slice(..buf_bytes(n, self.half));
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely())?;
        let t4 = Instant::now();
        // The mapping is uncached GPU memory: copy it out in one go before touching the values.
        let mut v = from_bytes(&slice.get_mapped_range().unwrap()[..], n, self.half);
        rb.unmap();
        if let Some(p) = &self.decode { p.apply(&mut v); }
        if self.timing {
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
            eprintln!("run: upload input {:.2} ms, submit {:.2} ms, record next {:.2} ms, GPU wait {:.2} ms, unpack output {:.2} ms", ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, Instant::now()));
        }
        Ok(v)
    }

    /// Read back the tensors named at load time (in logical NCHW layout).
    pub fn debug_tensors(&self) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
        self.debug.iter().map(|(name, buf, shape)| Ok((name.clone(), shape.clone(), self.read(*buf, prod(shape))?))).collect()
    }

    /// Time each kind of kernel by submitting every dispatch on its own (slow; for profiling only).
    pub fn profile(&self, img: &Image) -> Result<Vec<(&'static str, usize, f64)>> {
        self.upload_image(img);
        self.q.submit([]); // so the upload is not counted as part of the first dispatch
        self.dev.poll(wgpu::PollType::wait_indefinitely())?;
        let mut agg: Vec<(&'static str, usize, f64)> = vec![];
        let per_op = std::env::var("YVK_PROFILE_OPS").is_ok();
        if std::env::var("YVK_PROFILE_FLOW").is_ok() {
            // Time every prefix of the frame as one submit (best of 5): the differences are what each
            // dispatch costs in the flow of a real frame, caches and scheduling included.
            let mut prev = 0.0;
            for k in 1..=self.ops.len() {
                let mut ms = f64::MAX;
                for _ in 0..5 {
                    let mut e = self.dev.create_command_encoder(&Default::default());
                    self.encode(&mut e, &self.ops[..k]);
                    let t = Instant::now();
                    self.q.submit([e.finish()]);
                    self.dev.poll(wgpu::PollType::wait_indefinitely())?;
                    ms = ms.min(t.elapsed().as_secs_f64() * 1e3);
                }
                let op = &self.ops[k - 1];
                println!("  flow {:7.2} ms  +{:5.2}  {:9} {}", ms, ms - prev, op.kind, op.info);
                prev = ms;
            }
        }
        for op in &self.ops {
            // best of 3: a single submit is noisy
            let mut ms = f64::MAX;
            for _ in 0..3 {
                let mut e = self.dev.create_command_encoder(&Default::default());
                self.encode(&mut e, std::slice::from_ref(op));
                let t = Instant::now();
                self.q.submit([e.finish()]);
                self.dev.poll(wgpu::PollType::wait_indefinitely())?;
                ms = ms.min(t.elapsed().as_secs_f64() * 1e3);
            }
            if per_op {
                match op.info.strip_suffix(" MFLOP").and_then(|i| i.split_whitespace().last()).and_then(|v| v.parse::<f64>().ok()) {
                    Some(mf) => println!("  {:9} {:50} {ms:6.2} ms {:5.1} GFLOP/s", op.kind, op.info, mf / ms),
                    None => println!("  {:9} {:50} {ms:6.2} ms", op.kind, op.info),
                }
            }
            match agg.iter_mut().find(|a| a.0 == op.kind) { Some(a) => { a.1 += 1; a.2 += ms; } None => agg.push((op.kind, 1, ms)) }
        }
        agg.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        Ok(agg)
    }
}
