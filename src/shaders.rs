//! WGSL compute kernels, written for how the V3D 7.1 QPUs and Mesa's v3d compiler actually run them.
//!
//! * The V3D only keeps one workgroup in flight and runs it as batches of 16 invocations
//!   ("lanes"), one batch per QPU; a QPU executes one instruction for its 16 lanes every 4 clock
//!   cycles (~58 G lane-instructions/s over the 16 QPUs). So every kernel uses 256-invocation
//!   workgroups: fewer lanes leave QPUs idle. A 1-D dispatch larger than 65535 groups spills into
//!   y: index = gid.x + gid.y * num_workgroups.x * 256.
//! * Storage-buffer loads normally go through the texture unit (TMU): a round trip the QPU waits
//!   for, and a cost that grows with the number of distinct cache lines the 16 lanes touch. So
//!   lanes are ordered to read neighbouring addresses wherever possible.
//! * A read-only buffer read at an address that is the same for all lanes, in uniform control
//!   flow, is instead streamed through the QPU's uniform FIFO (`ldunifa`). Every such load (at
//!   most 4 words) restarts the stream, which stalls the QPU for ~25 cycles: the conv kernels are
//!   built to get as many multiply-adds as possible out of each restart.
//! * f16 data is bound as `u32` words holding two halves and the arithmetic is done in f32:
//!   `unpack2x16float` folds into the multiply's operand unpack and `pack2x16float` is one
//!   instruction, whereas `f16` vectors cost one TMU lookup per component and wasted ALU lanes.
//! * A shader has 64 registers; kernels that need more spill through the TMU and become several
//!   times slower. Mesa's NIR scheduler deliberately keeps ~48 values live, so the practical
//!   budget of a kernel is about 16 accumulators.
//! * Integer division is ~35 instructions, a dispatch costs ~35 us on its own (the kernel driver
//!   runs a cache-clean job after every compute job), and data that is not in the GPU's cache
//!   arrives at only ~2.4 GB/s.
//! * Kernels with several stages (`fused`): Mesa gives a constant that two stages use one register
//!   for the whole kernel, and the tight conv loops have none to spare (every spill is a TMU
//!   access). So each stage sits in an `if` on a uniform flag of its own that is always 1: then no
//!   stage dominates another and nothing is shared. `workgroupBarrier()` costs nothing measurable.

const COPY: &str = r#"
struct P { n: u32, d1: u32, d2: u32, d3: u32, os: vec4<u32>, is: vec4<u32>, ooff: u32, ioff: u32, op: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = g.x + g.y * nw.x * 256u;
    if (idx >= p.n) { return; }
    INDEX
    let x = src[p.ioff + dot(v, p.is)];
    if (p.op == 1u) { dst[p.ooff + dot(v, p.os)] = 1.0 / (1.0 + exp(-x)); } else { dst[p.ooff + dot(v, p.os)] = x; }
}
"#;

/// The 4-D index `v` of a flat invocation index. Integer division is ~35 instructions on the
/// QPU, so the host merges dimensions that are contiguous in every operand and picks the variant
/// that splits the index into only as many parts as are left: `dims` = 1, 2, 3 or 4.
fn index(src: &str, dims: usize) -> String {
    src.replace("INDEX", match dims {
        1 => "let v = vec4<u32>(0u, 0u, 0u, idx);",
        2 => "let i2 = idx / p.d3; let v = vec4<u32>(0u, 0u, i2, idx - i2 * p.d3);",
        3 => "let t3 = idx / p.d3; let i1 = t3 / p.d2; let v = vec4<u32>(0u, i1, t3 - i1 * p.d2, idx - t3 * p.d3);",
        _ => "let t3 = idx / p.d3; let t2 = t3 / p.d2; let i0 = t2 / p.d1;\n    let v = vec4<u32>(i0, t2 - i0 * p.d1, t3 - t2 * p.d2, idx - t3 * p.d3);",
    })
}

/// COPY, optionally with 4 values per invocation (innermost-contiguous dimension vectorised by the host).
pub fn copy(vec4: bool, dims: usize) -> String {
    let s = index(COPY, dims);
    if vec4 { s.replace("array<f32>", "array<vec4<f32>>") } else { s }
}

/// BINARY, optionally with 4 values per invocation.
pub fn binary(vec4: bool, dims: usize) -> String {
    let s = index(BINARY, dims);
    if vec4 { s.replace("array<f32>", "array<vec4<f32>>").replace("var r: f32;", "var r: vec4<f32>;") } else { s }
}

/// out = a op b over a 4-D index space; every operand has its own strides + offset (0 stride = broadcast), with per-operand strides (0 = broadcast).
const BINARY: &str = r#"
struct P { n: u32, d1: u32, d2: u32, d3: u32, as_: vec4<u32>, bs: vec4<u32>, os: vec4<u32>, op: u32, aoff: u32, boff: u32, ooff: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = g.x + g.y * nw.x * 256u;
    if (idx >= p.n) { return; }
    INDEX
    let x = a[p.aoff + dot(v, p.as_)];
    let z = b[p.boff + dot(v, p.bs)];
    var r: f32;
    switch (p.op) {
        case 0u: { r = x + z; }
        case 1u: { r = x - z; }
        case 2u: { r = x * z; }
        default: { r = x / z; }
    }
    y[p.ooff + dot(v, p.os)] = r;
}
"#;

/// Batched matmul, row-major: A [b][m][k] x B [b][k][n] -> C [b][m][n]; 4 output columns per invocation.
pub const MATMUL: &str = r#"
struct P { b: u32, m: u32, k: u32, n: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bm: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = g.x + g.y * nw.x * 256u;
    let n4 = (p.n + 3u) / 4u;
    if (idx >= p.b * p.m * n4) { return; }
    let col = (idx % n4) * 4u; let t = idx / n4;
    let row = t % p.m; let bi = t / p.m;
    let ab = (bi * p.m + row) * p.k;
    let bb = bi * p.k * p.n;
    var acc = vec4<f32>(0.0);
    let full = col + 3u < p.n;
    for (var kk = 0u; kk < p.k; kk++) {
        let av = a[ab + kk];
        let o = bb + kk * p.n + col;
        if (full) {
            acc = fma(vec4(av), vec4(bm[o], bm[o + 1u], bm[o + 2u], bm[o + 3u]), acc);
        } else {
            for (var j = 0u; j < 4u; j++) { if (col + j < p.n) { acc[j] += av * bm[o + j]; } }
        }
    }
    let co = (bi * p.m + row) * p.n + col;
    for (var j = 0u; j < 4u; j++) { if (col + j < p.n) { c[co + j] = acc[j]; } }
}
"#;

/// Batched matmul for m, n multiples of 4: one invocation = 4 rows x 4 columns (B and C as vec4).
pub const MATMUL4: &str = r#"
struct P { b: u32, m: u32, k: u32, n: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = g.x + g.y * nw.x * 256u;
    let n4 = p.n / 4u; let m4 = p.m / 4u;
    if (idx >= p.b * m4 * n4) { return; }
    let c4 = idx % n4; let t = idx / n4;
    let r0 = (t % m4) * 4u; let bi = t / m4;
    let ab = (bi * p.m + r0) * p.k;
    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0); var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    var bo = bi * p.k * n4 + c4;
    for (var kk = 0u; kk < p.k; kk++) {
        let bv = bm[bo]; bo += n4;
        acc0 = fma(vec4(a[ab + kk]), bv, acc0);
        acc1 = fma(vec4(a[ab + p.k + kk]), bv, acc1);
        acc2 = fma(vec4(a[ab + 2u * p.k + kk]), bv, acc2);
        acc3 = fma(vec4(a[ab + 3u * p.k + kk]), bv, acc3);
    }
    let co = (bi * p.m + r0) * n4 + c4;
    c[co] = acc0; c[co + n4] = acc1; c[co + 2u * n4] = acc2; c[co + 3u * n4] = acc3;
}
"#;

/// Softmax over the last axis; one invocation per row.
pub const SOFTMAX: &str = r#"
struct P { rows: u32, len: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let r = g.x + g.y * nw.x * 256u;
    if (r >= p.rows) { return; }
    let o = r * p.len;
    var m: f32 = -65504.0;
    for (var i = 0u; i < p.len; i++) { m = max(m, x[o + i]); }
    var s: f32 = 0.0;
    for (var i = 0u; i < p.len; i++) { let e = exp(x[o + i] - m); y[o + i] = e; s += e; }
    let inv = 1.0 / s;
    for (var i = 0u; i < p.len; i++) { y[o + i] = y[o + i] * inv; }
}
"#;

/// Batched matmul on f16 data stored as packed words, for K and N multiples of 8: one row of A and
/// 8 columns of the result per lane, 8 values per load, f32 arithmetic.
pub fn matmul8() -> String {
    let comp = ["x", "y", "z", "w"];
    let mut body = String::new();
    for i in 0..4 { body += &format!("        let x{i} = unpack2x16float(av.{});\n", comp[i]); }
    for j in 0..8 {
        body += &format!("        let b{j} = bm[bo + {j}u * n8];\n");
        for k in 0..4 { body += &format!("        a{k} = fma(vec2(x{}.{}), unpack2x16float(b{j}.{}), a{k});\n", j / 2, comp[j % 2], comp[k]); }
    }
    format!("struct P {{ b: u32, m: u32, k: u32, n: u32 }};
@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> bm: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let idx = g.x + g.y * nw.x * 256u;
    let n8 = p.n / 8u; let k8 = p.k / 8u;
    if (idx >= p.b * p.m * n8) {{ return; }}
    let row = idx / n8; let c8 = idx - row * n8;
    let ao = row * k8;
    var bo = (row / p.m) * p.k * n8 + c8;
    var a0 = vec2<f32>(0.0); var a1 = vec2<f32>(0.0); var a2 = vec2<f32>(0.0); var a3 = vec2<f32>(0.0);
    for (var q = 0u; q < k8; q++) {{
        let av = a[ao + q];
{body}        bo += 8u * n8;
    }}
    c[idx] = vec4<u32>(pack2x16float(a0), pack2x16float(a1), pack2x16float(a2), pack2x16float(a3));
}}
")
}

/// Batched A x transpose(B) on packed f16 data, for M and K multiples of 8: c[m][n] = sum_k a[m][k] * b[n][k].
/// One column of the result and 8 of its rows per lane: the 16 lanes of a batch read the same 8 rows
/// of A and 16 neighbouring rows of B.
pub fn matmul8t() -> String {
    let comp = ["x", "y", "z", "w"];
    let (mut vars, mut body, mut store) = (String::new(), String::new(), String::new());
    for i in 0..4 { body += &format!("        let y{i} = unpack2x16float(bv.{});\n", comp[i]); }
    for j in 0..8 {
        vars += &format!("    var s{j} = vec2<f32>(0.0);\n");
        body += &format!("        let a{j} = a[ao + {j}u * k8 + q];\n");
        for i in 0..4 { body += &format!("        s{j} = fma(unpack2x16float(a{j}.{}), y{i}, s{j});\n", comp[i]); }
        store += &format!("    c[co + {j}u * p.n] = f16(s{j}.x + s{j}.y);\n");
    }
    format!("enable f16;
struct P {{ b: u32, m: u32, k: u32, n: u32 }};
@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> bm: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> c: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let idx = g.x + g.y * nw.x * 256u;
    let m8 = p.m / 8u; let k8 = p.k / 8u;
    if (idx >= p.b * m8 * p.n) {{ return; }}
    let t = idx / p.n; let n = idx - t * p.n;
    let bi = t / m8; let r0 = bi * p.m + (t - bi * m8) * 8u;
    let ao = r0 * k8;
    let bo = (bi * p.n + n) * k8;
{vars}    for (var q = 0u; q < k8; q++) {{
        let bv = bm[bo + q];
{body}    }}
    let co = r0 * p.n + n;
{store}}}
")
}

/// Softmax over rows whose length is a multiple of 8 (f16) / 4 (f32): one row per lane, a whole
/// load of values per step, f32 arithmetic. Three passes over the row: max, sum, normalised output.
pub fn softmaxv(half: bool) -> String {
    let (t, parts): (&str, Vec<String>) = if half {
        ("vec4<u32>", ["x", "y", "z", "w"].iter().map(|c| format!("unpack2x16float(v.{c})")).collect())
    } else { ("vec4<f32>", vec!["v".to_string()]) };
    let vt = if half { "vec2<f32>" } else { "vec4<f32>" };
    let fold = |op: &str| parts.iter().skip(1).fold(parts[0].clone(), |a, b| format!("{op}({a}, {b})"));
    let exps: Vec<String> = parts.iter().map(|x| format!("exp({x} - m)")).collect();
    let (hmax, hsum) = if half { ("max(mv.x, mv.y)", "sv.x + sv.y") } else { ("max(max(mv.x, mv.y), max(mv.z, mv.w))", "sv.x + sv.y + sv.z + sv.w") };
    let out = if half { format!("vec4<u32>({})", exps.iter().map(|e| format!("pack2x16float({e} * inv)")).collect::<Vec<_>>().join(", ")) } else { format!("{} * inv", exps[0]) };
    format!("struct P {{ rows: u32, len: u32, _a: u32, _b: u32 }};
@group(0) @binding(0) var<storage, read> x: array<{t}>;
@group(0) @binding(1) var<storage, read_write> y: array<{t}>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let r = g.x + g.y * nw.x * 256u;
    if (r >= p.rows) {{ return; }}
    let o = r * p.len;
    var mv = {vt}(-3.0e38);
    for (var i = 0u; i < p.len; i++) {{ let v = x[o + i]; mv = max(mv, {maxv}); }}
    let m = {hmax};
    var sv = {vt}(0.0);
    for (var i = 0u; i < p.len; i++) {{ let v = x[o + i]; sv += {sumv}; }}
    let inv = 1.0 / ({hsum});
    for (var i = 0u; i < p.len; i++) {{ let v = x[o + i]; y[o + i] = {out}; }}
}}
", maxv = fold("max"), sumv = exps.join(" + "))
}

/// One conv layer (dense or depthwise), fully specialised: every shape, stride and loop count is
/// a literal in the generated source, so nothing but the accumulators and the data in flight
/// occupies registers and the loops have constant trip counts.
///
/// Tensors are in the blocked layout (see engine.rs): [C/blk][H+2][row][blk] with zero borders,
/// one block = 8 f16 channels (a `vec4<u32>` of packed halves) or 4 f32 channels (a `vec4<f32>`).
/// Padding needs no bounds checks (the taps just read the zero border), and the pixels the 16
/// lanes of a batch read for one input block are 16 neighbouring blocks: 4 cache lines.
///
/// * One lane = `p` output pixels (1, or 2 stacked vertically) x all output channels, `c` at a
///   time. Every lane of a batch needs the same weights at the same moment, and all control flow
///   and weight addresses depend only on loop counters, so Mesa streams the weights through the
///   uniform FIFO. Each weight load (8 f16 / 4 f32 weights) restarts that stream and stalls the
///   QPU, so with p = 2 every restart feeds twice the multiply-adds. There is no early return for
///   the same reason: out-of-range lanes redo the last pixel.
/// * `u` input blocks are fetched per loop turn (2 pixels x 2 blocks fill the TMU's 16-word FIFO).
/// * The arithmetic is f32 in both modes (accumulators: 2 registers per `vec2<f32>`).
///
/// Bindings: 0 x, 1 w, 2 b (f32 bias), 3 y, [4 r: residual added after the activation], [t: the sums
/// of the first part (`up`)], then the uniform { xb, yb, rb, tb }: block index of the first plane of x / y / r / t.
/// Weights: dense [cout/c][ky][kx][cin][c]; depthwise [cin/blk][ky][kx][blk]. Bias: [cout] f32, padded to c.
#[derive(Clone, Debug)]
pub struct Conv {
    pub half: bool, pub dw: bool, pub rw: bool, pub res: bool,
    /// activation: 0 none, 1 SiLU, 2 sigmoid
    pub act: u32,
    /// the input is an 8-bit image: one `u32` per pixel holding up to 3 channels as unorm bytes
    /// (same row / border scheme as a blocked plane, `xrow` in pixels)
    pub img: bool,
    pub cin: usize, pub cout: usize, pub k: usize, pub s: usize, pub pad: usize,
    pub oh: usize, pub ow: usize,
    pub xrow: usize, pub xplane: usize, pub yrow: usize, pub yplane: usize,
    /// Some(channel stride): write the output in plain layout, element (ch, oy, ox) at yb + ch * stride + oy * ow + ox
    pub plain: Option<usize>,
    /// pixels per lane, output channels per pass, input blocks per loop turn
    pub p: usize, pub c: usize, pub u: usize,
    /// the pixels of a lane are neighbours in a row (else in a column)
    pub hp: bool,
    /// 2: output split. Every workgroup handles 128 lanes: its first 8 batches compute the first half
    /// of the passes and its last 8 the second half, for the same pixels. With two pixels per lane a
    /// workgroup then covers no more pixels than with one, so a map of one workgroup still keeps all
    /// 16 QPUs busy and the lanes in flight read no bigger an input window, while every weight load
    /// feeds two pixels. Which half a lane has comes from the `subgroup_id` builtin (`sgid`, the
    /// batch index in the workgroup): the one per-batch value that Mesa knows to be the same for all
    /// lanes of a batch, so the weights still stream through the uniform FIFO.
    pub sp: usize,
    /// The two parts of a 1x1 conv on Concat(Resize x2 (a), b), which is conv_a(a), upscaled, + conv_b(b):
    /// the first part runs on a's quarter of the pixels (engine.rs `upconv`).
    /// `raw`: the first part. Its sums (with the bias, not activated) are stored as f32 whatever the
    /// tensors' number format, so that the conv's result is rounded to it once, as ever: in f16 mode a
    /// block of the blocked layout is then two `vec4<u32>` of f32 bits, at twice the block's index.
    pub raw: bool,
    /// `up`: the second part. Its sums start from the bias plus the first part's sums at pixel
    /// (oy / 2, ox / 2): Some(row and plane pitch of that tensor), bound as `t`.
    pub up: Option<(usize, usize)>,
}

impl Conv {
    /// Number of invocations that cover the output.
    pub fn lanes(&self) -> usize { if self.hp { self.oh * self.ow.div_ceil(self.p) } else { self.oh.div_ceil(self.p) * self.ow } }

    /// Number of invocations the kernel is dispatched over (whole workgroups with an output split).
    pub fn slots(&self) -> usize { if self.sp > 1 { self.lanes().div_ceil(256 / self.sp) * 256 } else { self.lanes() } }

    /// The element types of the x and y (and r) bindings.
    pub fn types(&self) -> (&'static str, &'static str) {
        let half = self.half;
        let t = if half { "vec4<u32>" } else { "vec4<f32>" };
        let c4 = half && self.c == 4 && !self.dw;
        // plain output: single values, or with two pixels per lane (neighbours in a row) pairs of them
        let yt = match self.plain { Some(_) => match (half, self.p) { (true, 1) => "f16", (true, _) => "u32", (false, 1) => "f32", (false, _) => "vec2<f32>" }, None => if c4 { "vec2<u32>" } else { t } };
        (if self.img { "u32" } else { t }, yt)
    }
    /// Lanes with the same key work on the same pixels.
    pub fn lane_key(&self) -> (usize, usize, usize, bool, usize) { (self.oh, self.ow, self.p, self.hp, self.sp) }
    /// Can a following stage take its position from this one (`Names::set_pix`)?
    /// Bias vec4s per pass: a fused kernel's bias offset should be a multiple of this.
    pub fn bias_step(&self) -> usize {
        let blk = if self.half { 8 } else { 4 };
        (if self.dw { blk } else { self.c }) / 4
    }
    pub fn passes_pix(&self) -> bool { self.plain.is_none() }

    /// The kernel as a shader of its own.
    pub fn wgsl(&self) -> String {
        let t = if self.half { "vec4<u32>" } else { "vec4<f32>" };
        let acc = if self.rw { "read_write" } else { "read" };
        let (xt, yt) = self.types();
        let mut s = format!("{}struct P {{ xb: u32, yb: u32, rb: u32, tb: u32 }}; // first block of x and y; r's first block minus y's (wrapping); first block of t\n\
@group(0) @binding(0) var<storage, {acc}> x: array<{xt}>;\n\
@group(0) @binding(1) var<storage, read> w: array<{t}>;\n\
@group(0) @binding(2) var<storage, read> b: array<vec4<f32>>;\n\
@group(0) @binding(3) var<storage, read_write> y: array<{yt}>;\n", if yt == "f16" { "enable f16;\n" } else { "" });
        if self.res { s += &format!("@group(0) @binding(4) var<storage, {acc}> r: array<{yt}>;\n"); }
        let nb = 4 + self.res as usize;
        if self.up.is_some() { s += &format!("@group(0) @binding({nb}) var<storage, read> t: array<{t}>;\n"); }
        s += &format!("@group(0) @binding({}) var<uniform> p: P;\n\
@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) g: vec3<u32>{}) {{\n", nb + self.up.is_some() as usize, if self.sp > 1 { SGID } else { "" });
        s += &self.body(&Names { x: "x", y: "y", r: "r", t: "t", xb: "p.xb".into(), yb: "p.yb".into(), rb: "p.rb".into(), tb: "p.tb".into(), wi: 0, bi: 0, pos: Some("g.x".into()), set_pix: false });
        s += "}\n";
        s
    }

    /// The code of the kernel: everything one lane does. As a stage of a fused kernel it sits in a
    /// block of its own, reads its tensors, weights (`w`) and bias (`b`) under the given names /
    /// offsets, and can take its pixel position from (and leave it in) the variable `pix` =
    /// (oy + 1) * row + ox of the lane's first pixel, `row` being the blocked row pitch of the output size.
    pub fn body(&self, nm: &Names) -> String {
        let comp = ["x", "y", "z", "w"];
        let (half, p, c) = (self.half, self.p, self.c);
        let blk = if half { 8 } else { 4 };           // channels per block (= per x load); a weight load holds as many weights
        let img = self.img;
        // f16 with 4 output channels per pass: a weight load holds 2 input channels x 4 outputs, a pass fills half a block
        let c4 = half && c == 4 && !self.dw;
        assert!(self.dw || if half { c == 4 || c % 8 == 0 } else { c % 4 == 0 });
        assert!(!c4 || (!img && self.cin % 8 == 0));
        assert!(self.plain.is_none() || (!self.dw && !self.res && self.cout % c == 0 && (p == 1 || (p == 2 && self.hp && self.ow % 2 == 0))));
        assert!(!self.hp || self.ow >= p);
        assert!(!(self.raw || self.up.is_some()) || (!self.dw && !c4 && !img && !self.res && self.plain.is_none() && !(self.raw && self.up.is_some())));
        assert!(self.up.is_none() || (self.k == 1 && self.s == 1 && self.oh % 2 == 0 && self.ow % 2 == 0 && p <= 2));
        let nacc = if half { c / 2 } else { c / 4 };  // accumulator variables per pixel
        let (xj, yj) = if self.hp { (self.s, 1) } else { (self.s * self.xrow, self.yrow) }; // block distance of the lane's second pixel
        let (x, y, r) = (nm.x, nm.y, nm.r);
        let prow = (self.ow + 1).div_ceil(4) * 4;
        let mut s = String::new();
        // output split: passes of one half, and what the second half's lanes skip in w and y
        let split = self.sp > 1;
        let npass = if self.dw { self.cin.div_ceil(blk) } else { self.cout.div_ceil(c) };
        let hp = npass / self.sp;
        assert!(!split || ([2, 4, 8, 16].contains(&self.sp) && !self.dw && !c4 && !img && self.plain.is_none() && npass % self.sp == 0));
        let (wskip, yskip) = (hp * self.k * self.k * self.cin * c / blk, hp * (c / blk) * self.yplane);
        if split { s += &format!("  let hs = sgid >> {}u;\n", (16 / self.sp).trailing_zeros()); }
        match &nm.pos {
            Some(lane) => {
                if split { s += &format!("  let lane = min(({lane} >> 8u) * {}u + ({lane} & {}u), {}u);\n", 256 / self.sp, 256 / self.sp - 1, self.lanes() - 1); }
                else { s += &format!("  let lane = min({lane}, {}u);\n", self.lanes() - 1); }
                if p == 1 { s += &format!("  let oy = lane / {0}u; let ox = lane - oy * {0}u;\n", self.ow); }
                else if self.hp { s += &format!("  let oy = lane / {0}u; let ox = min((lane - oy * {0}u) * {1}u, {2}u);\n", self.ow.div_ceil(p), p, self.ow - p); }
                else { s += &format!("  let pr = lane / {0}u; let ox = lane - pr * {0}u; let oy = min(pr * {1}u, {2}u);\n", self.ow, p, self.oh - p); }
            }
            None => {}
        }
        // with the position in `pix`, a blocked tensor of the output's size is addressed without any division
        let direct = nm.pos.is_none() && self.s == 1 && !img && self.xrow == prow;
        if nm.pos.is_none() && (!(direct && self.plain.is_none()) || self.up.is_some()) { s += &format!("  let oy1 = pix / {prow}u; let ox = pix - oy1 * {prow}u; let oy = oy1 - 1u;\n"); }
        if direct { s += &format!("  var xb = {} + pix - {}u;\n", nm.xb, self.pad * (self.xrow + 1)); }
        else { s += &format!("  var xb = {} + (oy * {}u + {}u) * {}u + ox * {}u - {}u;\n", nm.xb, self.s, 1 - self.pad, self.xrow, self.s, self.pad); }
        match self.plain {
            Some(_) => s += &format!("  var yi = {} + oy * {}u + ox;\n", nm.yb, self.ow),
            None if nm.pos.is_none() => { assert!(self.yrow == prow); s += &format!("  var yi = {} + pix;\n", nm.yb) }
            None => s += &format!("  var yi = {} + (oy + 1u) * {}u + ox;\n", nm.yb, self.yrow),
        }
        if split { s += &format!("  yi += hs * {yskip}u;\n  var wi = {}u + hs * {wskip}u;\n", nm.wi); }
        else { s += &format!("  var wi = {}u;\n", nm.wi); }
        // the block of the first part's sums that both pixels of the lane start from (a pair is stacked: oy is even)
        if let Some((trow, tplane)) = self.up {
            s += &format!("  var ti = {} + ((oy >> 1u) + 1u) * {trow}u + (ox >> 1u);\n", nm.tb);
            if split { s += &format!("  ti += hs * {}u;\n", hp * (c / blk) * tplane); }
        }
        // multiply-adds of `n` input channels of the loaded block(s) `u` into every accumulator
        let macs = |s: &mut String, u: usize, n: usize, wbase: usize| {
            if half && !img && !c4 { for j in 0..p { for i in 0..n.div_ceil(2) { *s += &format!("          let x{u}_{j}_{i} = unpack2x16float(xv{u}_{j}.{});\n", comp[i]); } } }
            if c4 {
                for cp in 0..n / 2 {
                    // unpack late: few values stay live
                    for j in 0..p { *s += &format!("          let x{u}_{j}_{cp} = unpack2x16float(xv{u}_{j}.{});\n", comp[cp]); }
                    *s += &format!("          let w{u}_{cp} = w[wi + {}u];\n", wbase + cp);
                    for k in 0..4 { for j in 0..p {
                        let ci = 2 * cp + k / 2;
                        *s += &format!("          a{j}_{a} = fma(vec2(x{u}_{j}_{}.{}), unpack2x16float(w{u}_{cp}.{}), a{j}_{a});\n", ci / 2, comp[ci % 2], comp[k], a = k % 2);
                    }}
                }
                return;
            }
            for ci in 0..n { for e in 0..c / blk {
                *s += &format!("          let w{u}_{ci}_{e} = w[wi + {}u];\n", wbase + ci * (c / blk) + e);
                if half {
                    for k in 0..4 { for j in 0..p {
                        let xs = if img { format!("xv{u}_{j}.{}", comp[ci]) } else { format!("x{u}_{j}_{}.{}", ci / 2, comp[ci % 2]) };
                        *s += &format!("          a{j}_{a} = fma(vec2({xs}), unpack2x16float(w{u}_{ci}_{e}.{}), a{j}_{a});\n", comp[k], a = 4 * e + k);
                    }}
                } else {
                    for j in 0..p { *s += &format!("          a{j}_{e} = fma(vec4(xv{u}_{j}.{}), w{u}_{ci}_{e}, a{j}_{e});\n", comp[ci]); }
                }
            }}
        };
        // The pass counter starts at the kernel's first bias pass, so that the bias index needs no offset
        // (an added constant costs a register in the tight kernels: 2-4 spills in a fused 1x1 stage).
        let cb0 = nm.bi / self.bias_step();
        let bi = nm.bi - cb0 * self.bias_step();
        let (t, up) = (nm.t, self.up);
        let bias = |s: &mut String, idx: &str, n: usize| {
            for q in 0..n / 4 {
                *s += &format!("    let b{q} = b[{idx} * {}u + {}u];\n", n / 4, bi + q);
                // (the sums of the first part: f32, 4 per load)
                let tq = match up {
                    Some((_, tplane)) if half => { *s += &format!("    let lo{q} = bitcast<vec4<f32>>({t}[(ti + {}u) * 2u + {}u]);\n", q / 2 * tplane, q % 2); format!(" + lo{q}") }
                    Some((_, tplane)) => { *s += &format!("    let lo{q} = {t}[ti + {}u];\n", q * tplane); format!(" + lo{q}") }
                    None => String::new(),
                };
                let part = |c: &str| if tq.is_empty() { String::new() } else { format!("{tq}{c}") };
                for j in 0..p {
                    if half { *s += &format!("    var a{j}_{} = b{q}.xy{}; var a{j}_{} = b{q}.zw{};\n", 2 * q, part(".xy"), 2 * q + 1, part(".zw")); } else { *s += &format!("    var a{j}_{q} = b{q}{};\n", part("")); }
                }
            }
            if let Some((_, tplane)) = up { *s += &format!("    ti += {}u;\n", n / blk * tplane); }
        };
        let passes;
        if self.dw {
            passes = self.cin.div_ceil(blk);
            s += &format!("  for (var cb = {cb0}u; cb < {}u; cb++) {{\n", cb0 + passes);
            bias(&mut s, "cb", blk);
            s += &format!("    for (var ky = 0u; ky < {0}u; ky++) {{\n      for (var kx = 0u; kx < {0}u; kx++) {{\n        let xi = xb + ky * {1}u + kx;\n", self.k, self.xrow);
            for j in 0..p { s += &format!("          let xv_{j} = {x}[xi + {}u];\n", j * xj); }
            s += "          let wv = w[wi]; wi += 1u;\n";
            for j in 0..p {
                if half { for k in 0..4 { s += &format!("          a{j}_{k} = fma(unpack2x16float(xv_{j}.{c}), unpack2x16float(wv.{c}), a{j}_{k});\n", c = comp[k]); } }
                else { s += &format!("          a{j}_0 = fma(xv_{j}, wv, a{j}_0);\n"); }
            }
            s += &format!("      }}\n    }}\n    xb += {}u;\n", self.xplane);
        } else {
            passes = self.cout.div_ceil(c);
            let (nci, rem) = if img { (0, self.cin) } else { (self.cin / blk / self.u, self.cin % blk) };
            assert!(if img { self.cin <= 3 } else { self.cin / blk % self.u == 0 }, "input blocks must be a multiple of the unroll factor");
            // weight loads per input channel: a load holds `blk` weights
            let wpc = |n: usize| n * c / blk;
            if split { s += &format!("  let cb1 = {}u + hs * {hp}u;\n  for (var cb = cb1 - {hp}u; cb < cb1; cb++) {{\n", cb0 + hp); }
            else { s += &format!("  for (var cb = {cb0}u; cb < {}u; cb++) {{\n", cb0 + passes); }
            bias(&mut s, "cb", c);
            // (The ky / kx loops are kept even for 1x1 kernels. Leaving them out frees two registers, and
            // then the tight two-pixel kernels compile under an earlier one of Mesa's fallback strategies
            // ("disable 4t pressure opts" instead of "disable 2t pressure opts": see V3D_DEBUG=perf),
            // which makes them 10-20% slower.)
            s += &format!("    for (var ky = 0u; ky < {0}u; ky++) {{\n      for (var kx = 0u; kx < {0}u; kx++) {{\n        var xi = xb + ky * {1}u + kx;\n", self.k, self.xrow);
            if nci > 0 {
                s += &format!("        for (var ci = 0u; ci < {nci}u; ci++) {{\n");
                for u in 0..self.u { for j in 0..p { s += &format!("          let xv{u}_{j} = {x}[xi + {}u];\n", u * self.xplane + j * xj); } }
                for u in 0..self.u { macs(&mut s, u, blk, u * wpc(blk)); }
                s += &format!("          wi += {}u; xi += {}u;\n        }}\n", self.u * wpc(blk), self.u * self.xplane);
            }
            if rem > 0 {
                // the last, partly filled input block: only its real channels have weights
                s += "        {\n";
                for j in 0..p {
                    if img { s += &format!("          let xv9_{j} = unpack4x8unorm({x}[xi + {}u]);\n", j * xj); }
                    else { s += &format!("          let xv9_{j} = {x}[xi + {}u];\n", j * xj); }
                }
                macs(&mut s, 9, rem, 0);
                s += &format!("          wi += {}u;\n        }}\n", wpc(rem));
            }
            s += "      }\n    }\n";
        }
        let (nacc, nyb) = if self.dw { (if half { 4 } else { 1 }, 1) } else { (nacc, c / blk) }; // accumulators, y blocks per pass
        for j in 0..p { for a in 0..nacc { match self.act {
            1 => s += &format!("    a{j}_{a} = a{j}_{a} / (1.0 + exp(-a{j}_{a}));\n"),
            2 => s += &format!("    a{j}_{a} = 1.0 / (1.0 + exp(-a{j}_{a}));\n"),
            _ => {}
        }}}
        if let Some(cs) = self.plain {
            // one store per value (or pair of neighbours): channel planes are `cs` elements apart
            let per = if half { 2 } else { 4 };
            if p == 2 { s += "    let yw = yi >> 1u;\n"; }
            for a in 0..nacc { for i in 0..per {
                let (ch, cm) = (a * per + i, comp[i]);
                if p == 2 {
                    let v = format!("vec2(a0_{a}.{cm}, a1_{a}.{cm})");
                    s += &format!("    {y}[yw + {}u] = {};\n", ch * cs / 2, if half { format!("pack2x16float({v})") } else { v });
                } else {
                    s += &format!("    {y}[yi + {}u] = {};\n", ch * cs, if half { format!("f16(a0_{a}.{cm})") } else { format!("a0_{a}.{cm}") });
                }
            }}
            s += &format!("    yi += {}u;\n", c * cs);
        } else if c4 {
            // this pass's 4 channels are one half of a block
            s += &format!("    let sub = (cb + {}u) & 1u;\n", cb0 & 1);
            if self.res { s += &format!("    let ri = yi + {};\n", nm.rb); }
            for j in 0..p {
                let o = j * yj;
                if self.res {
                    s += &format!("    let r{j} = {r}[(ri + {o}u) * 2u + sub];\n");
                    for k in 0..2 { s += &format!("    a{j}_{k} += unpack2x16float(r{j}.{});\n", comp[k]); }
                }
                s += &format!("    {y}[(yi + {o}u) * 2u + sub] = vec2<u32>(pack2x16float(a{j}_0), pack2x16float(a{j}_1));\n");
            }
            s += &format!("    yi += sub * {}u;\n", self.yplane);
        } else {
            if self.res { s += &format!("    let ri = yi + {};\n", nm.rb); }
            for j in 0..p { for e in 0..nyb {
                let o = e * self.yplane + j * yj;
                if self.res {
                    if half {
                        s += &format!("    let r{j}_{e} = {r}[ri + {o}u];\n");
                        for k in 0..4 { s += &format!("    a{j}_{} += unpack2x16float(r{j}_{e}.{});\n", 4 * e + k, comp[k]); }
                    } else { s += &format!("    a{j}_{e} += {r}[ri + {o}u];\n"); }
                }
                if half && self.raw {
                    for h in 0..2 { s += &format!("    {y}[(yi + {o}u) * 2u + {h}u] = bitcast<vec4<u32>>(vec4<f32>(a{j}_{}, a{j}_{}));\n", 4 * e + 2 * h, 4 * e + 2 * h + 1); }
                }
                else if half { s += &format!("    {y}[yi + {o}u] = vec4<u32>(pack2x16float(a{j}_{}), pack2x16float(a{j}_{}), pack2x16float(a{j}_{}), pack2x16float(a{j}_{}));\n", 4 * e, 4 * e + 1, 4 * e + 2, 4 * e + 3); }
                else { s += &format!("    {y}[yi + {o}u] = a{j}_{e};\n"); }
            }}
            s += &format!("    yi += {}u;\n", nyb * self.yplane);
        }
        s += "  }\n";
        if nm.set_pix {
            // total advance of yi over the passes
            let adv = if self.plain.is_some() { unreachable!("a plain-output stage cannot pass its position on") }
                      else if c4 { passes / 2 * self.yplane } else { passes * nyb * self.yplane };
            if split { s += &format!("  pix = yi - {} - {yskip}u - hs * {yskip}u;\n", nm.yb); }
            else { s += &format!("  pix = yi - {} - {adv}u;\n", nm.yb); }
        }
        s
    }
}

/// The entry point parameter of kernels with an output split (`Conv::sp`).
const SGID: &str = ", @builtin(subgroup_id) sgid: u32";

/// How a conv kernel's code refers to its surroundings (see Conv::body).
pub struct Names<'a> {
    pub x: &'a str, pub y: &'a str, pub r: &'a str, pub t: &'a str,
    /// expressions: first block of x, of y, r's first block minus y's (wrapping), and the first block of t
    pub xb: String, pub yb: String, pub rb: String, pub tb: String,
    /// first weight load / first bias vec4 of this layer in `w` / `b`
    pub wi: usize, pub bi: usize,
    /// the lane index (unclamped), or None: the position is in `pix`
    pub pos: Option<String>,
    /// leave the position in `pix` for the next stage
    pub set_pix: bool,
}

/// A kernel made of several conv stages (their `Conv::body`s). `binds`: the tensor bindings t0.. as
/// (element type, writable). With `chain` the kernel is dispatched as a single workgroup whose lane
/// index is `li`, and `barrier[i]` says that stage i needs everything before it finished by all lanes.
/// Without, it is dispatched like a plain conv kernel (lane index g.x) and every stage of a lane
/// only reads what that lane wrote.
///
/// Every stage sits in an `if` on a uniform of its own that is always 1 (a shared one would be loaded
/// once and take a register through all stages). Without it Mesa shares the constants
/// of all stages (CSE): one that an earlier stage defined then occupies a register all through a
/// later stage's loops, and a kernel with two tight stages spills. Values defined inside a branch
/// do not dominate the next stage, so each stage keeps its own.
pub fn fused(half: bool, binds: &[(String, bool)], chain: bool, stages: &[String], barrier: &[bool]) -> String {
    let t = if half { "vec4<u32>" } else { "vec4<f32>" };
    let mut s = String::new();
    if binds.iter().any(|b| b.0 == "f16") { s += "enable f16;\n"; }
    for (i, (ty, rw)) in binds.iter().enumerate() {
        s += &format!("@group(0) @binding({i}) var<storage, {}> t{i}: array<{ty}>;\n", if *rw { "read_write" } else { "read" });
    }
    s += &format!("@group(0) @binding({}) var<storage, read> w: array<{t}>;\n@group(0) @binding({}) var<storage, read> b: array<vec4<f32>>;\n", binds.len(), binds.len() + 1);
    s += &format!("struct P {{ one: array<vec4<u32>, {}> }};\n@group(0) @binding({}) var<uniform> p: P;\n", stages.len().div_ceil(4), binds.len() + 2);
    s += "@compute @workgroup_size(256)\n";
    let sgid = if stages.iter().any(|st| st.contains("sgid")) { SGID } else { "" };
    s += &if chain { format!("fn main(@builtin(local_invocation_index) li: u32{sgid}) {{\n") } else { format!("fn main(@builtin(global_invocation_id) g: vec3<u32>{sgid}) {{\n") };
    s += "  var pix: u32;\n";
    for (i, st) in stages.iter().enumerate() {
        if barrier[i] { s += "  storageBarrier(); workgroupBarrier();\n"; }
        // (the else keeps the incoming `pix` from staying live through the stage)
        s += &format!("  if (p.one[{}].{} == 1u) {{\n{st}  }} else {{ pix = 0u; }}\n", i / 4, ["x", "y", "z", "w"][i % 4]);
    }
    s += "}\n";
    s
}

/// Uniform block shared by the pooling / resize kernels on blocked tensors: both tensors' row and
/// plane strides and the block index of their first plane.
const BLK_P: &str = "struct P { nq: u32, ih: u32, iw: u32, oh: u32, ow: u32, k: u32, s: u32, pad: u32, xrow: u32, xplane: u32, xb: u32, yrow: u32, yplane: u32, yb: u32, sy: u32, sx: u32 };";

/// Nearest-neighbour upscaling of a blocked tensor by integer factors: one input block per lane,
/// stored to all the output pixels it covers.
pub fn resize(half: bool, rw: bool) -> String {
    format!("{BLK_P}
@group(0) @binding(0) var<storage, {acc}> x: array<{t}>;
@group(0) @binding(1) var<storage, read_write> y: array<{t}>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let idx = g.x + g.y * nw.x * 256u;
    let npix = p.ih * p.iw;
    if (idx >= npix * p.nq) {{ return; }}
    let q = idx / npix; let pix = idx - q * npix;
    let iy = pix / p.iw; let ix = pix - iy * p.iw;
    let v = x[p.xb + q * p.xplane + (iy + 1u) * p.xrow + ix];
    let yo = p.yb + q * p.yplane + (iy * p.sy + 1u) * p.yrow + ix * p.sx;
    for (var dy = 0u; dy < p.sy; dy++) {{
        for (var dx = 0u; dx < p.sx; dx++) {{ y[yo + dy * p.yrow + dx] = v; }}
    }}
}}
", acc = if rw { "read_write" } else { "read" }, t = if half { "vec4<u32>" } else { "vec4<f32>" })
}

/// Max pooling of a blocked tensor (padding < kernel size): one block per lane. The border of the
/// layout is zero, not -inf, so it cannot stand in for the padding.
/// Stride-1 max-pools with "same" padding on a map that fits one workgroup, each reading the one before
/// (the SPPF block), as one kernel of one workgroup: a lane has one pixel and every pool is a max along
/// the rows into a scratch tensor, a barrier, then a max along the columns: 2k taps instead of k * k, and one
/// dispatch for all of them. Taps outside the map are clamped onto its edge, as in `maxpool`.
/// Bindings: the `nb` buffers of the tensors, read_write. `stages`: (binding, first block) of every
/// pool's input and output; `tmp`: of the scratch tensor. All tensors are blocked with `nq` blocks.
#[allow(clippy::too_many_arguments)]
pub fn pool_chain(half: bool, k: usize, h: usize, w: usize, nq: usize, row: usize, plane: usize, nb: usize, stages: &[((usize, usize), (usize, usize))], tmp: (usize, usize)) -> String {
    let t = if half { "vec4<u32>" } else { "vec4<f32>" };
    let mut s = String::new();
    for i in 0..nb { s += &format!("@group(0) @binding({i}) var<storage, read_write> t{i}: array<{t}>;\n"); }
    s += &format!("@compute @workgroup_size({})\nfn main(@builtin(local_invocation_index) pix: u32) {{\n  let oy = pix / {w}u; let ox = pix - oy * {w}u;\n  let o = (oy + 1u) * {row}u + ox;\n", h * w);
    let r = (k / 2) as i64;
    // the taps' columns, and their rows as offsets within a plane
    for j in 0..k {
        let d = j as i64 - r;
        if d == 0 { s += &format!("  let c{j} = ox; let r{j} = (oy + 1u) * {row}u;\n"); continue; }
        s += &format!("  let c{j} = u32(clamp(i32(ox) + ({d}), 0, {}));", w - 1);
        s += &format!(" let r{j} = (u32(clamp(i32(oy) + ({d}), 0, {})) + 1u) * {row}u;\n", h - 1);
    }
    let pass = |s: &mut String, (sb, so): (usize, usize), (db, d0): (usize, usize), rows: bool| {
        *s += &format!("  for (var q = 0u; q < {nq}u; q++) {{\n");
        *s += &if rows { format!("    let b = {so}u + q * {plane}u + (oy + 1u) * {row}u;\n") } else { format!("    let b = {so}u + q * {plane}u + ox;\n") };
        for j in 0..k {
            let at = if rows { format!("c{j}") } else { format!("r{j}") };
            *s += &format!("    let v{j} = t{sb}[b + {at}];\n");
            if half {
                for (i, c) in ["x", "y", "z", "w"].iter().enumerate() {
                    *s += &if j == 0 { format!("    var m{i} = unpack2x16float(v{j}.{c});\n") } else { format!("    m{i} = max(m{i}, unpack2x16float(v{j}.{c}));\n") };
                }
            } else {
                *s += &if j == 0 { format!("    var m0 = v{j};\n") } else { format!("    m0 = max(m0, v{j});\n") };
            }
        }
        *s += &format!("    t{db}[{d0}u + q * {plane}u + o] = {};\n  }}\n  storageBarrier(); workgroupBarrier();\n",
                       if half { "vec4<u32>(pack2x16float(m0), pack2x16float(m1), pack2x16float(m2), pack2x16float(m3))" } else { "m0" });
    };
    for &(src, dst) in stages {
        pass(&mut s, src, tmp, true);
        pass(&mut s, tmp, dst, false);
    }
    s + "}\n"
}

pub fn maxpool(half: bool, rw: bool) -> String {
    let comp = ["x", "y", "z", "w"];
    let mut s = format!("{BLK_P}
@group(0) @binding(0) var<storage, {acc}> x: array<{t}>;
@group(0) @binding(1) var<storage, read_write> y: array<{t}>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let idx = g.x + g.y * nw.x * 256u;
    let npix = p.oh * p.ow;
    if (idx >= npix * p.nq) {{ return; }}
    let q = idx / npix; let pix = idx - q * npix;
    let oy = pix / p.ow; let ox = pix - oy * p.ow;
    let xo = p.xb + q * p.xplane + p.xrow;
", acc = if rw { "read_write" } else { "read" }, t = if half { "vec4<u32>" } else { "vec4<f32>" });
    s += if half { "    var m0 = vec2<f32>(-65504.0); var m1 = m0; var m2 = m0; var m3 = m0;\n" } else { "    var m0 = vec4<f32>(-3.0e38);\n" };
    // Taps outside the image are clamped onto its edge: that pixel is in the window anyway, and a
    // kernel without branches runs faster.
    s += "    for (var ky = 0u; ky < p.k; ky++) {
        let iy = u32(clamp(i32(oy * p.s + ky) - i32(p.pad), 0, i32(p.ih) - 1));
        for (var kx = 0u; kx < p.k; kx++) {
            let ix = u32(clamp(i32(ox * p.s + kx) - i32(p.pad), 0, i32(p.iw) - 1));
            let v = x[xo + iy * p.xrow + ix];
";
    if half { for (i, c) in comp.iter().enumerate() { s += &format!("            m{i} = max(m{i}, unpack2x16float(v.{c}));\n"); } }
    else { s += "            m0 = max(m0, v);\n"; }
    s += "        }\n    }\n";
    s += if half { "    y[p.yb + q * p.yplane + (oy + 1u) * p.yrow + ox] = vec4<u32>(pack2x16float(m0), pack2x16float(m1), pack2x16float(m2), pack2x16float(m3));\n}\n" }
         else { "    y[p.yb + q * p.yplane + (oy + 1u) * p.yrow + ox] = m0;\n}\n" };
    s
}

/// The best class of every anchor of a detector output [1, nb + nc, N] (plain rows), so that the host
/// reads 6 values per anchor instead of all of them: per lane one load of every row (8 anchors in f16
/// mode, 4 in f32 mode). Result, rows of N/8 (N/4) `vec4<u32>`: the best scores (number format of the
/// output), their classes (u16 pairs in f16 mode, u32 in f32 mode: the first class wins a tie), then
/// the first `nb` rows of the output as they are.
pub fn top(half: bool) -> String {
    let comp = ["x", "y", "z", "w"];
    let mut s = format!("struct P {{ n: u32, nc: u32, c0: u32, nb: u32 }}; // lanes, classes, their first row, box rows
@group(0) @binding(0) var<storage, read> o: array<{}>;
@group(0) @binding(1) var<storage, read_write> t: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = min(g.x, p.n - 1u); // (no early return: spare lanes redo the last one, and the control flow stays uniform)
  var oi = p.c0 * p.n + i;
", if half { "vec4<u32>" } else { "vec4<f32>" });
    if half {
        s += "  var m0 = vec2<f32>(-3.0e38); var m1 = m0; var m2 = m0; var m3 = m0;\n  var k0 = vec2<u32>(0u); var k1 = k0; var k2 = k0; var k3 = k0;\n";
        s += "  for (var c = 0u; c < p.nc; c++) {\n    let v = o[oi]; oi += p.n;\n";
        for (i, c) in comp.iter().enumerate() { s += &format!("    let s{i} = unpack2x16float(v.{c}); let g{i} = s{i} > m{i}; m{i} = select(m{i}, s{i}, g{i}); k{i} = select(k{i}, vec2(c), g{i});\n"); }
        s += "  }\n  t[i] = vec4<u32>(pack2x16float(m0), pack2x16float(m1), pack2x16float(m2), pack2x16float(m3));\n";
        s += "  t[p.n + i] = vec4<u32>(k0.x | (k0.y << 16u), k1.x | (k1.y << 16u), k2.x | (k2.y << 16u), k3.x | (k3.y << 16u));\n";
        s += "  for (var d = 0u; d < p.nb; d++) { t[(2u + d) * p.n + i] = o[d * p.n + i]; }\n}\n";
    } else {
        s += "  var m = vec4<f32>(-3.0e38); var k = vec4<u32>(0u);\n";
        s += "  for (var c = 0u; c < p.nc; c++) {\n    let v = o[oi]; oi += p.n;\n    let gt = v > m; m = select(m, v, gt); k = select(k, vec4(c), gt);\n  }\n";
        s += "  t[i] = bitcast<vec4<u32>>(m);\n  t[p.n + i] = k;\n";
        s += "  for (var d = 0u; d < p.nb; d++) { t[(2u + d) * p.n + i] = bitcast<vec4<u32>>(o[d * p.n + i]); }\n}\n";
    }
    s
}

/// Turn an f32 kernel into its f16 twin (storage and arithmetic in half precision).
pub fn to_f16(src: &str) -> String {
    format!("enable f16;\n{}", src.replace("f32", "f16"))
}

/// Self-attention over the pixels of a small feature map (f16 only, one workgroup: at most 256 pixels).
/// A lane is a query pixel. Its scores against all keys are a "1x1 conv" of its q vector whose
/// weights are the k tensor (plain rows: 8 keys per load); `av` then is a "1x1 conv" of the lane's
/// attention row whose weights are the v tensor (blocked: 8 channels of a key pixel per load). Both
/// k and v are the same for all lanes, so they arrive through the uniform stream like conv weights.
pub struct Attn {
    pub n: usize, pub oh: usize, pub ow: usize, pub row: usize, pub plane: usize, // pixels; blocked geometry of the map
    pub heads: usize, pub kd: usize, pub vd: usize,
}

impl Attn {
    fn nw(&self) -> usize { self.n / 8 }
    /// Rows after which pixel index and attention word line up again.
    pub fn period(&self) -> usize { let mut g = self.ow; let mut b = 8; while b != 0 { (g, b) = (b, g % b); } 8 / g }
    fn lane(&self) -> String {
        format!("  let lane = min(g.x, {}u);\n  let oy = lane / {ow}u; let ox = lane - oy * {ow}u;\n", self.n - 1, ow = self.ow)
    }
    /// Scores, then exp(score - max) as f16 and 1 / sum: t[eb + (head * n + lane) * n/8 ..], t[zb + head * n + lane].
    /// t[sb + lane * n/4 ..] is scratch (the raw scores of the head being worked on).
    pub fn qk(&self) -> String {
        let (nw, comp, xy) = (self.nw(), ["x", "y", "z", "w"], ["x", "y"]);
        let mut s = String::from("struct P { qb: u32, kb: u32, sb: u32, eb: u32, zb: u32, scale: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> t: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n");
        s += &self.lane();
        s += &format!("  var xi = p.qb + (oy + 1u) * {}u + ox;\n  var ki = p.kb;\n  var ei = p.eb + lane * {nw}u;\n  let s0 = p.sb + lane * {}u;\n  var zi = p.zb + lane;\n", self.row, 2 * nw);
        s += &format!("  for (var h = 0u; h < {}u; h++) {{\n    var m = -3.0e38;\n    var si = s0;\n    for (var cb = 0u; cb < {nw}u; cb++) {{\n", self.heads);
        s += "      var a0 = vec2(0.0); var a1 = vec2(0.0); var a2 = vec2(0.0); var a3 = vec2(0.0);\n      var xj = xi; var wi = ki + cb;\n";
        s += &format!("      for (var ci = 0u; ci < {}u; ci++) {{\n        let xv = q[xj];\n", self.kd / 8);
        for c in 0..4 { s += &format!("        let x{c} = unpack2x16float(xv.{});\n", comp[c]); }
        for e in 0..8 {
            s += &format!("        let w{e} = k[wi + {}u];\n", e * nw);
            for c in 0..4 { s += &format!("        a{c} = fma(vec2(x{}.{}), unpack2x16float(w{e}.{}), a{c});\n", e / 2, xy[e % 2], comp[c]); }
        }
        s += &format!("        wi += {}u; xj += {}u;\n      }}\n", 8 * nw, self.plane);
        s += "      let v0 = vec4(a0, a1) * p.scale; let v1 = vec4(a2, a3) * p.scale;
      let mm = max(v0, v1); m = max(m, max(max(mm.x, mm.y), max(mm.z, mm.w)));
      t[si] = bitcast<vec4<u32>>(v0); t[si + 1u] = bitcast<vec4<u32>>(v1);
      si += 2u;
    }
    var sum = 0.0; si = s0;\n";
        s += &format!("    for (var cb = 0u; cb < {nw}u; cb++) {{
      let e0 = exp(bitcast<vec4<f32>>(t[si]) - m); let e1 = exp(bitcast<vec4<f32>>(t[si + 1u]) - m);
      let ss = e0 + e1; sum += (ss.x + ss.y) + (ss.z + ss.w);
      t[ei] = vec4<u32>(pack2x16float(e0.xy), pack2x16float(e0.zw), pack2x16float(e1.xy), pack2x16float(e1.zw));
      si += 2u; ei += 1u;
    }}
    t[zi] = vec4<u32>(bitcast<u32>(1.0 / sum), 0u, 0u, 0u);
    zi += {}u; xi += {}u; ki += {}u; ei += {}u;\n  }}\n}}\n", self.n, self.kd / 8 * self.plane, self.kd * nw, (self.n - 1) * nw);
        s
    }
    /// y = v . attention row of the lane (normalised) + r, blocked.
    pub fn av(&self) -> String {
        let (nw, comp, xy) = (self.nw(), ["x", "y", "z", "w"], ["x", "y"]);
        let rp = self.period();
        let mut s = String::from("struct P { eb: u32, zb: u32, vb: u32, yb: u32, rb: u32, p0: u32, p1: u32, p2: u32 }; // rb: r's first block minus y's (wrapping)
@group(0) @binding(0) var<storage, read> t: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> r: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n");
        s += &self.lane();
        s += &format!("  var yi = p.yb + (oy + 1u) * {}u + ox;\n  var ei = p.eb + lane * {nw}u;\n  var zi = p.zb + lane;\n  var vb = p.vb + {}u;\n", self.row, self.row);
        s += &format!("  for (var h = 0u; h < {}u; h++) {{\n    let inv = bitcast<f32>(t[zi].x);\n    for (var cb = 0u; cb < {}u; cb++) {{\n", self.heads, self.vd / 8);
        s += "      var a0 = vec2(0.0); var a1 = vec2(0.0); var a2 = vec2(0.0); var a3 = vec2(0.0);\n      var xi = ei; var wi = vb;\n";
        s += &format!("      for (var jp = 0u; jp < {}u; jp++) {{\n", self.oh / rp);
        for word in 0..rp * self.ow / 8 {
            s += &format!("        let xv{word} = t[xi + {word}u];\n");
            for c in 0..4 { s += &format!("        let x{word}_{c} = unpack2x16float(xv{word}.{});\n", comp[c]); }
            for e in 0..8 {
                let j = word * 8 + e;
                s += &format!("        let w{j} = v[wi + {}u];\n", j / self.ow * self.row + j % self.ow);
                for c in 0..4 { s += &format!("        a{c} = fma(vec2(x{word}_{}.{}), unpack2x16float(w{j}.{}), a{c});\n", e / 2, xy[e % 2], comp[c]); }
            }
        }
        s += &format!("        xi += {}u; wi += {}u;\n      }}\n      let rv = r[yi + p.rb];\n", rp * self.ow / 8, rp * self.row);
        for c in 0..4 { s += &format!("      a{c} = a{c} * inv + unpack2x16float(rv.{});\n", comp[c]); }
        s += &format!("      y[yi] = vec4<u32>(pack2x16float(a0), pack2x16float(a1), pack2x16float(a2), pack2x16float(a3));
      yi += {pl}u; vb += {pl}u;\n    }}\n    ei += {}u; zi += {}u;\n  }}\n}}\n", self.n * nw, self.n, pl = self.plane);
        s
    }
}
