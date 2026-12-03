//! Kernel micro-benchmark for the V3D: run one WGSL compute shader with the conv binding layout
//! (0: x, 1: w, 2: b read-only storage; 3: y read_write storage; 4: uniform of 16 u32) and time it.
//!
//!   kbench <shader.wgsl> <gx> <gy> <p0> ... <p15>
//! Env: KB_F16=1 (buffers hold f16; the shader gets `enable f16` + f32->f16 substitution unless it already
//! handles f16 itself, i.e. contains `enable f16;` or works on packed words with un/pack2x16float, in which
//! case the bias buffer is f32), KB_XN / KB_WN / KB_YN (buffer sizes in elements), KB_REPS,
//! KB_UNCHECKED=0 (keep naga bounds checks), KB_DISPATCHES=n (n dispatches per submit; KB_INDEP=1: each
//! writes a buffer of its own, so the jobs are not serialised), KB_MFLOP (for GFLOP/s).
//! Prints ms per submit and a checksum of y. Use V3D_DEBUG=shaderdb / cs to see what Mesa made of it.
//! The engine's conv kernels can be dumped for this with YVK_DUMP_WGSL=<dir> (e.g. 006_conv_3x3s2_64_64_48x80_p2c8u2.wgsl):
//! their shapes are baked in, the parameters are p0 = first block of x, p1 = first block of y (4 4 will do), and
//! gx = their lane count / 256 rounded up. (Kernels with a residual input have one more binding: not supported here.)
//! Fused kernels (bindings t0.., w, b, uniform: the engine's `fused*` dumps) work too: every tensor gets a
//! buffer of its own and the parameters are the per-stage flags (default all 1; `kbench F 1 1 1 0 0` runs
//! only the first stage). KB_STAGES=n: n dispatches per submit, each with its own uniform block (p3 = index).
//! KB_COMPILE_ONLY=1 just creates the pipeline (for V3D_DEBUG=shaderdb).
//! `w` / `b` may be uniform buffers (the engine's default), and further views of the weights (`var<uniform> wv1`..,
//! bindings after the uniform block: YVK_WVIEWS) are bound KB_VIEW_BYTES (default 32) apart.
//! A shader that uses a subgroup builtin (the engine's output-split kernels) gets the subgroup feature.
use std::time::Instant;
#[path = "../gpu.rs"]
mod gpu;
use wgpu::util::DeviceExt;

fn env(n: &str, d: usize) -> usize { std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut src = std::fs::read_to_string(&a[1]).expect("shader file");
    let (gx, gy): (u32, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let mut p: Vec<u32> = a[4..].iter().map(|v| v.parse().unwrap()).collect();
    p.resize(p.len().max(16).div_ceil(4) * 4, 0);
    let half = env("KB_F16", 1) == 1;
    let packed = src.contains("2x16float"); // f16 data handled as packed u32 words: source is used as is, bias is f32
    if half && !packed && !src.contains("enable f16;") { src = format!("enable f16;\n{}", src.replace("f32", "f16")); }
    let (xn, wn, yn) = (env("KB_XN", 1 << 21), env("KB_WN", 1 << 21), env("KB_YN", 1 << 21));
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let ad = pollster::block_on(inst.request_adapter(&Default::default())).unwrap();
    let mut feats = if half { wgpu::Features::SHADER_F16 } else { wgpu::Features::empty() };
    if src.contains("subgroup") { assert!(ad.features().contains(wgpu::Features::SUBGROUP), "no subgroup support"); feats |= wgpu::Features::SUBGROUP; }
    let (dev, q) = gpu::open_device(&ad, feats).unwrap();
    let data = |n: usize, scale: f32| -> Vec<u8> {
        let mut s = 0x12345u32;
        let v: Vec<f32> = (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 8) as f32 / 16777216.0 - 0.5) * scale }).collect();
        if half { v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect() } else { bytemuck::cast_slice(&v).to_vec() }
    };
    let mk = |bytes: &[u8]| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST });
    let (xb, wb, bb) = (mk(&data(xn, 2.0)), mk(&data(wn, 0.2)), mk(&if packed { bytemuck::cast_slice(&vec![0.1f32; 4096]).to_vec() } else { data(4096, 1.0) }));
    let es = if half { 2 } else { 4 };
    let yb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (yn * es) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    if src.contains(" t0: ") && a.len() <= 4 { p.iter_mut().for_each(|v| *v = 1); }
    // KB_STAGES=n: n dispatches per submit, each with its own uniform block whose p3 is the stage index
    let nst = env("KB_STAGES", 1);
    let ubs: Vec<wgpu::Buffer> = (0..nst).map(|i| { let mut q = p.clone(); if nst > 1 { q[3] = i as u32; }
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&q), usage: wgpu::BufferUsages::UNIFORM }) }).collect();
    let src_has_t0 = src.contains(" t0: ");
    let nviews = src.lines().filter(|l| l.contains("var<uniform> wv")).count();
    let binds: Vec<String> = src.lines().filter(|l| l.contains("var<storage")).filter_map(|l| l.split("> ").nth(1).map(|r| r.split(':').next().unwrap().to_string())).collect();
    let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) };
    let sm = if env("KB_UNCHECKED", 1) == 1 { unsafe { dev.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) } } else { dev.create_shader_module(desc) };
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    if env("KB_COMPILE_ONLY", 0) == 1 { return; } // just to see Mesa's V3D_DEBUG=shaderdb line for any shader
    // A fused kernel (bindings t0.., w, b, uniform): every tensor binding gets a buffer of random data of its own.
    let generic = src_has_t0;
    let tens: Vec<wgpu::Buffer> = if generic { binds.iter().filter(|b| b.starts_with('t')).map(|_| mk(&data(xn, 2.0))).collect() } else { vec![] };
    let bgs: Vec<wgpu::BindGroup> = ubs.iter().map(|ub| {
        let mut bufs: Vec<&wgpu::Buffer> = vec![&xb, &wb, &bb, &yb, ub];
        if generic { bufs = tens.iter().collect(); bufs.extend([&wb, &bb, ub]); }
        let first_view = bufs.len();
        bufs.extend((0..nviews).map(|_| &wb)); // views of the weights (bindings after the uniform block): KB_VIEW_BYTES apart
        let vb = env("KB_VIEW_BYTES", 32) as u64;
        let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32,
            resource: if i >= first_view { wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: (i - first_view + 1) as u64 * vb, size: None }) } else { b.as_entire_binding() } }).collect();
        dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries }) }).collect();
    let ndisp = env("KB_DISPATCHES", 1); // dispatches per submit, to measure the fixed cost of one
    // KB_INDEP=1: every dispatch of a submit writes a y buffer of its own, so that no dispatch depends on the one
    // before it (wgpu then records no barrier between them and Mesa does not serialise the jobs)
    let indep: Vec<(wgpu::Buffer, wgpu::BindGroup)> = if env("KB_INDEP", 0) == 1 && !generic { (0..ndisp).map(|_| {
        let y = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (yn * es) as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let bufs = [&xb, &wb, &bb, &y, &ubs[0]];
        let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        (y, bg) }).collect() } else { vec![] };
    let run = || {
        let mut e = dev.create_command_encoder(&Default::default());
        { let mut cp = e.begin_compute_pass(&Default::default()); cp.set_pipeline(&pipe); for d in 0..ndisp { for bg in &bgs { cp.set_bind_group(0, indep.get(d).map(|x| &x.1).unwrap_or(bg), &[]); cp.dispatch_workgroups(gx, gy, 1); } } }
        q.submit([e.finish()]);
        dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    run();
    let reps = env("KB_REPS", 5);
    let mut ts: Vec<f64> = (0..reps).map(|_| { let t = Instant::now(); run(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ms = ts[0]; // best of reps (KB_MEDIAN=1: median)
    let ms = if env("KB_MEDIAN", 0) == 1 { ts[reps / 2] } else { ms };
    // checksum
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (yn * es) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = dev.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(if generic { tens.last().unwrap() } else { &yb }, 0, &rb, 0, (yn.min(xn) * es) as u64);
    q.submit([e.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let m = rb.slice(..).get_mapped_range().unwrap();
    let vals: Vec<f64> = if half { m.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f64()).collect() }
                         else { m.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect() };
    let sum: f64 = vals.iter().filter(|v| v.is_finite()).sum();
    let abs: f64 = vals.iter().filter(|v| v.is_finite()).map(|v| v.abs()).sum();
    let nz = vals.iter().filter(|v| **v != 0.0).count();
    let mflop: f64 = std::env::var("KB_MFLOP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    println!("{:8.2} ms  {:6.2} GFLOP/s   sum {sum:.3} abs {abs:.3} nonzero {nz}", ms, mflop / ms);
}
