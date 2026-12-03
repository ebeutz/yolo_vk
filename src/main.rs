//! YOLO26n on the Raspberry Pi 5 VideoCore VII GPU with a custom engine:
//! ONNX parsed in Rust, every layer run by hand-written WGSL compute shaders through wgpu/Vulkan.
//!
//! Image:    yolo_vk <model.onnx> <image> [out.jpg] [conf]
//! Stream:   yolo_vk <model.onnx> --stream WxH [out.jpg] [conf] [max_frames] [--show]
//!           (raw RGB8 frames on stdin, e.g. from oak_frames: crates/oak_frames)
//! Selftest: yolo_vk <model.onnx> --selftest <input.bin> <reference.bin>   (raw f32, e.g. from ONNX Runtime)
//! Profile:  yolo_vk <model.onnx> --profile <image>
//! Debug:    YVK_DEBUG=name1,name2 yolo_vk <model.onnx> --selftest ...  dumps those tensors to <name>.bin
//!
//! Environment: YVK_F16=0 (f32 buffers instead of f16), YVK_PROFILE_OPS=1 (--profile lists every dispatch),
//! YVK_TIMING=1 (per-frame upload / submit / GPU / readback times), YVK_DUMP_WGSL=<dir> (write the kernel
//! sources), YVK_PLACE=1 (print the concat placement plans), YVK_CHECKED=1 / YVK_ROBUST=1 (keep naga's index
//! clamps / Vulkan robustBufferAccess: slower, for debugging out-of-bounds accesses),
//! YVK_LATEST=1 (--stream: skip frames that arrived while one was being processed; for a live camera).
//! Switches for single optimisations (all on by default; =0 turns one off, to compare or debug):
//! YVK_U8IN (8-bit image input, converted by the first conv), YVK_PLAINCONV / YVK_FORWARD (convs write
//! plain-layout results themselves / straight into the concat that collects them), YVK_MATMULT (MatMul
//! does a preceding Transpose), YVK_MAP (map the input / output buffers instead of copying).
//! YVK_FUSE (several convs in one kernel; =chain / =point: only that kind), YVK_ATTN (attention blocks in
//! two dedicated kernels), YVK_CPU_DECODE (the box decode at the end of the head runs on the CPU).
//! YVK_PACK (workgroup sizes that make Mesa run two batches per QPU: engine.rs pack_groups; =n forces
//! workgroups of n lanes, =all packs every conv), YVK_SPLIT (output split, f16: the batches of a workgroup
//! share a conv's output passes, so small maps and convs with a big input window get two pixels per lane:
//! shaders::Conv::sp; YVK_SPLITW=<KB> / YVK_SPLITN=<parts>: its window threshold / most parts).
//! YVK_UPCONV (a 1x1 conv on Concat(Resize x2 (a), b) applies a's weights to a itself, a quarter of the
//! pixels, and the conv on b starts from those sums: engine.rs upconv), YVK_POOLS (stride-1 max-pools
//! of a map of one workgroup, each reading the one before, are one kernel that takes the max along the rows,
//! then the columns: shaders::pool_chain), YVK_TOP (images and streams: a last kernel picks every anchor's
//! best class, and only those scores and the boxes above the threshold are read back, not the whole
//! output; --selftest checks it against the full output), YVK_UPLOAD (images and streams: the pixels are
//! packed straight into the mapped input buffer, and the letterbox border is written only when it changes).
//! YVK_UBO (the convs' weights and biases are uniform buffers, not read-only storage buffers: shorter
//! code from Mesa for the same loads, and a fused kernel has all 8 storage bindings for its tensors, not 6),
//! YVK_WVIEWS (f16, two-pixel tiles; needs YVK_UBO: a kernel's weights are bound up to 8 times, 32 bytes
//! apart, and every weight load goes through the view that puts it at offset 0 or 16 of the turn: one
//! address addition per load instead of two; engine.rs view_loads. =1 turns it on for f32 too, where it
//! is much slower), YVK_WFIRST (a turn's first weight load is issued before its loads of x).
//! YVK_TILE=p,u,c forces every conv's tile: pixels per lane, input blocks per turn, outputs per pass.
//! YVK_FUSE_LINES / YVK_FUSE_WINDOW / YVK_FUSE_BINDS: limits for fused kernels (source lines; bytes one
//! workgroup reads; tensor bindings: 8 with YVK_UBO, else 6).
//! Measuring: YVK_FRAMES=n (--selftest: time n frames and print each), YVK_PROFILE_FLOW=1 (--profile: time
//! every prefix of the frame), YVK_DUMMY=n (n empty dispatches after every real one), YVK_COMPILE_THREADS=1
//! (compile the kernels in order, so that Mesa's V3D_DEBUG output can be matched to them).
//! --show: the window is a native Wayland one when WAYLAND_DISPLAY is set (X11 through XWayland costs the
//! GPU ~8 ms per shown frame more); YVK_SHOW_SCALE=1 shows it unscaled instead of twice the frame size.
mod engine;
mod gpu;
mod onnx;
mod shaders;

use anyhow::{Context, Result};
use engine::Engine;
use image::{imageops::FilterType, Rgb, RgbImage};
use std::io::Read;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

const COCO: [&str; 80] = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"];

#[derive(Clone, Debug)]
struct Det { x1: f32, y1: f32, x2: f32, y2: f32, score: f32, cls: usize }

fn iou(a: &Det, b: &Det) -> f32 {
    let w = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let h = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = w * h;
    inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-6)
}

/// Letterbox for the model input (like Ultralytics): the image scaled to fit, and where it sits in the
/// input: returns it (or the image itself if it fits as it is), the scale and the padding left / above.
/// The engine fills the rest of the input with gray (`frame`).
fn preprocess(img: &RgbImage, iw: u32, ih: u32) -> (std::borrow::Cow<'_, RgbImage>, f32, u32, u32) {
    let (w0, h0) = img.dimensions();
    let r = (iw as f32 / w0 as f32).min(ih as f32 / h0 as f32);
    let (nw, nh) = (((w0 as f32 * r).round() as u32).min(iw), ((h0 as f32 * r).round() as u32).min(ih));
    let src = if (nw, nh) == (w0, h0) { std::borrow::Cow::Borrowed(img) } else { std::borrow::Cow::Owned(image::imageops::resize(img, nw, nh, FilterType::Triangle)) };
    (src, r, (iw - nw) / 2, (ih - nh) / 2)
}

/// A letterboxed image as the engine takes it (gray 114 padding).
fn frame(img: &RgbImage, px: u32, py: u32) -> engine::Image<'_> {
    engine::Image { rgb: img.as_raw(), w: img.width() as usize, h: img.height() as usize, px: px as usize, py: py as usize, fill: 114 }
}

/// Decode [1, 84, N] (cx, cy, w, h, 80 sigmoid class scores) + class-wise NMS.
fn postprocess(o: &[f32], n: usize, conf: f32, r: f32, px: u32, py: u32, w0: u32, h0: u32) -> Vec<Det> {
    let mut dets = Vec::new();
    for i in 0..n {
        let (mut best, mut cls) = (0f32, 0usize);
        for c in 0..80 { let s = o[(4 + c) * n + i]; if s > best { best = s; cls = c; } }
        if best < conf { continue; }
        let (cx, cy, bw, bh) = (o[i], o[n + i], o[2 * n + i], o[3 * n + i]);
        let f = |v: f32, p: u32, lim: u32| ((v - p as f32) / r).clamp(0.0, lim as f32);
        dets.push(Det { x1: f(cx - bw / 2., px, w0), y1: f(cy - bh / 2., py, h0),
                        x2: f(cx + bw / 2., px, w0), y2: f(cy + bh / 2., py, h0), score: best, cls });
    }
    nms(dets)
}

/// The same from the output as the GPU reduces it (the anchors whose best class has at least `conf`:
/// `Engine::run_image_top`).
fn postprocess_top(top: &[engine::TopDet], conf: f32, r: f32, px: u32, py: u32, w0: u32, h0: u32) -> Vec<Det> {
    let mut dets = Vec::new();
    for t in top {
        // (as in `postprocess`: no class has a score above 0 -> best 0, class 0)
        let (best, cls) = if t.score > 0.0 { (t.score, t.cls) } else { (0.0, 0) };
        if best < conf { continue; }
        let [cx, cy, bw, bh] = t.bbox;
        let f = |v: f32, p: u32, lim: u32| ((v - p as f32) / r).clamp(0.0, lim as f32);
        dets.push(Det { x1: f(cx - bw / 2., px, w0), y1: f(cy - bh / 2., py, h0),
                        x2: f(cx + bw / 2., px, w0), y2: f(cy + bh / 2., py, h0), score: best, cls });
    }
    nms(dets)
}

fn nms(mut dets: Vec<Det>) -> Vec<Det> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Det> = Vec::new();
    for d in dets { if keep.iter().all(|k| k.cls != d.cls || iou(k, &d) < 0.45) { keep.push(d); } }
    keep
}

fn detect(eng: &Engine, img: &RgbImage, conf: f32) -> Result<Vec<Det>> {
    let (ih, iw) = (eng.input_shape[2] as u32, eng.input_shape[3] as u32);
    let (input, r, px, py) = preprocess(img, iw, ih);
    let input = frame(&input, px, py);
    if eng.has_top() {
        // the GPU has found every anchor's best class: only that and the boxes are read back
        let top = eng.run_image_top(&input, conf)?;
        return Ok(postprocess_top(&top, conf, r, px, py, img.width(), img.height()));
    }
    let out = eng.run_image(&input)?;
    Ok(postprocess(&out, eng.output_shape[2], conf, r, px, py, img.width(), img.height()))
}

fn color(cls: usize) -> Rgb<u8> { Rgb([((cls * 97) % 255) as u8, ((cls * 53 + 100) % 255) as u8, ((cls * 29 + 200) % 255) as u8]) }

fn draw(canvas: &mut RgbImage, dets: &[Det]) {
    let (w0, h0) = canvas.dimensions();
    for d in dets {
        let col = color(d.cls);
        for th in 0..3u32 {
            let (x1, y1) = ((d.x1 as u32 + th).min(w0 - 1), (d.y1 as u32 + th).min(h0 - 1));
            let (x2, y2) = ((d.x2 as u32).saturating_sub(th).min(w0 - 1), (d.y2 as u32).saturating_sub(th).min(h0 - 1));
            for x in x1..=x2.max(x1) { canvas.put_pixel(x, y1, col); canvas.put_pixel(x, y2, col); }
            for y in y1..=y2.max(y1) { canvas.put_pixel(x1, y, col); canvas.put_pixel(x2, y, col); }
        }
    }
}

fn text(canvas: &mut RgbImage, x0: u32, y0: u32, s: &str, fg: Rgb<u8>, bg: Rgb<u8>) {
    use font8x8::UnicodeFonts;
    const K: u32 = 2;
    let (w, h) = canvas.dimensions();
    for (i, ch) in s.chars().enumerate() {
        let g = font8x8::BASIC_FONTS.get(ch).unwrap_or([0; 8]);
        for gy in 0..8u32 { for gx in 0..8u32 {
            let on = g[gy as usize] >> gx & 1 == 1;
            for dy in 0..K { for dx in 0..K {
                let (x, y) = (x0 + (i as u32 * 8 + gx) * K + dx, y0 + gy * K + dy);
                if x < w && y < h { canvas.put_pixel(x, y, if on { fg } else { bg }); }
            }}
        }}
    }
}

fn label(canvas: &mut RgbImage, dets: &[Det]) {
    for d in dets {
        let y = if d.y1 >= 16.0 { d.y1 as u32 - 16 } else { d.y1 as u32 + 3 };
        text(canvas, d.x1 as u32, y, &format!("{} {:.2}", COCO[d.cls], d.score), Rgb([255, 255, 255]), color(d.cls));
    }
}

fn fmt(dets: &[Det]) -> String {
    dets.iter().map(|d| format!("{} {:.2} [{:.0},{:.0},{:.0},{:.0}]", COCO[d.cls], d.score, d.x1, d.y1, d.x2, d.y2))
        .collect::<Vec<_>>().join("; ")
}

fn read_f32(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("read {path}"))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn main() -> Result<()> {
    let mut a: Vec<String> = std::env::args().collect();
    let show = a.iter().any(|s| s == "--show");
    a.retain(|s| s != "--show");
    if a.len() < 3 {
        anyhow::bail!("usage: {0} <model.onnx> <image> [out.jpg] [conf]\n       {0} <model.onnx> --stream WxH [out.jpg] [conf] [max_frames] [--show]\n       {0} <model.onnx> --selftest input.bin ref.bin\n       {0} <model.onnx> --profile <image>", a[0]);
    }
    let debug_names: Vec<String> = std::env::var("YVK_DEBUG").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    let t = Instant::now();
    let half = std::env::var("YVK_F16").map(|v| v != "0").unwrap_or(true); // f16 by default; YVK_F16=0 for f32
    let eng = Engine::load(&a[1], &debug_names, half)?;
    eprintln!("engine: {} {} | {} dispatches ({} copies avoided, {} convs fused), {:.0} MB GPU buffers | input {:?} | load {:.0} ms",
              eng.adapter, if eng.half { "f16" } else { "f32" }, eng.num_dispatches(), eng.copies_saved, eng.fused, eng.gpu_memory_mb(), eng.input_shape, t.elapsed().as_secs_f64() * 1e3);

    match a[2].as_str() {
        "--selftest" => {
            let input = read_f32(a.get(3).context("need input.bin")?)?;
            let refv = read_f32(a.get(4).context("need ref.bin")?)?;
            let out = eng.run(&input)?;
            let n = std::env::var("YVK_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(20usize).max(1);
            let mut times: Vec<f64> = (0..n).map(|_| { let t = Instant::now(); eng.run(&input).map(|_| t.elapsed().as_secs_f64() * 1e3) }).collect::<Result<_>>()?;
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (ms, best) = (times[n / 2], times[0]); // median and best of n
            if std::env::var("YVK_FRAMES").is_ok() { eprintln!("frame times: {}", times.iter().map(|t| format!("{t:.1}")).collect::<Vec<_>>().join(" ")); }
            let (mut maxe, mut maxr) = (0f32, 0f32);
            for (x, y) in out.iter().zip(&refv) { maxe = maxe.max((x - y).abs()); maxr = maxr.max(y.abs()); }
            // boxes are in pixels (large), scores in 0..1: report both parts separately
            let nn = eng.output_shape[2];
            let score_err = out[4 * nn..].iter().zip(&refv[4 * nn..]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            // box error on anchors that matter (reference score > 0.25)
            let (mut box_err, mut nconf) = (0f32, 0);
            for i in 0..nn {
                let best = (0..80).map(|c| refv[(4 + c) * nn + i]).fold(0f32, f32::max);
                if best > 0.25 { nconf += 1; for d in 0..4 { box_err = box_err.max((out[d * nn + i] - refv[d * nn + i]).abs()); } }
            }
            println!("selftest: {} values, max abs err {maxe:.4} (ref max {maxr:.1}), max score err {score_err:.5}, box err on {nconf} confident anchors {box_err:.3} px, {ms:.1} ms/frame (best {best:.1})", out.len());
            if eng.has_top() {
                // the reduced output of the same frame must be what the full output says
                let out = eng.run(&input)?;
                let top = eng.read_top(f32::MIN, None)?;
                let mut bad = top.len().abs_diff(nn);
                for t in &top {
                    let i = t.anchor;
                    let (mut best, mut cls) = (f32::MIN, 0);
                    for c in 0..out.len() / nn - 4 { let s = out[(4 + c) * nn + i]; if s > best { best = s; cls = c; } }
                    if t.score != best || t.cls != cls || (0..4).any(|d| t.bbox[d] != out[d * nn + i]) { bad += 1; }
                }
                println!("best-class reduce on the GPU: {}", if bad == 0 { format!("matches the full output on all {nn} anchors") } else { format!("MISMATCH on {bad} of {nn} anchors") });
            }
            for (name, shape, v) in eng.debug_tensors()? {
                let path = format!("{}.bin", name.replace('/', "_"));
                std::fs::write(&path, bytemuck::cast_slice(&v))?;
                println!("  dumped {name} {shape:?} -> {path}");
            }
        }
        "--profile" => {
            let img = image::open(a.get(3).context("need image")?)?.to_rgb8();
            let (ih, iw) = (eng.input_shape[2] as u32, eng.input_shape[3] as u32);
            let (input, _, px, py) = preprocess(&img, iw, ih);
            let input = frame(&input, px, py);
            eng.run_image(&input)?;
            let t = Instant::now();
            for _ in 0..3 { eng.run_image(&input)?; }
            println!("whole frame (one submit): {:.1} ms", t.elapsed().as_secs_f64() * 1e3 / 3.0);
            let prof = eng.profile(&input)?;
            let total: f64 = prof.iter().map(|p| p.2).sum();
            println!("per-dispatch submits (includes ~submit overhead each), total {total:.1} ms:");
            for (k, c, ms) in prof { println!("  {k:10} {c:4}x  {ms:7.1} ms  {:4.1}%", ms / total * 100.0); }
        }
        "--stream" => {
            let (w, h) = a.get(3).and_then(|s| s.split_once('x')).context("need WxH after --stream")?;
            let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
            let out_path = a.get(4).cloned().unwrap_or("last_vk.jpg".into());
            let conf: f32 = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0.25);
            let max: u64 = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(u64::MAX);
            // Frames are read by a thread of their own, so the next one arrives while the GPU works on this
            // one. Normally every frame is processed; with YVK_LATEST=1 (live camera) frames that arrive
            // while one is being processed replace each other, so the next one processed is the newest.
            let latest = std::env::var("YVK_LATEST").map(|v| v != "0").unwrap_or(false);
            let inbox = Arc::new((Mutex::new((None::<Vec<u8>>, false)), Condvar::new())); // (frame, end of input)
            {
                let (inbox, len) = (inbox.clone(), (w * h * 3) as usize);
                std::thread::spawn(move || {
                    let mut stdin = std::io::stdin().lock();
                    let (m, cv) = &*inbox;
                    loop {
                        if !latest { let mut s = m.lock().unwrap(); while s.0.is_some() { s = cv.wait(s).unwrap(); } }
                        let mut buf = vec![0u8; len];
                        let ok = stdin.read_exact(&mut buf).is_ok();
                        let mut s = m.lock().unwrap();
                        if ok { s.0 = Some(buf); } else { s.1 = true; }
                        cv.notify_all();
                        if !ok { break; }
                    }
                });
            }
            // The annotated frame is shown (--show) or written as a JPEG by another thread, which always
            // gets the newest finished frame: the detector does not wait for it.
            let outbox = Arc::new((Mutex::new((None::<(RgbImage, Vec<Det>, f64)>, false)), Condvar::new())); // (frame, done)
            let sink = {
                let (outbox, out_path) = (outbox.clone(), out_path.clone());
                std::thread::spawn(move || -> Result<()> {
                    let mut win = if show {
                        let mut wnd = minifb::Window::new("YOLO26n - custom GPU engine (V3D) - OAK-D  [Esc to quit]", w as usize, h as usize,
                            minifb::WindowOptions { scale: if std::env::var("YVK_SHOW_SCALE").as_deref() == Ok("1") { minifb::Scale::X1 } else { minifb::Scale::X2 }, ..Default::default() })?;
                        wnd.set_target_fps(0);
                        Some(wnd)
                    } else { None };
                    let mut fb = vec![0u32; (w * h) as usize];
                    let (m, cv) = &*outbox;
                    loop {
                        let job = { let mut s = m.lock().unwrap(); while s.0.is_none() && !s.1 { s = cv.wait(s).unwrap(); } s.0.take() };
                        let Some((mut img, dets, fps)) = job else { return Ok(()) };
                        draw(&mut img, &dets);
                        label(&mut img, &dets);
                        if let Some(wnd) = win.as_mut() {
                            if !wnd.is_open() || wnd.is_key_down(minifb::Key::Escape) { return Ok(()); }
                            text(&mut img, 4, 4, &format!("GPU {fps:.1} fps"), Rgb([255, 255, 0]), Rgb([0, 0, 0]));
                            for (o, p) in fb.iter_mut().zip(img.pixels()) { *o = (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32; }
                            wnd.update_with_buffer(&fb, w as usize, h as usize)?;
                        } else {
                            img.save(&out_path)?;
                        }
                    }
                })
            };
            // (the average rate counts from the end of the first frame: not the camera's start-up, nor the warm-up)
            let (mut n, mut t0) = (0u64, Instant::now());
            while n < max && !sink.is_finished() { // (finished: window closed, or it failed)
                let frame = {
                    let (m, cv) = &*inbox;
                    let mut s = m.lock().unwrap();
                    while s.0.is_none() && !s.1 { s = cv.wait(s).unwrap(); }
                    let f = s.0.take();
                    cv.notify_all();
                    f
                };
                let Some(frame) = frame else { break };
                let img = RgbImage::from_raw(w, h, frame).unwrap();
                let t = Instant::now();
                let dets = detect(&eng, &img, conf)?;
                n += 1;
                if n == 1 { t0 = Instant::now(); }
                let fps = if n > 1 { (n - 1) as f64 / t0.elapsed().as_secs_f64() } else { 1.0 / t.elapsed().as_secs_f64() };
                println!("frame {:4}  {:5.0} ms  avg {:.2} fps  {} det: {}", n, t.elapsed().as_secs_f64() * 1e3, fps, dets.len(), fmt(&dets));
                outbox.0.lock().unwrap().0 = Some((img, dets, fps));
                outbox.1.notify_all();
            }
            outbox.0.lock().unwrap().1 = true;
            outbox.1.notify_all();
            sink.join().map_err(|_| anyhow::anyhow!("the display / image writer thread panicked"))??;
            eprintln!("done: {} frames", n);
        }
        path => {
            let out_path = a.get(3).cloned().unwrap_or("out.jpg".into());
            let conf: f32 = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0.25);
            let mut img = image::open(path).with_context(|| format!("open {path}"))?.to_rgb8();
            detect(&eng, &img, conf)?; // warm-up (first submit compiles nothing, but allocates)
            let n = 5;
            let t = Instant::now();
            let mut dets = Vec::new();
            for _ in 0..n { dets = detect(&eng, &img, conf)?; }
            let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            println!("inference: {:.1} ms/frame ({:.1} fps), image {}x{}, {} detections", ms, 1000.0 / ms, img.width(), img.height(), dets.len());
            for d in &dets { println!("  {:<14} {:.2}  [{:.0}, {:.0}, {:.0}, {:.0}]", COCO[d.cls], d.score, d.x1, d.y1, d.x2, d.y2); }
            draw(&mut img, &dets);
            label(&mut img, &dets);
            img.save(&out_path)?;
            println!("saved {}", out_path);
        }
    }
    Ok(())
}
