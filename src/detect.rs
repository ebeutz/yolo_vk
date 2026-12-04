//! The detection pipeline around the engine, for an RGB8 image of any size: letterbox it into the model
//! input (`preprocess`, `frame`), run the engine, decode the boxes back into image pixels and drop
//! overlapping ones per class (`postprocess` / `postprocess_top`, `nms`); `detect` does all of it.
//! Plus the COCO class names and the box / label drawing of the annotated images.
use crate::engine::{self, Engine};
use anyhow::Result;
use image::{imageops::FilterType, Rgb, RgbImage};

/// The 80 COCO class names, indexed by `Det::cls`.
pub const COCO: [&str; 80] = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"];

/// One detection: corners in pixels of the source image, score (0..1) and COCO class index.
#[derive(Clone, Debug)]
pub struct Det { pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32, pub score: f32, pub cls: usize }

fn iou(a: &Det, b: &Det) -> f32 {
    let w = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let h = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = w * h;
    inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-6)
}

/// Letterbox for the model input (like Ultralytics): the image scaled to fit, and where it sits in the
/// input: returns it (or the image itself if it fits as it is), the scale and the padding left / above.
/// The engine fills the rest of the input with gray (`frame`).
pub fn preprocess(img: &RgbImage, iw: u32, ih: u32) -> (std::borrow::Cow<'_, RgbImage>, f32, u32, u32) {
    let (w0, h0) = img.dimensions();
    let r = (iw as f32 / w0 as f32).min(ih as f32 / h0 as f32);
    let (nw, nh) = (((w0 as f32 * r).round() as u32).min(iw), ((h0 as f32 * r).round() as u32).min(ih));
    let src = if (nw, nh) == (w0, h0) { std::borrow::Cow::Borrowed(img) } else { std::borrow::Cow::Owned(image::imageops::resize(img, nw, nh, FilterType::Triangle)) };
    (src, r, (iw - nw) / 2, (ih - nh) / 2)
}

/// A letterboxed image as the engine takes it (gray 114 padding).
pub fn frame(img: &RgbImage, px: u32, py: u32) -> engine::Image<'_> {
    engine::Image { rgb: img.as_raw(), w: img.width() as usize, h: img.height() as usize, px: px as usize, py: py as usize, fill: 114 }
}

/// Decode [1, 84, N] (cx, cy, w, h, 80 sigmoid class scores) + class-wise NMS.
#[allow(clippy::too_many_arguments)]
pub fn postprocess(o: &[f32], n: usize, conf: f32, r: f32, px: u32, py: u32, w0: u32, h0: u32) -> Vec<Det> {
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
#[allow(clippy::too_many_arguments)]
pub fn postprocess_top(top: &[engine::TopDet], conf: f32, r: f32, px: u32, py: u32, w0: u32, h0: u32) -> Vec<Det> {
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

/// Class-wise non-maximum suppression (IoU 0.45), highest score first.
pub fn nms(mut dets: Vec<Det>) -> Vec<Det> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Det> = Vec::new();
    for d in dets { if keep.iter().all(|k| k.cls != d.cls || iou(k, &d) < 0.45) { keep.push(d); } }
    keep
}

/// Letterbox, run, decode: the detections of at least `conf` in `img`, in its pixels.
pub fn detect(eng: &Engine, img: &RgbImage, conf: f32) -> Result<Vec<Det>> {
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

/// The box / label colour of a class.
pub fn color(cls: usize) -> Rgb<u8> { Rgb([((cls * 97) % 255) as u8, ((cls * 53 + 100) % 255) as u8, ((cls * 29 + 200) % 255) as u8]) }

/// Draws the boxes, 3 pixels wide.
pub fn draw(canvas: &mut RgbImage, dets: &[Det]) {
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

/// Writes `s` at (x0, y0) in the 8x8 font scaled by 2.
pub fn text(canvas: &mut RgbImage, x0: u32, y0: u32, s: &str, fg: Rgb<u8>, bg: Rgb<u8>) {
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

/// Writes "class score" above (or inside) every box.
pub fn label(canvas: &mut RgbImage, dets: &[Det]) {
    for d in dets {
        let y = if d.y1 >= 16.0 { d.y1 as u32 - 16 } else { d.y1 as u32 + 3 };
        text(canvas, d.x1 as u32, y, &format!("{} {:.2}", COCO[d.cls], d.score), Rgb([255, 255, 255]), color(d.cls));
    }
}

/// One line for a log: "class score [x1,y1,x2,y2]; ...".
pub fn fmt(dets: &[Det]) -> String {
    dets.iter().map(|d| format!("{} {:.2} [{:.0},{:.0},{:.0},{:.0}]", COCO[d.cls], d.score, d.x1, d.y1, d.x2, d.y2))
        .collect::<Vec<_>>().join("; ")
}
