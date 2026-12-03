//! Make a reference for `yolo_vk --selftest`: letterbox an image into the model input,
//! save it as input.bin (raw f32 NCHW), run ONNX Runtime and save its output as ref.bin.
//! Optional extra args: intermediate tensor names to also dump (as <name>.ref.bin) for debugging.
//!
//! ort_ref <model.onnx> <image> <outdir> [tensor names...]
use anyhow::{Context, Result, bail};
use image::{Rgb, RgbImage};
use ort::session::Session;
use ort::value::TensorElementType;
use ort::value::{DynValue, Tensor, ValueType};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        bail!("usage: {} <model.onnx> <image> <outdir> [tensor names...]", args[0]);
    }
    let (model, image, outdir, extra) = (&args[1], &args[2], Path::new(&args[3]), &args[4..]);
    let mut bytes = std::fs::read(model).with_context(|| format!("reading {model}"))?;
    if !extra.is_empty() {
        bytes = onnx_wire::add_float_outputs(&bytes, extra)?;
    }
    let env = ort::init().build()?;
    let mut sess = Session::builder(&env)?.commit_from_memory(&bytes)?;

    let inp = &sess.inputs()[0];
    let in_name = inp.name().to_string();
    let ValueType::Tensor { shape, .. } = inp.dtype() else { bail!("input {in_name} is not a tensor") };
    let dims: Vec<i64> = shape.iter().copied().collect();
    if dims.len() != 4 || dims[2] <= 0 || dims[3] <= 0 {
        bail!("expected an NCHW input with a fixed size, got {dims:?}");
    }
    let (h, w) = (dims[2] as u32, dims[3] as u32);
    let x = letterbox(&image::open(image).with_context(|| format!("reading {image}"))?.to_rgb8(), w, h);
    let names: Vec<String> = sess.outputs().iter().map(|o| o.name().to_string()).collect();

    let input = Tensor::from_array(([1usize, 3, h as usize, w as usize], x.clone()))?;
    let outs = sess.run(ort::inputs![in_name.as_str() => input])?;
    write_f32(&outdir.join("input.bin"), &x)?;
    let (shape0, out0) = to_f32(&outs[names[0].as_str()])?;
    write_f32(&outdir.join("ref.bin"), &out0)?;
    println!("input {} output {}", py_shape(&[1, 3, h as i64, w as i64]), py_shape(&shape0));
    for name in &names[1..] {
        let (s, v) = to_f32(&outs[name.as_str()])?;
        write_f32(&outdir.join(format!("{}.ref.bin", name.replace('/', "_"))), &v)?;
        println!("dumped {name} {}", py_shape(&s));
    }
    Ok(())
}

/// Letterbox like the original script (PIL): scale to fit, bilinear, centred on gray 114; f32 in [0, 1], NCHW.
fn letterbox(img: &RgbImage, w: u32, h: u32) -> Vec<f32> {
    let r = (w as f64 / img.width() as f64).min(h as f64 / img.height() as f64);
    // Python's round(): halves to even.
    let nw = (img.width() as f64 * r).round_ties_even() as u32;
    let nh = (img.height() as f64 * r).round_ties_even() as u32;
    let mut canvas = RgbImage::from_pixel(w, h, Rgb([114, 114, 114]));
    let scaled = pil_bilinear::resize(img, nw, nh);
    image::imageops::replace(&mut canvas, &scaled, ((w - nw) / 2) as i64, ((h - nh) / 2) as i64);
    let plane = (w * h) as usize;
    let mut x = vec![0f32; 3 * plane];
    for (i, p) in canvas.pixels().enumerate() {
        for c in 0..3 {
            x[c * plane + i] = p[c] as f32 / 255.0;
        }
    }
    x
}

/// Pillow's `Image.resize(size, Image.BILINEAR)` (libImaging/Resample.c), so that input.bin is byte for
/// byte what the original Python script wrote: a horizontal then a vertical pass, each with a triangle
/// filter widened by the scale when shrinking, and weights in 22-bit fixed point.
mod pil_bilinear {
    use image::RgbImage;

    const PRECISION_BITS: u32 = 32 - 8 - 2;

    /// For every output pixel: the first source pixel, how many are used, and their fixed-point weights.
    #[allow(clippy::needless_range_loop)] // kept close to Pillow's C
    fn coeffs(in_size: u32, out_size: u32) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = filterscale; // bilinear support 1.0
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size as usize);
        let mut kk = vec![0i32; out_size as usize * ksize];
        let mut w = vec![0f64; ksize];
        for xx in 0..out_size as usize {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
            let mut ww = 0.0;
            for x in 0..xmax {
                let d = ((x + xmin) as f64 - center + 0.5) / filterscale;
                w[x] = (1.0 - d.abs()).max(0.0);
                ww += w[x];
            }
            for x in 0..xmax {
                let k = if ww != 0.0 { w[x] / ww } else { w[x] };
                let f = k * (1u32 << PRECISION_BITS) as f64;
                kk[xx * ksize + x] = if k < 0.0 { (f - 0.5) as i32 } else { (f + 0.5) as i32 };
            }
            bounds.push((xmin, xmax));
        }
        (ksize, bounds, kk)
    }

    fn clip8(ss: i32) -> u8 {
        (ss >> PRECISION_BITS).clamp(0, 255) as u8
    }

    pub fn resize(img: &RgbImage, nw: u32, nh: u32) -> RgbImage {
        let (w0, h0) = img.dimensions();
        let src = img.as_raw();
        let (kh, bh, kkh) = coeffs(w0, nw);
        let (kv, mut bv, kkv) = coeffs(h0, nh);
        let round = 1i32 << (PRECISION_BITS - 1);
        // Horizontal pass over the rows the vertical pass needs (or a copy if the width stays).
        let first = bv[0].0;
        let last = bv[nh as usize - 1].0 + bv[nh as usize - 1].1;
        let (tw, rows) = if nw != w0 {
            let mut tmp = vec![0u8; nw as usize * 3 * (last - first)];
            for y in 0..last - first {
                let row = &src[(y + first) * w0 as usize * 3..];
                for (xx, &(xmin, xmax)) in bh.iter().enumerate() {
                    let k = &kkh[xx * kh..xx * kh + xmax];
                    for c in 0..3 {
                        let ss = k.iter().enumerate().fold(round, |s, (x, &kx)| s + row[(x + xmin) * 3 + c] as i32 * kx);
                        tmp[(y * nw as usize + xx) * 3 + c] = clip8(ss);
                    }
                }
            }
            bv.iter_mut().for_each(|b| b.0 -= first);
            (nw as usize, tmp)
        } else {
            (w0 as usize, src.to_vec())
        };
        if nh == h0 && first == 0 {
            return RgbImage::from_raw(nw, nh, rows[..tw * 3 * nh as usize].to_vec()).unwrap();
        }
        let mut out = vec![0u8; tw * 3 * nh as usize];
        for (yy, &(ymin, ymax)) in bv.iter().enumerate() {
            let k = &kkv[yy * kv..yy * kv + ymax];
            for i in 0..tw * 3 {
                let ss = k.iter().enumerate().fold(round, |s, (y, &ky)| s + rows[(y + ymin) * tw * 3 + i] as i32 * ky);
                out[yy * tw * 3 + i] = clip8(ss);
            }
        }
        RgbImage::from_raw(nw, nh, out).unwrap()
    }
}

/// A tensor's shape and values as f32 (like numpy's astype(np.float32)).
fn to_f32(v: &DynValue) -> Result<(Vec<i64>, Vec<f32>)> {
    let ValueType::Tensor { ty, .. } = v.dtype() else { bail!("output is not a tensor") };
    macro_rules! conv {
        ($t:ty) => {{
            let (s, d) = v.try_extract_tensor::<$t>()?;
            (s.iter().copied().collect(), d.iter().map(|&e| e as f32).collect())
        }};
    }
    Ok(match ty {
        TensorElementType::Float32 => conv!(f32),
        TensorElementType::Float64 => conv!(f64),
        TensorElementType::Int64 => conv!(i64),
        TensorElementType::Int32 => conv!(i32),
        TensorElementType::Uint8 => conv!(u8),
        TensorElementType::Int8 => conv!(i8),
        TensorElementType::Bool => {
            let (s, d) = v.try_extract_tensor::<bool>()?;
            (s.iter().copied().collect(), d.iter().map(|&e| e as u8 as f32).collect())
        }
        t => bail!("tensors of type {t:?} are not supported"),
    })
}

fn write_f32(path: &Path, v: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// numpy's shape notation: (1, 3, 384, 640)
fn py_shape(s: &[i64]) -> String {
    let parts: Vec<String> = s.iter().map(|d| d.to_string()).collect();
    if parts.len() == 1 { format!("({},)", parts[0]) } else { format!("({})", parts.join(", ")) }
}

/// Adds graph outputs to a serialized ONNX model by editing the protobuf at the wire level, so that
/// every other field (including ones this tool does not know) is kept byte for byte.
mod onnx_wire {
    use anyhow::{Result, bail};

    const MODEL_GRAPH: u64 = 7; // ModelProto.graph
    const GRAPH_OUTPUT: u64 = 12; // GraphProto.output
    const FLOAT: u64 = 1; // TensorProto.DataType.FLOAT

    fn read_varint(b: &[u8], i: &mut usize) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let Some(&byte) = b.get(*i) else { bail!("truncated protobuf") };
            *i += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("bad varint")
    }

    fn put_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn put_bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
        put_varint(out, field << 3 | 2);
        put_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    /// ValueInfoProto { name, type { tensor_type { elem_type: FLOAT } } }, as onnx.helper.make_tensor_value_info(name, FLOAT, None).
    fn value_info(name: &str) -> Vec<u8> {
        let mut tensor = Vec::new();
        put_varint(&mut tensor, 1 << 3); // elem_type, varint
        put_varint(&mut tensor, FLOAT);
        let mut ty = Vec::new();
        put_bytes(&mut ty, 1, &tensor); // TypeProto.tensor_type
        let mut vi = Vec::new();
        put_bytes(&mut vi, 1, name.as_bytes()); // ValueInfoProto.name
        put_bytes(&mut vi, 2, &ty); // ValueInfoProto.type
        vi
    }

    pub fn add_float_outputs(model: &[u8], names: &[String]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(model.len() + 64 * names.len());
        let mut i = 0;
        let mut found = false;
        while i < model.len() {
            let start = i;
            let key = read_varint(model, &mut i)?;
            let (field, wire) = (key >> 3, key & 7);
            match wire {
                0 => {
                    read_varint(model, &mut i)?;
                }
                1 => i += 8,
                5 => i += 4,
                2 => {
                    let len = read_varint(model, &mut i)? as usize;
                    if i + len > model.len() {
                        bail!("truncated protobuf");
                    }
                    if field == MODEL_GRAPH {
                        let mut graph = model[i..i + len].to_vec();
                        for n in names {
                            put_bytes(&mut graph, GRAPH_OUTPUT, &value_info(n));
                        }
                        put_bytes(&mut out, MODEL_GRAPH, &graph);
                        found = true;
                        i += len;
                        continue;
                    }
                    i += len;
                }
                _ => bail!("unsupported protobuf wire type {wire}"),
            }
            if i > model.len() {
                bail!("truncated protobuf");
            }
            out.extend_from_slice(&model[start..i]);
        }
        if !found {
            bail!("the model has no graph");
        }
        Ok(out)
    }
}
