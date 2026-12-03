//! OAK camera -> raw RGB8 frames on stdout, one after the other with no header, for `yolo_vk --stream WxH`.
//! Uses depthai-core through the `depthai` crate (prebuilt, statically linked): no Python environment.
//!
//! oak_frames [--size WxH] [--fps N] [--device MXID] [--frames N] [--queue N] [--usb2]
//! oak_frames --list
use std::io::{ErrorKind, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "usage: oak_frames [--size WxH] [--fps N] [--device MXID] [--frames N] [--queue N] [--usb2]\n       oak_frames --list";

struct Args {
    cfg: depthai::RgbConfig,
    frames: u64,
    list: bool,
}

fn parse() -> Result<Args, String> {
    let mut a = Args { cfg: depthai::RgbConfig { fps: 25.0, ..Default::default() }, frames: u64::MAX, list: false };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{k} needs a value\n{USAGE}"));
        match k.as_str() {
            "--size" => {
                let v = val()?;
                let (w, h) = v.split_once('x').ok_or_else(|| format!("--size wants WxH, got {v}"))?;
                a.cfg.width = w.parse().map_err(|_| format!("bad width in {v}"))?;
                a.cfg.height = h.parse().map_err(|_| format!("bad height in {v}"))?;
            }
            "--fps" => a.cfg.fps = val()?.parse().map_err(|_| "bad --fps".to_string())?,
            "--device" => a.cfg.device = Some(val()?),
            "--frames" => a.frames = val()?.parse().map_err(|_| "bad --frames".to_string())?,
            "--queue" => a.cfg.queue_size = val()?.parse().map_err(|_| "bad --queue".to_string())?,
            "--usb2" => a.cfg.usb2 = true,
            "--list" => a.list = true,
            "-h" | "--help" => return Err(USAGE.to_string()),
            _ => return Err(format!("unknown argument {k}\n{USAGE}")),
        }
    }
    Ok(a)
}

fn run(a: Args) -> Result<(), String> {
    if a.list {
        let devs = depthai::devices().map_err(|e| e.to_string())?;
        println!("depthai {}: {} device(s)", depthai::version(), devs.len());
        for d in devs {
            println!("{}\t{}\t{}\t{}", d.mxid, d.name, d.state, d.protocol);
        }
        return Ok(());
    }
    let mut cam = depthai::RgbCamera::open(&a.cfg).map_err(|e| e.to_string())?;
    let (mxid, speed) = cam.device().unwrap_or_default();
    eprintln!("oak_frames: depthai {}, device {mxid} (USB {speed}), {}x{} RGB at {} fps", depthai::version(), a.cfg.width, a.cfg.height, a.cfg.fps);
    let mut buf = vec![0u8; cam.frame_len()];
    let mut out = std::io::stdout().lock();
    let t0 = Instant::now();
    let mut n = 0u64;
    while n < a.frames {
        let Some(info) = cam.next_frame(&mut buf, Some(Duration::from_secs(5))).map_err(|e| e.to_string())? else {
            return Err("no frame from the camera for 5 s".into());
        };
        if (info.width, info.height) != (a.cfg.width, a.cfg.height) {
            return Err(format!("got a {}x{} frame, expected {}x{}", info.width, info.height, a.cfg.width, a.cfg.height));
        }
        match out.write_all(&buf).and_then(|_| out.flush()) {
            Ok(()) => {}
            // The reader went away (e.g. the detector stopped): a normal end.
            Err(e) if e.kind() == ErrorKind::BrokenPipe => break,
            Err(e) => return Err(format!("stdout: {e}")),
        }
        n += 1;
    }
    let s = t0.elapsed().as_secs_f64();
    eprintln!("oak_frames: {n} frames in {s:.1} s ({:.1} fps)", n as f64 / s.max(1e-9));
    Ok(())
}

fn main() -> ExitCode {
    match parse().and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("oak_frames: {e}");
            ExitCode::FAILURE
        }
    }
}
