//! yolo_ros: the yolo_vk detector as a ROS 2 node, all in Rust. It speaks DDS itself (ros2-client on
//! RustDDS): no ROS installation, colcon, Python or C++ is needed to build or run it, and it talks to
//! ROS 2 Jazzy / Humble nodes on Fast DDS or Cyclone DDS (Humble: build with `--no-default-features
//! --features humble`; the messages are the same, the node-graph ids differ).
//!
//!   yolo_ros [options] [--ros-args -p name:=value -r from:=to ...]     (`yolo_ros --help` lists them)
//!
//! Input, `--source`:
//! - `topic` (default): subscribes to the sensor_msgs/Image `image_topic` (rgb8, bgr8, rgba8, bgra8,
//!   mono8). It always works on the newest image: images that arrive while one is being detected are
//!   dropped (like YVK_LATEST=1 of `yolo_vk --stream`).
//! - `oak`: opens the OAK-D colour camera itself through the `depthai` crate (build feature `oak`,
//!   aarch64 only), as only one program can open the camera; its frames are also published as
//!   sensor_msgs/Image rgb8 on `image_topic` (unless that is ""), at the camera's rate, so other nodes
//!   still get the images. Stamps are the frames' capture times on the system clock.
//!
//! Output: vision_msgs/Detection2DArray on `detections_topic`, one message per processed image, even
//! when it found nothing. header = the image's (stamp, frame_id); per box one Detection2D with the same
//! header, bbox centre and size in pixels of the source image (theta 0), one ObjectHypothesisWithPose:
//! class_id = the COCO name ("person"; `class_id:=index`: "0".."79"), score 0..1, pose unset (identity);
//! Detection2D.id is empty. Optionally (`annotated_topic`) the image with the boxes drawn, rgb8.
//!
//! QoS: images in and out are "sensor data": best effort, volatile, keep last (1 in, 5 out); the
//! subscription matches both best-effort and reliable publishers. Detections are reliable, volatile,
//! keep last 10 (the ROS default); a publish waits at most 20 ms for a slow reader.
//!
//! Topic names are relative to the node namespace unless they start with '/'. All settings are also
//! ROS parameters (`ros2 param list /yolo_vk`); `conf` can be changed while running (`ros2 param set`),
//! the others are read-only. Environment: ROS_DOMAIN_ID (default 0); ROS_LOCALHOST_ONLY=1 or
//! ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST keeps discovery and traffic on this machine; ROS_STATIC_PEERS
//! is not supported. The YVK_* switches of yolo_vk (src/main.rs) apply, e.g. YVK_F16=0.
mod args;
mod msg;

use anyhow::{anyhow, bail, Result};
use args::{Config, Source};
use image::RgbImage;
use msg::{BoundingBox2D, Detection2D, Detection2DArray, Header, Image, ObjectHypothesis, ObjectHypothesisWithPose, Point2D, Pose2D};
use ros2_client::dds::rustdds::DomainParticipantBuilder;
use ros2_client::dds::rustdds::mio1::{Events, Interest, Poll, Token};
use ros2_client::qos::{History, WhenFull};
use ros2_client::{Context, Name, Node, NodeName, NodeOptions, ParameterValue, Publisher, QosProfile};
use std::process::ExitCode;
use std::time::{Duration, Instant};
use yolo_vk::detect::{self, Det, COCO};

/// Images: "sensor data", best effort, keep last `depth`.
fn image_qos(depth: usize) -> QosProfile { QosProfile::subscription_default().reliability_best_effort().history(History::KeepLast { depth }) }

/// Detections: reliable, keep last 10; a publish waits at most 20 ms when the send window is full.
fn detection_qos() -> QosProfile {
    QosProfile::publisher_default().reliability_reliable(WhenFull::Wait(Duration::from_millis(20))).history(History::KeepLast { depth: 10 })
}

/// The DDS participant: domain ROS_DOMAIN_ID, and only the loopback interface with ROS_LOCALHOST_ONLY=1
/// or ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST (RustDDS then also announces itself to the well-known
/// ports on 127.0.0.1, so discovery works without multicast).
fn context() -> Result<Context> {
    let env = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let domain: u16 = match env("ROS_DOMAIN_ID") {
        Some(v) => v.parse().ok().filter(|d| *d <= 232).ok_or_else(|| anyhow!("ROS_DOMAIN_ID={v}: want 0..232"))?,
        None => 0,
    };
    let local = env("ROS_LOCALHOST_ONLY").as_deref() == Some("1") || env("ROS_AUTOMATIC_DISCOVERY_RANGE").as_deref() == Some("LOCALHOST");
    let mut b = DomainParticipantBuilder::new(domain);
    if local { b = b.with_only_networks([std::net::Ipv4Addr::LOCALHOST]); }
    let dp = b.build().map_err(|e| anyhow!("DDS participant (domain {domain}): {e}"))?;
    eprintln!("yolo_ros: ROS 2 domain {domain}{}", if local { ", this machine only" } else { "" });
    Context::from_domain_participant(dp).map_err(|e| anyhow!("ROS context: {e}"))
}

/// A topic name, absolute or relative to the namespace, as a ros2-client `Name`.
fn topic_name(ns: &str, t: &str) -> Result<Name> {
    let full = if t.starts_with('/') { t.to_string() } else if ns == "/" { format!("/{t}") } else { format!("{ns}/{t}") };
    Name::parse(&full).map_err(|e| anyhow!("topic name {full:?}: {e}"))
}

fn create_publisher<M: msg::RosMessage>(node: &mut Node, ns: &str, topic: &str, qos: QosProfile) -> Result<Publisher<M>> {
    let t = node.create_topic(&topic_name(ns, topic)?, msg::type_name::<M>(), &qos).map_err(|e| anyhow!("topic {topic}: {e}"))?;
    node.create_publisher(&t, None).map_err(|e| anyhow!("publisher on {topic}: {e}"))
}

/// The GPU engine, or for `--test-detector` a stand-in that finds the same box in every image.
enum Detector { Gpu(Box<yolo_vk::engine::Engine>), Test }

impl Detector {
    fn load(cfg: &Config) -> Result<Detector> {
        if cfg.test_detector {
            eprintln!("yolo_ros: TEST DETECTOR: no inference, every image gets one made-up detection");
            return Ok(Detector::Test);
        }
        let t = Instant::now();
        let half = std::env::var("YVK_F16").map(|v| v != "0").unwrap_or(true);
        let eng = yolo_vk::engine::Engine::load(&cfg.model, &[], half)?;
        eprintln!("yolo_ros: engine {} {} | {} dispatches | input {:?} | load {:.0} ms", eng.adapter, if eng.half { "f16" } else { "f32" },
                  eng.num_dispatches(), eng.input_shape, t.elapsed().as_secs_f64() * 1e3);
        Ok(Detector::Gpu(Box::new(eng)))
    }

    fn detect(&self, img: &RgbImage, conf: f32) -> Result<Vec<Det>> {
        match self {
            Detector::Gpu(eng) => detect::detect(eng, img, conf),
            Detector::Test => {
                let (w, h) = (img.width() as f32, img.height() as f32);
                Ok(vec![Det { x1: w / 4.0, y1: h / 4.0, x2: w * 0.75, y2: h * 0.75, score: 1.0, cls: 0 }])
            }
        }
    }
}

/// The detections as a vision_msgs/Detection2DArray.
fn detections_msg(dets: &[Det], header: &Header, class_index: bool) -> Detection2DArray {
    let detections = dets.iter().map(|d| Detection2D {
        header: header.clone(),
        results: vec![ObjectHypothesisWithPose {
            hypothesis: ObjectHypothesis { class_id: if class_index { d.cls.to_string() } else { COCO[d.cls].to_string() }, score: d.score as f64 },
            pose: Default::default(),
        }],
        bbox: BoundingBox2D {
            center: Pose2D { position: Point2D { x: (d.x1 as f64 + d.x2 as f64) / 2.0, y: (d.y1 as f64 + d.y2 as f64) / 2.0 }, theta: 0.0 },
            size_x: (d.x2 - d.x1) as f64,
            size_y: (d.y2 - d.y1) as f64,
        },
        id: String::new(),
    }).collect();
    Detection2DArray { header: header.clone(), detections }
}

/// Runs the detector on images and publishes the results.
struct Pipeline {
    cfg: Config,
    det: Detector,
    det_pub: Publisher<Detection2DArray>,
    ann_pub: Option<Publisher<Image>>,
    n: u64,
    skipped: u64,
    t0: Instant,
    last_log: Instant,
    warned: std::collections::HashSet<String>,
}

impl Pipeline {
    fn warn_once(&mut self, what: String) { if self.warned.insert(what.clone()) { eprintln!("yolo_ros: {what}"); } }

    fn done(&self) -> bool { self.cfg.max_frames > 0 && self.n >= self.cfg.max_frames }

    /// Detects on one image and publishes; `conf` is the current threshold.
    fn process(&mut self, mut img: RgbImage, header: Header, conf: f32) -> Result<()> {
        let t = Instant::now();
        let dets = self.det.detect(&img, conf)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if let Err(e) = self.det_pub.publish(detections_msg(&dets, &header, self.cfg.class_index)) { self.warn_once(format!("detections not published: {e}")); }
        if let Some(p) = &self.ann_pub {
            detect::draw(&mut img, &dets);
            detect::label(&mut img, &dets);
            let (w, h) = img.dimensions();
            if let Err(e) = p.publish(Image::rgb8(header, w, h, img.into_raw())) { self.warn_once(format!("annotated image not published: {e}")); }
        }
        self.n += 1;
        if self.n == 1 { self.t0 = Instant::now(); }
        // (the average counts from the end of the first frame, as in yolo_vk --stream)
        let fps = if self.n > 1 { (self.n - 1) as f64 / self.t0.elapsed().as_secs_f64() } else { 1000.0 / ms.max(1.0) };
        if self.cfg.verbose || self.n == 1 || self.last_log.elapsed() >= Duration::from_secs(5) || self.done() {
            self.last_log = Instant::now();
            println!("frame {:4}  {:5.0} ms  avg {:.2} fps  {} skipped  {} det: {}", self.n, ms, fps, self.skipped, dets.len(), detect::fmt(&dets));
        }
        Ok(())
    }
}

/// The confidence threshold: the `conf` parameter, which `ros2 param set` may have changed.
fn conf(node: &Node, cfg: &Config) -> f32 {
    match node.get_parameter("conf") { Some(ParameterValue::Double(c)) => c as f32, _ => cfg.conf as f32 }
}

/// `--source topic`: the newest image of the subscription, whenever the detector is free.
fn run_topic(node: &mut Node, p: &mut Pipeline) -> Result<()> {
    let name = topic_name(&p.cfg.namespace, &p.cfg.image_topic)?;
    let topic = node.create_topic(&name, msg::type_name::<Image>(), &image_qos(1)).map_err(|e| anyhow!("topic {name}: {e}"))?;
    let mut sub = node.create_subscription::<Image>(&topic, None).map_err(|e| anyhow!("subscription to {name}: {e}"))?;
    let mut poll = Poll::new()?;
    poll.registry().register(&mut sub, Token(0), Interest::READABLE)?;
    let mut events = Events::with_capacity(4);
    eprintln!("yolo_ros: waiting for images on {name}");
    let mut last = None; // (publisher, sequence number) of the last image processed
    while !p.done() {
        // take everything that has arrived; only the newest is processed
        let mut newest = None;
        loop {
            match sub.take() {
                Ok(Some(mi)) => newest = Some(mi),
                Ok(None) => break,
                Err(e) => { p.warn_once(format!("bad image message: {e}")); break; }
            }
        }
        let Some((m, info)) = newest else {
            poll.poll(&mut events, Some(Duration::from_secs(1)))?;
            continue;
        };
        // images of this publisher that were not processed: dropped as stale here or by the reader
        // queue (keep last 1), or lost on the way
        let (gid, seq) = (info.publisher_gid(), info.sequence_number());
        if let Some((g, s)) = last && g == gid && seq > s { p.skipped += (seq - s - 1) as u64; }
        last = Some((gid, seq));
        let header = m.header.clone();
        let (enc, w, h) = (m.encoding.clone(), m.width, m.height);
        match m.into_rgb() {
            Ok(img) => {
                if p.n == 0 { eprintln!("yolo_ros: first image {w}x{h} {enc}, frame_id {:?}", header.frame_id); }
                p.process(img, header, conf(node, &p.cfg))?
            }
            Err(e) => p.warn_once(format!("image skipped: {e}")),
        }
    }
    Ok(())
}

/// `--source oak`: a thread reads the camera (and publishes every frame); the detector takes the newest.
#[cfg(feature = "oak")]
fn run_oak(node: &mut Node, p: &mut Pipeline) -> Result<()> {
    use std::sync::{Arc, Condvar, Mutex};
    let cfg = p.cfg.clone();
    let dc = depthai::RgbConfig { device: (!cfg.device.is_empty()).then(|| cfg.device.clone()), width: cfg.width, height: cfg.height,
                                  fps: cfg.fps as f32, usb2: cfg.usb2, ..Default::default() };
    let mut cam = depthai::RgbCamera::open(&dc)?;
    let (mxid, speed) = cam.device().unwrap_or_default();
    eprintln!("yolo_ros: depthai {}, device {mxid} (USB {speed}), {}x{} RGB at {} fps", depthai::version(), cfg.width, cfg.height, cfg.fps);
    let raw_pub = if cfg.image_topic.is_empty() { None } else { Some(create_publisher::<Image>(node, &cfg.namespace, &cfg.image_topic, image_qos(5))?) };
    // (newest frame, the camera's error, stop, frames replaced before the detector took them)
    type Slot = (Option<(RgbImage, Header)>, Option<String>, bool, u64);
    let inbox: Arc<(Mutex<Slot>, Condvar)> = Arc::new((Mutex::new((None, None, false, 0)), Condvar::new()));
    let reader = {
        let inbox = inbox.clone();
        std::thread::spawn(move || {
            let (m, cv) = &*inbox;
            let fail = |e: String| { m.lock().unwrap().1 = Some(e); cv.notify_all(); };
            let mut warned = false;
            loop {
                let mut buf = vec![0u8; cam.frame_len()];
                let info = match cam.next_frame(&mut buf, Some(Duration::from_secs(5))) {
                    Ok(Some(info)) => info,
                    Ok(None) => return fail("no frame from the camera for 5 s".into()),
                    Err(e) => return fail(e.to_string()),
                };
                let header = Header { stamp: wall_stamp(info.timestamp_us), frame_id: cfg.frame_id.clone() };
                if let Some(rp) = &raw_pub
                    && let Err(e) = rp.publish(Image::rgb8(header.clone(), cfg.width, cfg.height, buf.clone()))
                    && !warned
                {
                    eprintln!("yolo_ros: camera image not published: {e}");
                    warned = true;
                }
                let img = RgbImage::from_raw(cfg.width, cfg.height, buf).expect("frame size");
                let mut s = m.lock().unwrap();
                if s.2 { return; }
                if s.0.replace((img, header)).is_some() { s.3 += 1; }
                cv.notify_all();
            }
        })
    };
    let result = loop {
        if p.done() { break Ok(()); }
        let frame = {
            let (m, cv) = &*inbox;
            let mut s = m.lock().unwrap();
            while s.0.is_none() && s.1.is_none() { s = cv.wait(s).unwrap(); }
            if let Some(e) = s.1.take() { break Err(anyhow!("camera: {e}")); }
            p.skipped = s.3;
            s.0.take().unwrap()
        };
        if let Err(e) = p.process(frame.0, frame.1, conf(node, &p.cfg)) { break Err(e); }
    };
    // the reader stops at its next frame (or after the 5 s timeout) and closes the camera
    inbox.0.lock().unwrap().2 = true;
    let _ = reader.join();
    result
}

/// A frame time on the host's monotonic clock (as depthai gives it) on the system clock instead.
#[cfg(feature = "oak")]
#[allow(clippy::unnecessary_cast)] // (time_t is not i64 everywhere)
fn wall_stamp(mono_us: i64) -> msg::Time {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: ts is a valid timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    let mono_now = ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64;
    let wall_now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as i64;
    msg::Time::from_nanos(wall_now - (mono_now - mono_us * 1000))
}

const NO_OAK: &str = "--source oak needs the camera support: build with  cargo build --release -p yolo_ros --features oak  (aarch64)";

#[cfg(not(feature = "oak"))]
fn run_oak(_: &mut Node, _: &mut Pipeline) -> Result<()> { bail!(NO_OAK) }

fn run(cfg: Config) -> Result<()> {
    if cfg.source == Source::Oak && !cfg!(feature = "oak") { bail!(NO_OAK); }
    let ctx = context()?;
    let mut opts = NodeOptions::new().enable_rosout(false);
    let params = cfg.params();
    for (k, v) in &params { opts = opts.declare_parameter(k, v.clone()); }
    // Only `conf` may change while running; the others keep the values they were declared with.
    opts = opts.parameter_validator(Box::new(move |name: &str, v: &ParameterValue| match (name, v) {
        ("conf", ParameterValue::Double(c)) if (0.0..=1.0).contains(c) => Ok(()),
        ("conf", _) => Err("conf is a double in 0..1".to_string()),
        _ if params.iter().any(|(k, v0)| *k == name && v0 == v) => Ok(()),
        _ => Err(format!("{name} is read-only: restart the node with -p {name}:=...")),
    }));
    let node_name = NodeName::new(&cfg.namespace, &cfg.node_name).map_err(|e| anyhow!("node name {}/{}: {e}", cfg.namespace, cfg.node_name))?;
    let mut node = ctx.new_node(node_name, opts).map_err(|e| anyhow!("node: {e:?}"))?;
    // The spinner answers parameter requests and keeps the node graph up to date.
    let spinner = node.spinner().map_err(|e| anyhow!("spinner: {e}"))?;
    std::thread::spawn(move || futures::executor::block_on(spinner.spin()));

    let det = Detector::load(&cfg)?;
    let det_pub = create_publisher::<Detection2DArray>(&mut node, &cfg.namespace, &cfg.detections_topic, detection_qos())?;
    let ann_pub = if cfg.annotated_topic.is_empty() { None } else { Some(create_publisher::<Image>(&mut node, &cfg.namespace, &cfg.annotated_topic, image_qos(5))?) };
    eprintln!("yolo_ros: node {}, detections on {}{}", node.fully_qualified_name(), topic_name(&cfg.namespace, &cfg.detections_topic)?,
              if cfg.annotated_topic.is_empty() { String::new() } else { format!(", annotated images on {}", topic_name(&cfg.namespace, &cfg.annotated_topic).map(|n| n.to_string()).unwrap_or_default()) });
    let mut p = Pipeline { cfg: cfg.clone(), det, det_pub, ann_pub, n: 0, skipped: 0, t0: Instant::now(), last_log: Instant::now(), warned: Default::default() };
    match cfg.source {
        Source::Topic => run_topic(&mut node, &mut p)?,
        Source::Oak => run_oak(&mut node, &mut p)?,
    }
    eprintln!("yolo_ros: done: {} frames", p.n);
    Ok(())
}

fn main() -> ExitCode {
    let r = match args::parse(std::env::args().skip(1)) {
        Ok(None) => { println!("{}", args::USAGE); return ExitCode::SUCCESS; }
        Ok(Some(cfg)) => run(cfg),
        Err(e) => Err(anyhow!("{e}\n\n{}", args::USAGE)),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("yolo_ros: {e:#}"); ExitCode::FAILURE }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detections_in_source_pixels() {
        let h = Header { stamp: msg::Time { sec: 1, nanosec: 2 }, frame_id: "cam".into() };
        let d = [Det { x1: 10.0, y1: 20.0, x2: 110.0, y2: 220.0, score: 0.5, cls: 16 }];
        let m = detections_msg(&d, &h, false);
        assert_eq!(m.header, h);
        let b = &m.detections[0];
        assert_eq!(b.header, h);
        assert_eq!((b.bbox.center.position.x, b.bbox.center.position.y, b.bbox.size_x, b.bbox.size_y), (60.0, 120.0, 100.0, 200.0));
        assert_eq!(b.results[0].hypothesis, ObjectHypothesis { class_id: "dog".into(), score: 0.5 });
        assert_eq!(b.results[0].pose.pose.orientation.w, 1.0);
        assert_eq!(detections_msg(&d, &h, true).detections[0].results[0].hypothesis.class_id, "16");
    }

    #[test]
    fn topic_names() {
        assert_eq!(topic_name("/", "image_raw").unwrap().to_string(), "/image_raw");
        assert_eq!(topic_name("/robot", "cam/image").unwrap().to_string(), "/robot/cam/image");
        assert_eq!(topic_name("/robot", "/abs").unwrap().to_string(), "/abs");
        assert!(topic_name("/", "bad name").is_err());
    }
}
