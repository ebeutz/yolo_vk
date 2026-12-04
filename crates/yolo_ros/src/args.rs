//! Command line: `--name value` (or `--name=value`) options, and after `--ros-args` the ROS 2 forms
//! `-p name:=value` (parameter, same names with `_` for `-`), `-r from:=to` (remap a topic name, or
//! `__node:=` / `__ns:=`). Later settings override earlier ones.
use ros2_client::ParameterValue;

pub const USAGE: &str = "\
usage: yolo_ros [options] [--ros-args (-p name:=value | -r from:=to)...]

  --model PATH             ONNX model (models/yolo26n_384x640.onnx)
  --source topic|oak       topic: detect on the images of --image-topic (default);
                           oak: open the OAK-D camera itself (needs the `oak` build feature)
  --conf X                 confidence threshold, 0..1 (0.35); `ros2 param set` changes it while running
  --image-topic NAME       source topic: the sensor_msgs/Image input (image_raw);
                           source oak: where the camera images are published (image_raw, \"\": not published)
  --detections-topic NAME  vision_msgs/Detection2DArray output (detections)
  --annotated-topic NAME   sensor_msgs/Image with the boxes drawn, rgb8 (\"\": off, the default)
  --class-id name|index    ObjectHypothesis.class_id: COCO name, e.g. \"person\" (default), or index \"0\"
  --node-name NAME         node name (yolo_vk); also -r __node:=NAME
  --namespace NS           node namespace (/); also -r __ns:=NS
  --max-frames N           stop after N frames (0: never, the default)
  --verbose                one log line per frame, not one every 5 s
 OAK camera (--source oak):
  --size WxH               preview size (640x360)
  --fps X                  camera frame rate (25)
  --device MXID            camera to open (the first one)
  --usb2                   limit the link to USB 2
  --frame-id ID            header.frame_id of its images (oak_rgb_camera_optical_frame)
 Testing:
  --test-detector          no GPU: every frame gets one made-up detection (class 0, score 1, the middle
                           half of the image), to check the ROS side. Never for real use.

Environment: ROS_DOMAIN_ID (0), ROS_LOCALHOST_ONLY=1 or ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
(only this machine), and the YVK_* switches of yolo_vk.";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source { Topic, Oak }

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub model: String,
    pub source: Source,
    pub conf: f64,
    pub image_topic: String,
    pub detections_topic: String,
    pub annotated_topic: String,
    pub class_index: bool,
    pub node_name: String,
    pub namespace: String,
    pub max_frames: u64,
    pub verbose: bool,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub device: String,
    pub usb2: bool,
    pub frame_id: String,
    pub test_detector: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            model: "models/yolo26n_384x640.onnx".into(),
            source: Source::Topic,
            conf: 0.35,
            image_topic: "image_raw".into(),
            detections_topic: "detections".into(),
            annotated_topic: String::new(),
            class_index: false,
            node_name: "yolo_vk".into(),
            namespace: "/".into(),
            max_frames: 0,
            verbose: false,
            width: 640,
            height: 360,
            fps: 25.0,
            device: String::new(),
            usb2: false,
            frame_id: "oak_rgb_camera_optical_frame".into(),
            test_detector: false,
        }
    }
}


fn boolean(v: &str) -> Result<bool, String> {
    match v { "true" | "True" | "1" => Ok(true), "false" | "False" | "0" => Ok(false), _ => Err(format!("not a boolean: {v}")) }
}

fn num<T: std::str::FromStr>(name: &str, v: &str) -> Result<T, String> { v.parse().map_err(|_| format!("bad value for {name}: {v}")) }

/// Parameters that take no value on the command line.
const FLAGS: [&str; 3] = ["usb2", "verbose", "test_detector"];

impl Config {
    /// Sets one parameter (ROS name, with `_`).
    pub fn set(&mut self, name: &str, v: &str) -> Result<(), String> {
        match name {
            "model" => self.model = v.into(),
            "source" => self.source = match v { "topic" => Source::Topic, "oak" => Source::Oak, _ => return Err(format!("source is topic or oak, not {v}")) },
            "conf" => { self.conf = num(name, v)?; if !(0.0..=1.0).contains(&self.conf) { return Err(format!("conf must be in 0..1, not {v}")); } }
            "image_topic" => self.image_topic = v.into(),
            "detections_topic" => self.detections_topic = v.into(),
            "annotated_topic" => self.annotated_topic = v.into(),
            "class_id" => self.class_index = match v { "name" => false, "index" => true, _ => return Err(format!("class_id is name or index, not {v}")) },
            "node_name" => self.node_name = v.into(),
            "namespace" => self.namespace = v.into(),
            "max_frames" => self.max_frames = num(name, v)?,
            "verbose" => self.verbose = boolean(v)?,
            "size" => {
                let (w, h) = v.split_once('x').ok_or_else(|| format!("size wants WxH, not {v}"))?;
                (self.width, self.height) = (num(name, w)?, num(name, h)?);
                if self.width == 0 || self.height == 0 { return Err(format!("bad size {v}")); }
            }
            "fps" => self.fps = num(name, v)?,
            "device" => self.device = v.into(),
            "usb2" => self.usb2 = boolean(v)?,
            "frame_id" => self.frame_id = v.into(),
            "test_detector" => self.test_detector = boolean(v)?,
            _ => return Err(format!("unknown parameter {name}")),
        }
        Ok(())
    }

    /// The parameters as `ros2 param` shows them.
    pub fn params(&self) -> Vec<(&'static str, ParameterValue)> {
        use ParameterValue::{Boolean, Double, Integer};
        let s = |v: &str| ParameterValue::String(v.to_string());
        vec![
            ("model", s(&self.model)),
            ("source", s(if self.source == Source::Oak { "oak" } else { "topic" })),
            ("conf", Double(self.conf)),
            ("image_topic", s(&self.image_topic)),
            ("detections_topic", s(&self.detections_topic)),
            ("annotated_topic", s(&self.annotated_topic)),
            ("class_id", s(if self.class_index { "index" } else { "name" })),
            ("max_frames", Integer(self.max_frames.min(i64::MAX as u64) as i64)),
            ("verbose", Boolean(self.verbose)),
            ("size", s(&format!("{}x{}", self.width, self.height))),
            ("fps", Double(self.fps)),
            ("device", s(&self.device)),
            ("usb2", Boolean(self.usb2)),
            ("frame_id", s(&self.frame_id)),
            ("test_detector", Boolean(self.test_detector)),
        ]
    }
}

/// Parses the arguments (without the program name); `None`: --help.
pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Option<Config>, String> {
    let mut c = Config::default();
    let mut remaps: Vec<(String, String)> = Vec::new();
    let mut it = args.into_iter().peekable();
    let mut ros = false; // inside --ros-args
    let assign = |s: &str, what: &str| -> Result<(String, String), String> {
        s.split_once(":=").map(|(a, b)| (a.to_string(), b.to_string())).ok_or_else(|| format!("{what} wants name:=value, not {s}"))
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--ros-args" => ros = true,
            "--" if ros => ros = false,
            "-h" | "--help" => return Ok(None),
            "-p" | "--param" if ros => {
                let (k, v) = assign(&it.next().ok_or("-p needs name:=value")?, "-p")?;
                c.set(&k, &v)?;
            }
            "-r" | "--remap" if ros => remaps.push(assign(&it.next().ok_or("-r needs from:=to")?, "-r")?),
            s if ros && s.contains(":=") => remaps.push(assign(s, "remap")?), // (a bare remap rule)
            s if ros => return Err(format!("unsupported ROS argument {s} (supported: -p name:=value, -r from:=to)")),
            s if s.starts_with("--") => {
                let (k, inline) = match s[2..].split_once('=') { Some((k, v)) => (k, Some(v.to_string())), None => (&s[2..], None) };
                let name = k.replace('-', "_");
                let v = match inline {
                    Some(v) => v,
                    None if FLAGS.contains(&name.as_str()) => "true".into(),
                    None => it.next().ok_or_else(|| format!("{s} needs a value"))?,
                };
                c.set(&name, &v).map_err(|e| if e.starts_with("unknown") { format!("unknown option {s}") } else { e })?;
            }
            s => return Err(format!("unexpected argument {s}")),
        }
    }
    for (from, to) in &remaps {
        match from.as_str() {
            "__node" | "__name" => c.node_name = to.clone(),
            "__ns" => c.namespace = to.clone(),
            _ => {
                let mut hit = false;
                for t in [&mut c.image_topic, &mut c.detections_topic, &mut c.annotated_topic] {
                    // (in the root namespace, "/name" and "name" are the same topic)
                    if !t.is_empty() && (t == from || c.namespace == "/" && from.strip_prefix('/') == Some(t.trim_start_matches('/'))) {
                        *t = to.clone();
                        hit = true;
                    }
                }
                if !hit { return Err(format!("remap {from}:={to}: no topic is called {from}")); }
            }
        }
    }
    Ok(Some(c))
}


#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Config, String> {
        parse(s.split_whitespace().map(String::from))?.ok_or_else(|| "help".to_string())
    }

    #[test]
    fn defaults() { assert_eq!(p("").unwrap(), Config::default()); }

    #[test]
    fn options_and_ros_args() {
        let c = p("--conf 0.5 --source=oak --usb2 --image-topic cam/image --ros-args -p class_id:=index -p fps:=10 -r detections:=yolo/dets -r __ns:=/robot -r __node:=det").unwrap();
        assert_eq!(c.conf, 0.5);
        assert_eq!(c.source, Source::Oak);
        assert!(c.usb2 && c.class_index);
        assert_eq!(c.fps, 10.0);
        assert_eq!(c.image_topic, "cam/image");
        assert_eq!(c.detections_topic, "yolo/dets");
        assert_eq!((c.namespace.as_str(), c.node_name.as_str()), ("/robot", "det"));
        let c = p("--ros-args -r image_raw:=/camera/color/image_raw -- --size 320x240").unwrap();
        assert_eq!(c.image_topic, "/camera/color/image_raw");
        assert_eq!((c.width, c.height), (320, 240));
    }

    #[test]
    fn errors() {
        assert!(p("--conf 2").is_err());
        assert!(p("--bogus 1").unwrap_err().contains("unknown option --bogus"));
        assert!(p("--ros-args -p nope:=1").is_err());
        assert!(p("--ros-args -r nothing:=x").is_err());
        assert!(p("--ros-args --params-file x.yaml").is_err());
        assert!(p("--size 640").is_err());
        assert_eq!(p("--help").unwrap_err(), "help");
    }
}
