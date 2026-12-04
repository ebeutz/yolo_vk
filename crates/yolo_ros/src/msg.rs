//! The ROS 2 messages the node sends and receives, as plain Rust structs that serde turns into exactly
//! the CDR bytes of the ROS 2 IDL types (fields in .msg order; nested messages inline; `T[]` = u32 count +
//! elements; `T[N]` = N elements; `string` = u32 length with the NUL + bytes + NUL). The definitions
//! follow ROS 2 Jazzy / Humble: std_msgs, builtin_interfaces, sensor_msgs and vision_msgs 4.x (where
//! `BoundingBox2D.center` is a `vision_msgs/Pose2D` and `ObjectHypothesisWithPose` holds an
//! `ObjectHypothesis`). The unit tests check the encoding against bytes made by rclpy.
use ros2_client::{Message, MessageTypeName};
use serde::{Deserialize, Serialize};

/// The DDS type name ROS gives a message type, e.g. "sensor_msgs::msg::dds_::Image_".
pub fn type_name<M: RosMessage>() -> MessageTypeName {
    MessageTypeName::new(M::PACKAGE, M::NAME)
}

/// A message type with its ROS package and name.
pub trait RosMessage: Message {
    const PACKAGE: &'static str;
    const NAME: &'static str;
}

/// builtin_interfaces/Time
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Time { pub sec: i32, pub nanosec: u32 }

impl Time {
    /// From nanoseconds since the Unix epoch.
    #[cfg_attr(not(feature = "oak"), allow(dead_code))]
    pub fn from_nanos(ns: i64) -> Time { Time { sec: ns.div_euclid(1_000_000_000) as i32, nanosec: ns.rem_euclid(1_000_000_000) as u32 } }
}

/// std_msgs/Header
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Header { pub stamp: Time, pub frame_id: String }

/// sensor_msgs/Image
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Image {
    pub header: Header,
    pub height: u32,
    pub width: u32,
    pub encoding: String,
    pub is_bigendian: u8,
    pub step: u32,
    #[serde(with = "serde_bytes")] // one copy of the whole buffer, not a byte at a time
    pub data: Vec<u8>,
}
impl Message for Image {}
impl RosMessage for Image { const PACKAGE: &'static str = "sensor_msgs"; const NAME: &'static str = "Image"; }

/// vision_msgs/Point2D
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point2D { pub x: f64, pub y: f64 }

/// vision_msgs/Pose2D
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Pose2D { pub position: Point2D, pub theta: f64 }

/// vision_msgs/BoundingBox2D: centre and size, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox2D { pub center: Pose2D, pub size_x: f64, pub size_y: f64 }

/// geometry_msgs/Point
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point { pub x: f64, pub y: f64, pub z: f64 }

/// geometry_msgs/Quaternion
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quaternion { pub x: f64, pub y: f64, pub z: f64, pub w: f64 }
impl Default for Quaternion { fn default() -> Self { Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 } } } // (the .msg default)

/// geometry_msgs/Pose
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Pose { pub position: Point, pub orientation: Quaternion }

/// geometry_msgs/PoseWithCovariance
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoseWithCovariance { pub pose: Pose, #[serde(with = "array36")] pub covariance: [f64; 36] }
impl Default for PoseWithCovariance { fn default() -> Self { PoseWithCovariance { pose: Pose::default(), covariance: [0.0; 36] } } }

/// `double[36]`: 36 values without a count (serde derives arrays only up to 32 elements).
mod array36 {
    use serde::de::{Deserializer, Error, SeqAccess, Visitor};
    use serde::ser::{SerializeTuple, Serializer};

    pub fn serialize<S: Serializer>(a: &[f64; 36], s: S) -> Result<S::Ok, S::Error> {
        let mut t = s.serialize_tuple(36)?;
        for v in a { t.serialize_element(v)?; }
        t.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; 36], D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = [f64; 36];
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("36 doubles") }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<[f64; 36], A::Error> {
                let mut a = [0.0; 36];
                for (i, v) in a.iter_mut().enumerate() { *v = seq.next_element()?.ok_or_else(|| A::Error::invalid_length(i, &self))?; }
                Ok(a)
            }
        }
        d.deserialize_tuple(36, V)
    }
}

/// vision_msgs/ObjectHypothesis
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectHypothesis { pub class_id: String, pub score: f64 }

/// vision_msgs/ObjectHypothesisWithPose
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectHypothesisWithPose { pub hypothesis: ObjectHypothesis, pub pose: PoseWithCovariance }

/// vision_msgs/Detection2D
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Detection2D { pub header: Header, pub results: Vec<ObjectHypothesisWithPose>, pub bbox: BoundingBox2D, pub id: String }

/// vision_msgs/Detection2DArray
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Detection2DArray { pub header: Header, pub detections: Vec<Detection2D> }
impl Message for Detection2DArray {}
impl RosMessage for Detection2DArray { const PACKAGE: &'static str = "vision_msgs"; const NAME: &'static str = "Detection2DArray"; }

impl Image {
    /// An rgb8 image message of `rgb` (packed rows, width * height * 3 bytes).
    pub fn rgb8(header: Header, width: u32, height: u32, rgb: Vec<u8>) -> Image {
        Image { header, height, width, encoding: "rgb8".into(), is_bigendian: 0, step: width * 3, data: rgb }
    }

    /// The pixels as RGB8, from the encodings rgb8, bgr8, rgba8, bgra8 and mono8 (with any row step).
    /// An rgb8 image with packed rows is taken over as it is, without a copy.
    pub fn into_rgb(self) -> Result<image::RgbImage, String> {
        let (w, h, step) = (self.width as usize, self.height as usize, self.step as usize);
        // channels, and where R, G, B are in a pixel
        let (ch, idx) = match self.encoding.as_str() {
            "rgb8" => (3, [0, 1, 2]),
            "bgr8" => (3, [2, 1, 0]),
            "rgba8" => (4, [0, 1, 2]),
            "bgra8" => (4, [2, 1, 0]),
            "mono8" | "8UC1" => (1, [0, 0, 0]),
            e => return Err(format!("unsupported encoding {e:?} (rgb8, bgr8, rgba8, bgra8, mono8)")),
        };
        if w == 0 || h == 0 || step < w * ch || self.data.len() < step * (h - 1) + w * ch {
            return Err(format!("bad image: {w}x{h} {}, step {step}, {} bytes", self.encoding, self.data.len()));
        }
        if ch == 3 && idx == [0, 1, 2] && step == w * 3 {
            let mut data = self.data;
            data.truncate(w * h * 3);
            return image::RgbImage::from_raw(w as u32, h as u32, data).ok_or_else(|| "bad image".to_string());
        }
        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in self.data.chunks(step).take(h) {
            for px in row[..w * ch].chunks_exact(ch) { rgb.extend_from_slice(&[px[idx[0]], px[idx[1]], px[idx[2]]]); }
        }
        image::RgbImage::from_raw(w as u32, h as u32, rgb).ok_or_else(|| "bad image".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn into_rgb() {
        let im = |enc: &str, w: u32, h: u32, step: u32, data: Vec<u8>| Image { encoding: enc.into(), width: w, height: h, step, data, ..Default::default() };
        let want = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(im("rgb8", 2, 2, 6, want.clone()).into_rgb().unwrap().into_raw(), want);
        assert_eq!(im("bgr8", 2, 2, 6, vec![3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10]).into_rgb().unwrap().into_raw(), want);
        // padded rows
        assert_eq!(im("rgb8", 2, 2, 8, vec![1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12]).into_rgb().unwrap().into_raw(), want);
        assert_eq!(im("bgra8", 1, 2, 4, vec![3, 2, 1, 255, 6, 5, 4, 255]).into_rgb().unwrap().into_raw(), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(im("mono8", 2, 1, 2, vec![7, 9]).into_rgb().unwrap().into_raw(), vec![7, 7, 7, 9, 9, 9]);
        assert!(im("rgb8", 2, 2, 6, vec![0; 11]).into_rgb().is_err());
        assert!(im("yuv422", 2, 2, 4, vec![0; 8]).into_rgb().is_err());
        assert!(im("rgb8", 2, 2, 5, vec![0; 12]).into_rgb().is_err());
    }
}

#[cfg(test)]
mod wire {
    use super::*;
    use cdr_encoding::{from_bytes, to_vec};
    use byteorder::LittleEndian;

    fn hex(s: &str) -> Vec<u8> { (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }

    /// `ours` must decode to `value`, have the length of the rclpy bytes and the same bytes, except
    /// for alignment padding, which rclpy leaves uninitialised (ours is 0).
    fn check<M: Message + PartialEq + std::fmt::Debug>(value: &M, rclpy: &str) {
        let r = hex(rclpy);
        assert_eq!(&r[..4], &[0, 1, 0, 0], "CDR little-endian encapsulation");
        let r = &r[4..];
        let (decoded, n) = from_bytes::<M, LittleEndian>(r).unwrap();
        assert_eq!(&decoded, value);
        assert_eq!(n, r.len());
        let ours = to_vec::<M, LittleEndian>(value).unwrap();
        assert_eq!(ours.len(), r.len());
        for (i, (a, b)) in ours.iter().zip(r).enumerate() { assert!(a == b || *a == 0, "byte {i}: {a:#x} vs rclpy {b:#x}"); }
    }

    // Made with rclpy.serialization.serialize_message (ROS 2 Jazzy, vision_msgs 4.1.1).
    const DET: &str = "0001000000f1536515cd5b070400000063616d000200000000f1536515cd5b070400000063616d000100000007000000706572736f6e001c81190200000000000000ec3f000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000f03f00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000874400000000000886640000000000000000000000000000059400000000000006940010000000000000000f1536515cd5b070400000063616d000100000004000000646f67007c057203000000000000e03f000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000f03f000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000244000000000000034400000000000000000000000000000104000000000000020400100000000";
    const IMG: &str = "000100000500000006000000040000006f616b0001000000020000000500000062677238000074720600000006000000010203040506";

    #[test]
    fn detection2darray_matches_rclpy() {
        let header = Header { stamp: Time { sec: 1_700_000_000, nanosec: 123_456_789 }, frame_id: "cam".into() };
        let det = |cls: &str, score: f64, cx: f64, cy: f64, w: f64, h: f64| Detection2D {
            header: header.clone(),
            results: vec![ObjectHypothesisWithPose { hypothesis: ObjectHypothesis { class_id: cls.into(), score }, pose: Default::default() }],
            bbox: BoundingBox2D { center: Pose2D { position: Point2D { x: cx, y: cy }, theta: 0.0 }, size_x: w, size_y: h },
            id: String::new(),
        };
        let a = Detection2DArray { header: header.clone(), detections: vec![det("person", 0.875, 320.5, 180.25, 100.0, 200.0), det("dog", 0.5, 10.0, 20.0, 4.0, 8.0)] };
        check(&a, DET);
    }

    #[test]
    fn image_matches_rclpy() {
        let im = Image { header: Header { stamp: Time { sec: 5, nanosec: 6 }, frame_id: "oak".into() }, height: 1, width: 2,
                         encoding: "bgr8".into(), is_bigendian: 0, step: 6, data: vec![1, 2, 3, 4, 5, 6] };
        check(&im, IMG);
    }

    #[test]
    fn dds_type_names() {
        assert_eq!(type_name::<Image>().dds_msg_type(), "sensor_msgs::msg::dds_::Image_");
        assert_eq!(type_name::<Detection2DArray>().dds_msg_type(), "vision_msgs::msg::dds_::Detection2DArray_");
    }

    #[test]
    fn time_from_nanos() {
        assert_eq!(Time::from_nanos(1_500_000_000), Time { sec: 1, nanosec: 500_000_000 });
        assert_eq!(Time::from_nanos(-1), Time { sec: -1, nanosec: 999_999_999 });
    }
}
