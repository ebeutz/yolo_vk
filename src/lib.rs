//! yolo_vk as a library, for programs other than the `yolo_vk` CLI (src/main.rs, whose header lists the
//! YVK_* environment switches the engine reads): the engine (`engine::Engine`), the ONNX parser, the WGSL
//! kernel generators, the Vulkan device, and the detection pipeline around them (`detect`).
//!
//! ```no_run
//! let eng = yolo_vk::engine::Engine::load("models/yolo26n_384x640.onnx", &[], true)?;
//! let img = image::open("image.jpg")?.to_rgb8();
//! for d in yolo_vk::detect::detect(&eng, &img, 0.35)? { println!("{} {:.2}", yolo_vk::detect::COCO[d.cls], d.score); }
//! # Ok::<(), anyhow::Error>(())
//! ```
pub mod detect;
pub mod engine;
pub mod gpu;
pub mod onnx;
pub mod shaders;
