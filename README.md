# yolo_vk

YOLO26n object detection on the Raspberry Pi 5's VideoCore VII GPU, with a custom inference engine
written in Rust.

The engine does not use a machine-learning framework:
- it parses the ONNX model itself;
- it plans buffers and fuses layers;
- it runs every layer with hand-written WGSL compute shaders through wgpu on Vulkan (Mesa v3dv).

On a Pi 5 it detects at about **44 ms per frame (~22 fps)** in f16 on a 384x640 input, live from an OAK-D
camera. In f32 mode it takes about 109 ms per frame and its output matches ONNX Runtime.

## Requirements

- Raspberry Pi 5 with Raspberry Pi OS (Debian trixie / bookworm) and the Mesa v3dv Vulkan driver
  (`vulkaninfo` should list "V3D 7.1").
- A recent stable Rust from rustup (developed with 1.100). Debian's packaged Rust 1.85 is too old for
  some of the dependencies.
- For the live camera: a Luxonis OAK-D. depthai-core 2.34 comes prebuilt for 64-bit ARM in
  `crates/depthai` and is linked statically, so the Pi needs no Python, no depthai install and no C++
  compiler. As with any depthai program, a user other than root needs Luxonis' udev rule for the camera.
- For `--selftest` only: ONNX Runtime, which `ort_ref` downloads when it is built (see below).

Everything is Rust; there is no Python left in the repository.

`.cargo/config.toml` builds for `target-cpu=cortex-a76`, the Pi 5's CPU.

## Build

```
cargo build --release                 # the detector (yolo_vk, kbench)
cargo build --release -p oak_frames   # the OAK-D frame source (links the prebuilt depthai)
cargo build --release -p yolo_ros --features oak   # the ROS 2 node (see "ROS 2" below)
cargo build --release -p ort_ref      # the ONNX Runtime reference for --selftest
```

The first run after a build or a driver update compiles the GPU
kernels, which takes about 20 s; Mesa then caches them, and later starts take about 0.2 s.

## Use

```
# one image -> annotated out.jpg
./target/release/yolo_vk models/yolo26n_384x640.onnx image.jpg out.jpg 0.35

# raw RGB8 frames of WxH on stdin (e.g. a camera); --show opens a live window
some_frame_source | ./target/release/yolo_vk models/yolo26n_384x640.onnx --stream 640x360 last.jpg 0.35 1000000 --show

# per-layer GPU timing
YVK_PROFILE_OPS=1 ./target/release/yolo_vk models/yolo26n_384x640.onnx --profile image.jpg
```

### Live OAK-D camera

```
./run_oak.sh 1000000 0.35 --show
```

The positional arguments are the maximum frame count and the confidence threshold; `--show` opens the
window. See `launch_yolo.md` for the options and expected speed.

`run_oak.sh` gets its frames from `oak_frames` (`crates/oak_frames`), which streams the OAK-D's colour
camera as raw 640x360 RGB frames to stdout; any program that does the same can feed `--stream`.
`oak_frames --list` lists the cameras it can see; `oak_frames --help` shows its options (size, fps,
device, USB 2).

## ROS 2

`yolo_ros` (`crates/yolo_ros`) runs the detector as a ROS 2 node. It is Rust like the rest: it speaks
DDS itself through the [ros2-client](https://crates.io/crates/ros2-client) crate (0.12, on RustDDS), so
neither the Pi nor the build needs a ROS installation, colcon, Python or C++ (ROS 2 has no packages for
Raspberry Pi OS anyway). It talks to ROS 2 Jazzy nodes on the default Fast DDS and on Cyclone DDS; for
peers on Humble build it with `--no-default-features --features humble` (plus `oak` on the Pi).

```
./run_ros.sh            # OAK-D -> GPU -> /detections, and the camera images on /image_raw
./run_ros.sh --conf 0.4 --annotated-topic image_annotated --ros-args -r __ns:=/robot
./target/release/yolo_ros --image-topic /camera/image_raw   # detect on another node's images
```

The node gets its images in one of two ways:
- `--source oak` (what `run_ros.sh` uses, build feature `oak`, 64-bit ARM only): it opens the OAK-D
  itself, since only one program can, and publishes every camera frame (640x360 rgb8 at 25 fps) on
  `image_raw` in place of the ROS camera node. Stop the ROS camera node first.
- `--source topic` (default; any machine): it subscribes to a `sensor_msgs/Image` topic (rgb8, bgr8,
  rgba8, bgra8, mono8) and always detects on the newest image, dropping the ones that arrived meanwhile.

| Topic (default name) | Type | QoS |
|---|---|---|
| `detections` | `vision_msgs/msg/Detection2DArray` | reliable, volatile, keep last 10 |
| `image_raw` (in, or out with `--source oak`) | `sensor_msgs/msg/Image` | best effort, volatile, keep last (sensor data) |
| `image_annotated` (only with `--annotated-topic`) | `sensor_msgs/msg/Image`, rgb8, boxes drawn | best effort, volatile, keep last 5 |

Every processed image gives one `Detection2DArray` (also when nothing was found), with the image's
header (stamp, frame_id; the OAK-D's frames carry their capture time and `oak_rgb_camera_optical_frame`).
Each box is a `Detection2D` with the same header, `bbox` centre and size in pixels of the source image,
and one `ObjectHypothesisWithPose` whose `class_id` is the COCO name (`person`, `car`, ...; `--class-id
index` gives "0".."79") and `score` the confidence (0..1).

`yolo_ros --help` lists the options. Each is also a ROS parameter (`--ros-args -p conf:=0.5`, `ros2 param
list /yolo_vk`); `conf` can be changed while it runs (`ros2 param set /yolo_vk conf 0.5`). `--ros-args`
also takes remappings of the topic names, the node name and the namespace (`-r detections:=/yolo/dets
-r __node:=yolo -r __ns:=/robot`); parameter files are not supported. `ROS_DOMAIN_ID` selects the domain;
`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` (or the older `ROS_LOCALHOST_ONLY=1`) keeps it on this machine;
`ROS_STATIC_PEERS` is not supported. The YVK_* switches apply as for `yolo_vk`.

Images are large for best-effort UDP: if a subscriber on Fast DDS on another process or machine misses
frames, raise the kernel's default socket receive buffer where it runs, e.g.
`sudo sysctl -w net.core.rmem_default=8388608 net.core.rmem_max=16777216`.

## Checking correctness

```
./target/release/ort_ref models/yolo26n_384x640.onnx image.jpg outdir
./target/release/yolo_vk models/yolo26n_384x640.onnx --selftest outdir/input.bin outdir/ref.bin
```

`ort_ref` writes the same `input.bin` as the earlier Python script did (Pillow's bilinear resize is ported
bit for bit; JPEG decoding can differ by a level or two from Pillow's), and the ONNX Runtime output of it.
Extra arguments after `outdir` name intermediate tensors to dump as `<name>.ref.bin`.

By default the build downloads ONNX Runtime and links it statically. Its 64-bit ARM build needs
glibc 2.38 and GCC 14's C++ runtime, that is Raspberry Pi OS trixie. On bookworm, load ONNX Runtime at
run time instead, for example the library in the `onnxruntime` pip wheel (version 1.17 or later):

```
cargo build --release -p ort_ref --no-default-features --features load-dynamic
ORT_DYLIB_PATH=/path/to/onnxruntime/capi/libonnxruntime.so.1.32.0 ./target/release/ort_ref ...
```

The selftest compares the GPU output with ONNX Runtime's. It reports the largest error, the score error
and the box error. `YVK_F16=0` runs in f32, which matches exactly.

## Layout

| Path | What it is |
|---|---|
| `src/onnx.rs` | ONNX protobuf parser (prost) |
| `src/engine.rs` | Graph planner and runner: layouts, buffer placement, fusion, dispatch |
| `src/shaders.rs` | WGSL kernel generators (convs, attention, pools, head, ...) |
| `src/gpu.rs` | Vulkan device made with ash (robustBufferAccess off), wrapped into wgpu |
| `src/detect.rs` | Letterbox, box decoding, NMS, COCO names, drawing |
| `src/lib.rs` | The engine and `detect` as a library, for `kbench` and `yolo_ros` |
| `src/main.rs` | CLI: image, `--stream`, `--selftest`, `--profile` |
| `src/bin/kbench.rs` | Kernel microbenchmark |
| `crates/depthai` | Rust bindings to depthai-core, prebuilt for aarch64 (see its README) |
| `crates/oak_frames` | OAK-D colour camera -> raw RGB frames on stdout |
| `crates/yolo_ros` | ROS 2 node: images in, `vision_msgs` detections out (pure Rust, no ROS install) |
| `run_oak.sh`, `run_ros.sh` | Launch the OAK-D with the detector: window / log, or ROS 2 |
| `tools/ort_ref` | ONNX Runtime reference for `--selftest` |
| `models/` | YOLO26n exported to ONNX at 384x640 |

## Tuning switches

Every optimisation can be turned off with an environment variable set to `0`, for comparison or
debugging. Examples:
- `YVK_F16=0` runs in f32.
- `YVK_FUSE=0` turns off fused kernels.
- `YVK_SPLIT=0` turns off the output split.

The full list, with what each one does, is in the header comment of `src/main.rs`.

## Other models

The engine runs the operators that YOLO26n uses. Other YOLO-style ONNX models may work if they use the
same operators. To export a model at the same size with Ultralytics:

```
yolo export model=yolo26n.pt format=onnx imgsz=384,640
```

## Licence

GNU Affero General Public License v3.0 or later: see `LICENSE`. `models/yolo26n_384x640.onnx` is
Ultralytics' YOLO26n model, also under AGPL-3.0; see `NOTICE`.
