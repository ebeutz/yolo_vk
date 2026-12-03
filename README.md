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
| `src/main.rs` | CLI: image, `--stream`, `--selftest`, `--profile` |
| `src/bin/kbench.rs` | Kernel microbenchmark |
| `crates/depthai` | Rust bindings to depthai-core, prebuilt for aarch64 (see its README) |
| `crates/oak_frames` | OAK-D colour camera -> raw RGB frames on stdout |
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
