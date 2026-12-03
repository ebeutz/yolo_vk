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
- For the live camera: a Luxonis OAK-D and a Python environment with `depthai` 2.x.
- For `--selftest` only: Python with `onnx`, `onnxruntime`, `numpy` and `Pillow`.

`.cargo/config.toml` builds for `target-cpu=cortex-a76`, the Pi 5's CPU.

## Build

```
cargo build --release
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

`run_oak.sh` gets its frames from `../yolo_rs/oak_frames.py`, run with the depthai environment at
`/home/pi/env`. Neither is part of this repository, so adjust those two paths for another setup.
The script writes raw 640x360 RGB frames to stdout; any program that does the same can feed `--stream`.

## Checking correctness

```
python3 tools/ort_ref.py models/yolo26n_384x640.onnx image.jpg outdir
./target/release/yolo_vk models/yolo26n_384x640.onnx --selftest outdir/input.bin outdir/ref.bin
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
| `tools/ort_ref.py` | ONNX Runtime reference for `--selftest` |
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
