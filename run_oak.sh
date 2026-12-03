#!/bin/bash
# OAK-D -> YOLO26n (custom WGSL engine on the VideoCore VII GPU (f16; YVK_F16=0 for f32)). Usage: ./run_oak.sh [max_frames] [conf] [--show]
# --show opens a live window on the Pi desktop (Esc or close to quit).
# Stop the ROS camera first (only one process can open the OAK-D).
# Build first: cargo build --release && cargo build --release -p oak_frames
cd "$(dirname "$0")"

for b in yolo_vk oak_frames; do
  if [ ! -x "target/release/$b" ]; then
    echo "target/release/$b is missing: run  cargo build --release -p yolo_vk -p oak_frames" >&2
    exit 1
  fi
done

export DISPLAY="${DISPLAY:-:0}"
# --show: the window goes straight to the Wayland compositor if there is one (also when started over ssh).
# Through XWayland every shown frame costs the GPU ~8 ms more. WAYLAND_DISPLAY= (empty) forces X11.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -z "${WAYLAND_DISPLAY+x}" ] && [ -S "$XDG_RUNTIME_DIR/wayland-0" ]; then export WAYLAND_DISPLAY=wayland-0; fi
SHOW=""; ARGS=()
for x in "$@"; do [ "$x" = "--show" ] && SHOW="--show" || ARGS+=("$x"); done
# The camera runs faster than the detector (OAK_FPS, default 25: the detector does about 22.4 fps) and the detector always takes the
# newest frame (YVK_LATEST=1), so the frame rate is set by the GPU and the boxes are as fresh as possible.
export YVK_LATEST="${YVK_LATEST:-1}"
./target/release/oak_frames --size 640x360 --fps "${OAK_FPS:-25}" \
  | ./target/release/yolo_vk models/yolo26n_384x640.onnx --stream 640x360 last_vk.jpg "${ARGS[1]:-0.35}" "${ARGS[0]:-1000000}" $SHOW
