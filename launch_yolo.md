# Launch YOLO26n on the Pi GPU with the OAK-D camera

```
~/robocar_tools/yolo_vk/run_oak.sh 1000000 0.35 --show
```

A window opens on the Pi desktop with the camera feed and the GPU detections.
Press Esc or close the window to stop.

## Options (positional)

- **First number:** how many frames to run before stopping on its own. `1000000` means effectively forever.
- **Second number:** confidence threshold. Lower (e.g. `0.25`) shows more boxes; higher shows fewer.
- **`--show`:** opens the window. Leave it off to get only the text log in the terminal.
- **`YVK_F16=0`** in front of the command runs in full precision (slower, about 109 ms/frame instead of about 44.6).

## Before launching

- Build both programs once: `cargo build --release -p yolo_vk -p oak_frames` (depthai is prebuilt and
  linked into `oak_frames`; no Python environment is used).

- Only one program can use the OAK-D at a time. Stop the ROS camera node, or any other YOLO window, first.
- Over SSH the window still appears on the Pi's own desktop: the script sends it to the desktop's Wayland compositor (or, if there is none, to X display `:0`).
- The last processed frame is saved to `~/robocar_tools/yolo_vk/last_vk.jpg`.

## Expected speed

About 44.6 ms per frame (around 22.4 fps) without the window, about 46 ms (around 21.7 fps) with it.
The fps shown is the average since the first frame.

The window is a native Wayland window. Through X11 (XWayland) every shown frame costs the GPU about
8 ms more; `WAYLAND_DISPLAY=` (empty) in front of the command forces that old path.
`YVK_SHOW_SCALE=1` in front of the command shows the window at camera size (640x360) instead of
twice that, which saves another 1 to 2 ms per frame.

The script runs the camera at 25 fps and always detects on the newest frame, so the GPU sets the pace.
`OAK_FPS=10` in front of the command slows the camera down (the detector then waits for it).

The very first start after the program or the GPU driver changed takes about 20 seconds longer:
the GPU programs are compiled once and then cached in `~/.cache/mesa_shader_cache`.
