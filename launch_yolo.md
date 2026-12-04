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

## As a ROS 2 node

```
~/robocar_tools/yolo_vk/run_ros.sh
```

The same camera and detector, but the results go to ROS 2 instead of a window: the detections on
`/detections` (`vision_msgs/msg/Detection2DArray`) and the camera images on `/image_raw`
(`sensor_msgs/msg/Image`, 640x360 rgb8, 25 fps), so it replaces the ROS camera node (stop that first).
No ROS installation is needed on the Pi. Build it once with
`cargo build --release -p yolo_ros --features oak`.

- Options go after the command: `--conf 0.4` (threshold), `--annotated-topic image_annotated` (also
  publish the images with the boxes drawn), `--image-topic ""` (do not publish the camera images),
  `--ros-args -r __ns:=/robot` (namespace). `yolo_ros --help` lists them all.
- `ROS_DOMAIN_ID=5` in front of the command uses another ROS domain, `OAK_FPS=10` a slower camera.
- Check from any machine with ROS 2 in the same network and domain: `ros2 topic echo /detections`,
  `ros2 topic hz /detections`, `ros2 param set /yolo_vk conf 0.5`.
- It prints a line with the speed and the last detections every 5 seconds (`--verbose`: every frame).
