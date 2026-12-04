#!/bin/bash
# OAK-D -> YOLO26n on the Pi GPU -> ROS 2: vision_msgs/Detection2DArray on /detections, and the camera
# images (sensor_msgs/Image rgb8, 25 fps) on /image_raw for the other nodes. Usage: ./run_ros.sh [yolo_ros options]
#   e.g. ./run_ros.sh --conf 0.4 --annotated-topic image_annotated --ros-args -r __ns:=/robot
# Later options override the ones below (./run_ros.sh --source topic --image-topic /camera/image_raw: detect
# on another node's images instead). yolo_ros --help lists the options.
# No ROS installation is needed. ROS_DOMAIN_ID and ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST are honoured.
# Stop the ROS camera node first (only one process can open the OAK-D): this one publishes the images instead.
# Build first: cargo build --release -p yolo_ros --features oak
cd "$(dirname "$0")"

if [ ! -x target/release/yolo_ros ]; then
  echo "target/release/yolo_ros is missing: run  cargo build --release -p yolo_ros --features oak" >&2
  exit 1
fi
exec ./target/release/yolo_ros --model models/yolo26n_384x640.onnx --source oak --size 640x360 --fps "${OAK_FPS:-25}" "$@"
