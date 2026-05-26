#!/bin/bash
# AI Robot Arm Pick-and-Place — Simülasyon Başlatıcı
#
# Kullanım:    ./start_simulation.sh
# Kutu spawn: ./spawn_box.sh <X> <Y> <Z>

set -e

WS=/home/pipe/projects/robot_ws
SETUP=$WS/install/setup.bash

if [ ! -f "$SETUP" ]; then
    echo "❌ install/setup.bash bulunamadı. Önce: colcon build" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$SETUP"

# Yeni mimari için kaynak yollarını ayarla
export GZ_SIM_RESOURCE_PATH=$WS/src/my_robot_description:$WS/src/ai_arm_control:$WS/src:/opt/ros/jazzy/share${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}
export FASTRTPS_DEFAULT_PROFILES_FILE=$WS/fastdds_profile.xml

trap 'jobs -p | xargs -r kill 2>/dev/null; wait 2>/dev/null' EXIT INT TERM

# Temizlik: Kalan zombi prosesleri kapat
pkill -9 -f "ros_gz_bridge" || true
pkill -9 -f "parameter_bridge" || true
pkill -9 -f "gz sim" || true
pkill -9 -f "ruby.*gz" || true
pkill -9 -f "rviz2" || true
pkill -9 -f "move_group" || true
pkill -9 -f "robot_state_publisher" || true
pkill -9 -f "planning_scene_manager" || true
pkill -9 -f "vision_node" || true
pkill -9 -f "arm_controller" || true
pkill -9 -f "coordinator_node" || true
pkill -9 -f "move_to_pose_server" || true
pkill -9 -f "move_cartesian_relative_server" || true
pkill -9 -f "move_to_named_target_server" || true
pkill -9 -f "set_gripper_span_server" || true
pkill -9 -f "attach_object_server" || true
pkill -9 -f "detach_object_server" || true
pkill -9 -f "bt_executor" || true
pkill -9 -f "spawner" || true
sleep 2

echo "🚀 Simülasyon başlatılıyor (Gazebo + MyRobot 6DOF + MoveIt2 + Vision/Arm/Coordinator)"
echo "   Gazebo ve RViz pencerelerinin açılmasını bekleyin..."
echo "   Kutu spawn için: ./spawn_box.sh <X> <Y> <Z>"

exec ros2 launch ai_arm_control gazebo_sim.launch.py "$@"
