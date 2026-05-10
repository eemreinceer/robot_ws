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
pkill -f "ros_gz_bridge" || true
pkill -f "parameter_bridge" || true
pkill -f "gz sim" || true
pkill -f "rviz2" || true
pkill -f "move_group" || true
pkill -f "vision_node" || true
pkill -f "arm_controller" || true
pkill -f "coordinator_node" || true

echo "🚀 Simülasyon başlatılıyor (Gazebo + MyRobot 6DOF + MoveIt2 + Vision/Arm/Coordinator)"
echo "   Gazebo ve RViz pencerelerinin açılmasını bekleyin..."
echo "   Kutu spawn için: ./spawn_box.sh <X> <Y> <Z>"

exec ros2 launch ai_arm_control gazebo_sim.launch.py
