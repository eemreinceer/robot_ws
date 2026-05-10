#!/bin/bash
# setup_wsl_dds.sh
# =============================================================================
# ROS 2 Jazzy — WSL2 DDS & Hardware Environment Helper
# =============================================================================
# Place this script in your workspace (e.g. robot_ws/scripts/) and source it:
#   source scripts/setup_wsl_dds.sh
#
# What it does:
#   1. Forces ROS 2 traffic onto the loopback interface (localhost-only).
#   2. Points FastRTPS to a WSL-safe XML profile (fastdds_local.xml).
#   3. Offers CycloneDDS equivalent variables (if you switch RMW).
#   4. Fixes common /dev/video* and /dev/ttyUSB* permission issues.
#
# Troubleshooting checklist:
#   - If nodes on Windows host cannot see WSL nodes, that is expected with
#     localhost-only mode. Use a DDS bridge (e.g. ros2_router) for cross-OS.
#   - If camera is not found, ensure usbipd-win attached it:
#       usbipd list
#       usbipd attach --wsl --busid <BUSID>
#   - If serial port is missing, check:
#       ls /dev/tty*
#       dmesg | grep tty
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(dirname "$SCRIPT_DIR")"

echo "[setup_wsl_dds] Configuring DDS for WSL2 localhost-only operation..."

# ---------------------------------------------------------------------------
# 1. ROS 2 Localhost-Only Discovery
# ---------------------------------------------------------------------------
export ROS_LOCALHOST_ONLY=1

# ---------------------------------------------------------------------------
# 2. FastRTPS (default rmw in Jazzy) — bind to loopback
# ---------------------------------------------------------------------------
if [ -f "${WS_ROOT}/fastdds_local.xml" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="${WS_ROOT}/fastdds_local.xml"
    echo "[setup_wsl_dds] FASTRTPS_DEFAULT_PROFILES_FILE -> ${FASTRTPS_DEFAULT_PROFILES_FILE}"
else
    echo "[setup_wsl_dds] WARNING: fastdds_local.xml not found in ${WS_ROOT}"
fi

# ---------------------------------------------------------------------------
# 3. CycloneDDS — uncomment if you switch RMW
# ---------------------------------------------------------------------------
# export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
# export CYCLONEDDS_URI="file://${WS_ROOT}/cyclonedds_local.xml"

# ---------------------------------------------------------------------------
# 4. Hardware permission quick-fixes (non-persistent, safe to run)
# ---------------------------------------------------------------------------
# Camera (V4L2)
if [ -e /dev/video0 ]; then
    if [ ! -r /dev/video0 ] || [ ! -w /dev/video0 ]; then
        echo "[setup_wsl_dds] Fixing /dev/video0 permissions..."
        sudo chmod 666 /dev/video0 2>/dev/null || true
    fi
fi

# Serial port (e.g. Arduino, gripper MCU)
if [ -e /dev/ttyUSB0 ]; then
    if [ ! -r /dev/ttyUSB0 ] || [ ! -w /dev/ttyUSB0 ]; then
        echo "[setup_wsl_dds] Fixing /dev/ttyUSB0 permissions..."
        sudo chmod 666 /dev/ttyUSB0 2>/dev/null || true
    fi
fi
if [ -e /dev/ttyACM0 ]; then
    if [ ! -r /dev/ttyACM0 ] || [ ! -w /dev/ttyACM0 ]; then
        echo "[setup_wsl_dds] Fixing /dev/ttyACM0 permissions..."
        sudo chmod 666 /dev/ttyACM0 2>/dev/null || true
    fi
fi

# ---------------------------------------------------------------------------
# 5. Persistent group membership reminder
# ---------------------------------------------------------------------------
if ! groups "$USER" | grep -qE '\b(video|dialout)\b'; then
    echo "[setup_wsl_dds] NOTE: Add your user to 'video' and 'dialout' groups for persistent permissions:"
    echo "    sudo usermod -aG video,dialout \$USER"
    echo "    Then restart WSL:  wsl --shutdown"
fi

echo "[setup_wsl_dds] Done. Environment ready for local ROS 2 operation."
