#!/bin/bash

# check_dds_perf.sh - Check current DDS and system settings for ROS 2 performance

echo "--- ROS 2 Environment ---"
echo "ROS_DISTRO: $ROS_DISTRO"
echo "RMW_IMPLEMENTATION: $RMW_IMPLEMENTATION"

echo "--- Network Settings ---"
# Check UDP buffer sizes
echo "UDP Max Receive Buffer: $(sysctl -n net.core.rmem_max)"
echo "UDP Max Send Buffer: $(sysctl -n net.core.wmem_max)"

if [ $(sysctl -n net.core.rmem_max) -lt 212992 ]; then
    echo "  [WARNING] UDP receive buffer is small. Consider increasing it for large messages."
fi

echo "--- System Resources ---"
echo "CPU Governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'N/A')"
echo "Memory: $(free -h | awk '/^Mem:/ {print $2}')"

echo "--- ROS 2 Logger Level ---"
echo "Logger Level: ${ROS_LOG_LEVEL:-INFO}"
if [ "$ROS_LOG_LEVEL" == "DEBUG" ]; then
    echo "  [INFO] Debug logging is enabled. This can impact performance in high-rate systems."
fi
