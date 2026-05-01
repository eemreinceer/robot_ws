#!/bin/bash

# profile_node.sh - A tool to profile ROS 2 nodes using Valgrind or Perf
# Usage: ./profile_node.sh <package_name> <executable_name> [tool: valgrind|perf]

PACKAGE=$1
EXECUTABLE=$2
TOOL=${3:-valgrind}

if [ -z "$PACKAGE" ] || [ -z "$EXECUTABLE" ]; then
    echo "Usage: $0 <package_name> <executable_name> [tool: valgrind|perf]"
    exit 1
fi

echo "Profiling $PACKAGE $EXECUTABLE using $TOOL..."

if [ "$TOOL" == "valgrind" ]; then
    ros2 run --prefix 'valgrind --tool=callgrind --callgrind-out-file=callgrind.out.%p' $PACKAGE $EXECUTABLE
    echo "Profiling finished. Output saved to callgrind.out.<pid>"
    echo "To visualize, use: kcachegrind callgrind.out.<pid>"
elif [ "$TOOL" == "perf" ]; then
    ros2 run --prefix 'perf record -g' $PACKAGE $EXECUTABLE
    echo "Profiling finished. Output saved to perf.data"
    echo "To visualize, use: perf report"
else
    echo "Unknown tool: $TOOL. Supported: valgrind, perf"
    exit 1
fi
