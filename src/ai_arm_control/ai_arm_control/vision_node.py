"""
AI Arm Vision Node
==================
Uses gz CLI to poll the red box position from Gazebo.

The camera-based approach doesn't work reliably in WSL2 (ogre/ogre2
rendering issues cause greyscale-only camera output).

Instead, we poll the Gazebo model pose using subprocess gz model command.
"""

import subprocess
import re
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

MODEL_NAME = 'true_red_box'
WORLD_NAME = 'empty'
POLL_RATE_HZ = 1.0   # poll every 0.2s


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')

        self.declare_parameter('camera_topic', '/overhead_camera/image_raw')
        self.declare_parameter('ground_plane_z', 0.025)

        self.pose_pub = self.create_publisher(PoseStamped, '/detected_object', 10)

        self.create_timer(1.0 / POLL_RATE_HZ, self._poll_gz_model)

        self.get_logger().info(
            f'Vision Node started. Polling Gazebo model: {MODEL_NAME} at {POLL_RATE_HZ}Hz')

    def _poll_gz_model(self):
        try:
            result = subprocess.run(
                ['gz', 'model', '-m', MODEL_NAME, '-p'],
                capture_output=True, text=True, timeout=3.0
            )
            output = result.stdout
        except subprocess.TimeoutExpired:
            return
        except Exception as e:
            self.get_logger().debug(f'gz model call error: {e}')
            return

        # Parse: "    [X Y Z]" line after "Pose [ XYZ (m) ]"
        # Output format:
        #   - Pose [ XYZ (m) ] [ RPY (rad) ]:
        #     [0.4 0.0 0.025]
        #     [0.0 0.0 0.0]
        match = re.search(
            r'Pose\s*\[.*?\].*?:\s*\[([^\]]+)\]',
            output, re.DOTALL
        )
        if not match:
            self.get_logger().debug(f'Could not parse gz model output: {repr(output[:100])}')
            return

        try:
            coords = [float(v) for v in match.group(1).split()]
            x, y, z = coords[0], coords[1], coords[2]
        except (ValueError, IndexError) as e:
            self.get_logger().debug(f'Failed to parse coords: {e}')
            return

        # Skip if still falling
        if z > 0.15:
            self.get_logger().debug(f'Box at z={z:.3f}, still falling, skip')
            return

        # Sanity: within robot workspace
        if x < -0.1 or x > 0.8 or abs(y) > 0.6:
            self.get_logger().debug(
                f'Box at ({x:.3f},{y:.3f}) outside workspace, skip')
            return

        ground_z = self.get_parameter('ground_plane_z').value

        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = ground_z
        pose.pose.orientation.w = 1.0

        self.pose_pub.publish(pose)
        self.get_logger().info(
            f'Box at ({x:.3f}, {y:.3f}, {z:.3f}) -> '
            f'publishing grasp target z={ground_z:.3f}')


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
