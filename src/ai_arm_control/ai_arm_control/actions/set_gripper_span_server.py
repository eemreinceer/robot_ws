"""
SetGripperSpan Action Server
Wraps the /gripper/command + /gripper/target_span topic interface as a ROS2 action.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String, Float64

from ai_arm_actions.action import SetGripperSpan


class SetGripperSpanServer(Node):
    def __init__(self):
        super().__init__('set_gripper_span_server')

        self._gripper_pub = self.create_publisher(String, '/gripper/command', 10)
        self._span_pub = self.create_publisher(Float64, '/gripper/target_span', 10)

        self._server = ActionServer(
            self, SetGripperSpan, 'set_gripper_span', self._execute_cb)
        self.get_logger().info('SetGripperSpanServer ready')

    def _execute_cb(self, goal_handle):
        span = float(goal_handle.request.span)

        self._span_pub.publish(Float64(data=span))
        cmd = String()
        cmd.data = f'open_span:{span:.6f}'
        self._gripper_pub.publish(cmd)

        # Gripper has no position feedback — wait a fixed settle time
        rate = self.create_rate(10)
        for _ in range(15):  # ~1.5s
            rate.sleep()

        result = SetGripperSpan.Result()
        result.success = True
        goal_handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = SetGripperSpanServer()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
