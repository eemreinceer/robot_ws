"""
MoveToNamedTarget Action Server
Wraps the /named_target topic interface as a ROS2 action.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from ai_arm_actions.action import MoveToNamedTarget

_STATUS_TERMINAL = {'SUCCEEDED', 'ABORTED', 'REJECTED', 'ERROR'}


class MoveToNamedTargetServer(Node):
    def __init__(self):
        super().__init__('move_to_named_target_server')
        self._arm_status = 'UNKNOWN'

        self._named_target_pub = self.create_publisher(String, '/named_target', 10)
        self.create_subscription(String, '/arm_status', self._status_cb, 10)

        self._server = ActionServer(
            self, MoveToNamedTarget, 'move_to_named_target', self._execute_cb)
        self.get_logger().info('MoveToNamedTargetServer ready')

    def _status_cb(self, msg: String):
        self._arm_status = msg.data

    def _execute_cb(self, goal_handle):
        goal = goal_handle.request
        self._arm_status = 'UNKNOWN'

        msg = String()
        msg.data = goal.target_name
        self._named_target_pub.publish(msg)

        rate = self.create_rate(10)
        timeout_sec = 30.0
        elapsed = 0.0
        while rclpy.ok():
            if self._arm_status in _STATUS_TERMINAL:
                break
            goal_handle.publish_feedback(MoveToNamedTarget.Feedback(state='EXECUTING'))
            rate.sleep()
            elapsed += 0.1
            if elapsed > timeout_sec:
                self._arm_status = 'ABORTED'
                break

        result = MoveToNamedTarget.Result()
        if self._arm_status == 'SUCCEEDED':
            result.success = True
            goal_handle.succeed()
        else:
            result.success = False
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = MoveToNamedTargetServer()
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
