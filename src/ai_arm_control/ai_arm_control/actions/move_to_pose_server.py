"""
MoveToPose Action Server
Wraps the existing /target_pose + /planner_type topic interface as a ROS2 action.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from ai_arm_actions.action import MoveToPose

_STATUS_TERMINAL = {'SUCCEEDED', 'ABORTED', 'REJECTED', 'ERROR'}


class MoveToPoseServer(Node):
    def __init__(self):
        super().__init__('move_to_pose_server')
        self._arm_status = 'UNKNOWN'

        self._target_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self._planner_pub = self.create_publisher(String, '/planner_type', 10)

        self.create_subscription(String, '/arm_status', self._status_cb, 10)

        self._server = ActionServer(self, MoveToPose, 'move_to_pose', self._execute_cb)
        self.get_logger().info('MoveToPoseServer ready')

    def _status_cb(self, msg: String):
        self._arm_status = msg.data

    def _execute_cb(self, goal_handle):
        goal = goal_handle.request
        self._arm_status = 'UNKNOWN'

        planner_msg = String()
        planner_msg.data = goal.planner_id if goal.planner_id else 'PTP'
        self._planner_pub.publish(planner_msg)
        self._target_pub.publish(goal.target_pose)

        feedback = MoveToPose.Feedback()
        feedback.state = 'EXECUTING'
        feedback.progress = 0.0

        rate = self.create_rate(10)
        timeout_sec = 30.0
        elapsed = 0.0
        while rclpy.ok():
            if self._arm_status in _STATUS_TERMINAL:
                break
            goal_handle.publish_feedback(feedback)
            rate.sleep()
            elapsed += 0.1
            if elapsed > timeout_sec:
                self._arm_status = 'ABORTED'
                break

        result = MoveToPose.Result()
        if self._arm_status == 'SUCCEEDED':
            result.success = True
            result.message = 'Motion succeeded'
            goal_handle.succeed()
        else:
            result.success = False
            result.message = f'Motion ended with: {self._arm_status}'
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = MoveToPoseServer()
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
