"""
MoveCartesianRelative Action Server
Sends a relative Cartesian delta as an absolute target_pose using the current
TF-reported end-effector position. Falls back to /target_pose + LIN planner.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
import tf2_ros

from ai_arm_actions.action import MoveCartesianRelative

_STATUS_TERMINAL = {'SUCCEEDED', 'ABORTED', 'REJECTED', 'ERROR'}


class MoveCartesianRelativeServer(Node):
    def __init__(self):
        super().__init__('move_cartesian_relative_server')
        self._arm_status = 'UNKNOWN'

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._target_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self._planner_pub = self.create_publisher(String, '/planner_type', 10)

        self.create_subscription(String, '/arm_status', self._status_cb, 10)

        self._server = ActionServer(
            self, MoveCartesianRelative, 'move_cartesian_relative', self._execute_cb)
        self.get_logger().info('MoveCartesianRelativeServer ready')

    def _status_cb(self, msg: String):
        self._arm_status = msg.data

    def _execute_cb(self, goal_handle):
        goal = goal_handle.request
        self._arm_status = 'UNKNOWN'

        try:
            tf = self._tf_buffer.lookup_transform(
                'world', 'Link_6',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=2.0))
            pose = PoseStamped()
            pose.header.frame_id = 'world'
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = tf.transform.translation.x + goal.delta.x
            pose.pose.position.y = tf.transform.translation.y + goal.delta.y
            pose.pose.position.z = tf.transform.translation.z + goal.delta.z
            pose.pose.orientation = tf.transform.rotation
        except Exception as e:
            self.get_logger().error(f'TF lookup failed: {e}')
            result = MoveCartesianRelative.Result()
            result.success = False
            result.fraction = 0.0
            goal_handle.abort()
            return result

        planner_msg = String()
        planner_msg.data = 'LIN'
        self._planner_pub.publish(planner_msg)
        self._target_pub.publish(pose)

        rate = self.create_rate(10)
        timeout_sec = 30.0
        elapsed = 0.0
        while rclpy.ok():
            if self._arm_status in _STATUS_TERMINAL:
                break
            goal_handle.publish_feedback(MoveCartesianRelative.Feedback(state='EXECUTING'))
            rate.sleep()
            elapsed += 0.1
            if elapsed > timeout_sec:
                self._arm_status = 'ABORTED'
                break

        result = MoveCartesianRelative.Result()
        if self._arm_status == 'SUCCEEDED':
            result.success = True
            result.fraction = 1.0
            goal_handle.succeed()
        else:
            result.success = False
            result.fraction = 0.0
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = MoveCartesianRelativeServer()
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
