"""
DetachObject Action Server
Publishes to /planning_scene/detach_object and returns success.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from ai_arm_actions.action import DetachObject


class DetachObjectServer(Node):
    def __init__(self):
        super().__init__('detach_object_server')

        self._detach_pub = self.create_publisher(
            String, '/planning_scene/detach_object', 10)

        self._server = ActionServer(
            self, DetachObject, 'detach_object', self._execute_cb)
        self.get_logger().info('DetachObjectServer ready')

    def _execute_cb(self, goal_handle):
        self._detach_pub.publish(String(data=goal_handle.request.object_id))
        self.get_logger().info(f"DetachObject: '{goal_handle.request.object_id}' published")

        result = DetachObject.Result()
        result.success = True
        goal_handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = DetachObjectServer()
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
