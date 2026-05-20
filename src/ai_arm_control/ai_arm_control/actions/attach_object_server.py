"""
AttachObject Action Server
Publishes to /planning_scene/attach_object and returns success.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from ai_arm_actions.action import AttachObject


class AttachObjectServer(Node):
    def __init__(self):
        super().__init__('attach_object_server')

        self._attach_pub = self.create_publisher(
            AttachedCollisionObject, '/planning_scene/attach_object', 10)

        self._server = ActionServer(
            self, AttachObject, 'attach_object', self._execute_cb)
        self.get_logger().info('AttachObjectServer ready')

    def _execute_cb(self, goal_handle):
        goal = goal_handle.request

        aco = AttachedCollisionObject()
        aco.link_name = goal.link_name if goal.link_name else 'Link_6'
        aco.touch_links = list(goal.touch_links) if goal.touch_links else [
            'Link_6', 'Gripper_link1', 'Gripper_link2']
        aco.object.id = goal.object_id
        aco.object.header.frame_id = aco.link_name

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [
            float(goal.dimensions.x) if goal.dimensions.x > 0 else 0.04,
            float(goal.dimensions.y) if goal.dimensions.y > 0 else 0.04,
            float(goal.dimensions.z) if goal.dimensions.z > 0 else 0.04,
        ]
        pose = Pose()
        pose.orientation.w = 1.0
        aco.object.primitives.append(box)
        aco.object.primitive_poses.append(pose)
        aco.object.operation = CollisionObject.ADD

        self._attach_pub.publish(aco)
        self.get_logger().info(f"AttachObject: '{goal.object_id}' published")

        result = AttachObject.Result()
        result.success = True
        goal_handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = AttachObjectServer()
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
