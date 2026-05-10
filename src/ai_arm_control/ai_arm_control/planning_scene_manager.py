"""
Planning Scene Manager
======================
MoveIt2 planning scene'e ground_plane ve diger cisimleri
CollisionObject olarak ekler. Bu sayede MoveIt2 planlama
yaparken zeminle carpismayi hesaba katar.

Kullanim:
  ros2 run ai_arm_control planning_scene_manager
"""

import rclpy
from rclpy.node import Node
from moveit_msgs.msg import CollisionObject, PlanningScene
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from std_msgs.msg import Header


class PlanningSceneManager(Node):
    def __init__(self):
        super().__init__('planning_scene_manager')

        self.declare_parameter('ground_plane_z', 0.0)
        self.declare_parameter('ground_plane_size', 100.0)
        self.declare_parameter('publish_rate_hz', 0.2)

        self._scene_pub = self.create_publisher(
            PlanningScene, '/planning_scene', 10)

        rate = self.get_parameter('publish_rate_hz').value
        self.create_timer(1.0 / rate, self._publish_scene)

        self.get_logger().info('Planning Scene Manager baslatildi!')

    def _publish_scene(self):
        """Zemini MoveIt planning scene'e ekle."""
        scene = PlanningScene()
        scene.is_diff = True

        # Ground plane collision object
        co = CollisionObject()
        co.id = 'ground_plane'
        co.header = Header()
        co.header.frame_id = 'world'
        co.header.stamp = self.get_clock().now().to_msg()

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [100.0, 100.0, 0.01]  # Ince plaka

        pose = Pose()
        pose.position.z = self.get_parameter('ground_plane_z').value - 0.005
        # Yuzey z=0'dan 5mm asagida, kalinlik 1cm
        pose.orientation.w = 1.0

        co.primitives.append(box)
        co.primitive_poses.append(pose)
        co.operation = CollisionObject.ADD

        scene.world.collision_objects.append(co)

        self._scene_pub.publish(scene)


def main(args=None):
    rclpy.init(args=args)
    node = PlanningSceneManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
