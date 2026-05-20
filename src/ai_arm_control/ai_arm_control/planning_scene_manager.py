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
from moveit_msgs.msg import CollisionObject, PlanningScene, AllowedCollisionMatrix, AllowedCollisionEntry
from moveit_msgs.msg import AttachedCollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from std_msgs.msg import Header, String


class PlanningSceneManager(Node):
    def __init__(self):
        super().__init__('planning_scene_manager')

        self.declare_parameter('ground_plane_z', 0.0)
        self.declare_parameter('ground_plane_size', 100.0)
        self.declare_parameter('publish_rate_hz', 0.2)

        self._scene_pub = self.create_publisher(
            PlanningScene, '/planning_scene', 10)

        self._attached_objects: dict[str, AttachedCollisionObject] = {}
        self.create_subscription(
            AttachedCollisionObject, '/planning_scene/attach_object',
            self._on_attach_request, 10)
        self.create_subscription(
            String, '/planning_scene/detach_object',
            self._on_detach_request, 10)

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

        scene.robot_state.is_diff = True
        for aco in self._attached_objects.values():
            scene.robot_state.attached_collision_objects.append(aco)

        # ACM: ground_plane is allowed to "collide" with all robot links.
        # Without this, MoveIt rejects plans where any link's AABB touches z≈0
        # (common at workspace extremes like x=0.5, y=0.2).
        robot_links = [
            'base_link', 'Link_1', 'Link_2', 'Link_3',
            'Link_4', 'Link_5', 'Link_6',
            'Gripper_link1', 'Gripper_link2',
        ]
        all_names = robot_links + ['ground_plane']
        acm = AllowedCollisionMatrix()
        acm.entry_names = all_names
        gp_idx = all_names.index('ground_plane')
        for i, name in enumerate(all_names):
            entry = AllowedCollisionEntry()
            if name == 'ground_plane':
                entry.enabled = [True] * len(all_names)
            else:
                enabled = [False] * len(all_names)
                enabled[gp_idx] = True
                entry.enabled = enabled
            acm.entry_values.append(entry)
        scene.allowed_collision_matrix = acm

        self._scene_pub.publish(scene)


    def _on_attach_request(self, msg: AttachedCollisionObject):
        if not msg.link_name:
            msg.link_name = "Link_6"
        if not msg.touch_links:
            msg.touch_links = ["Link_6", "Gripper_link1", "Gripper_link2"]
        msg.object.operation = CollisionObject.ADD
        self._attached_objects[msg.object.id] = msg
        self.get_logger().info(f"Attaching '{msg.object.id}' to {msg.link_name}")
        self._publish_scene()

    def _on_detach_request(self, msg: String):
        obj_id = msg.data
        if obj_id in self._attached_objects:
            aco = self._attached_objects.pop(obj_id)
            aco.object.operation = CollisionObject.REMOVE
            scene = PlanningScene()
            scene.is_diff = True
            scene.robot_state.is_diff = True
            scene.robot_state.attached_collision_objects.append(aco)
            self._scene_pub.publish(scene)
            self.get_logger().info(f"Detached '{obj_id}'")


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
