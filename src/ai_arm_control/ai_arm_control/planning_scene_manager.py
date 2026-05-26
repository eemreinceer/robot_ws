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
    ROBOT_LINKS = [
        'base_link', 'Link_1', 'Link_2', 'Link_3',
        'Link_4', 'Link_5', 'Link_6',
        # tcp: SRDF tip_link, AttachedCollisionObject.link_name='tcp'.
        # URDF'de boş geometry — MoveIt zaten collision check'e dahil etmiyor;
        # ACM tutarlılığı ve attached-object accounting için listeye dahil.
        'tcp',
        'Gripper_link1', 'Gripper_link2',
    ]

    # Keep this in sync with my_robot.srdf disable_collisions entries that
    # involve links present in the ACM below.
    # Must stay in sync with my_robot.srdf disable_collisions entries.
    ALLOWED_SELF_COLLISION_PAIRS = {
        # Adjacent links
        ('base_link', 'Link_1'),
        ('Link_1', 'Link_2'),
        ('Link_2', 'Link_3'),
        ('Link_3', 'Link_4'),
        ('Link_4', 'Link_5'),
        ('Link_5', 'Link_6'),
        ('Link_6', 'Gripper_link1'),
        ('Link_6', 'Gripper_link2'),
        ('Gripper_link1', 'Gripper_link2'),
        # Skip-1 non-adjacent
        ('base_link', 'Link_2'),
        ('Link_1', 'Link_3'),
        ('Link_2', 'Link_4'),
        ('Link_3', 'Link_5'),
        ('Link_4', 'Link_6'),
        # Forearm/wrist with gripper (down-reach configurations)
        ('Link_3', 'Gripper_link1'),
        ('Link_3', 'Gripper_link2'),
        ('Link_4', 'Gripper_link1'),
        ('Link_4', 'Gripper_link2'),
        ('Link_5', 'Gripper_link1'),
        ('Link_5', 'Gripper_link2'),
        # Base/Link_1 vs gripper: deep-reach and ground-level pick
        ('base_link', 'Gripper_link1'),
        ('base_link', 'Gripper_link2'),
        ('Link_1', 'Gripper_link1'),
        ('Link_1', 'Gripper_link2'),
        # Link_1/Link_2 vs Link_6: folded arm configurations
        ('Link_1', 'Link_6'),
        ('Link_2', 'Link_6'),
        ('Link_2', 'Gripper_link1'),
        ('Link_2', 'Gripper_link2'),
        # base_link vs Link_3: fully folded arm
        ('base_link', 'Link_3'),
        # tcp ↔ komşu linkler (SRDF disable_collisions, my_robot.srdf:39-41)
        ('Link_6', 'tcp'),
        ('tcp', 'Gripper_link1'),
        ('tcp', 'Gripper_link2'),
    }

    GROUND_CONTACT_ALLOWED_LINKS = {
        'base_link',
    }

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

    def _build_allowed_collision_matrix(self):
        """Allow ground contact and attached-object contact without wiping
        SRDF self-collision exemptions.

        When a box is grasped (AttachedCollisionObject), it must be added to
        the ACM so MoveIt treats it as part of the robot kinematic chain.
        Without this, MoveIt considers the grasped box to be in collision
        with robot links and refuses to plan motions.
        """
        # Start with robot links + ground
        all_names = list(self.ROBOT_LINKS) + ['ground_plane']

        # Add any attached objects (e.g. 'grasped_box') to the ACM
        attached_touch_map: dict[str, list[str]] = {}
        for obj_id, aco in self._attached_objects.items():
            if obj_id not in all_names:
                all_names.append(obj_id)
            attached_touch_map[obj_id] = list(aco.touch_links) if aco.touch_links else []

        allowed_pairs = {
            frozenset(pair) for pair in self.ALLOWED_SELF_COLLISION_PAIRS
        }
        # Ground contact stays collision-checked except for explicit exemptions.
        allowed_pairs.update(
            frozenset((link, 'ground_plane'))
            for link in self.GROUND_CONTACT_ALLOWED_LINKS
            if link in all_names
        )
        # Attached objects: only the declared touch_links are exempt.
        for obj_id, touch_links in attached_touch_map.items():
            for link in touch_links:
                if link in all_names:
                    allowed_pairs.add(frozenset((obj_id, link)))
            if obj_id in self.GROUND_CONTACT_ALLOWED_LINKS:
                allowed_pairs.add(frozenset((obj_id, 'ground_plane')))
            for link in self.GROUND_CONTACT_ALLOWED_LINKS:
                allowed_pairs.add(frozenset((obj_id, link)))
            for other_id in attached_touch_map:
                if other_id != obj_id:
                    allowed_pairs.add(frozenset((obj_id, other_id)))

        acm = AllowedCollisionMatrix()
        acm.entry_names = all_names
        for row_name in all_names:
            entry = AllowedCollisionEntry()
            entry.enabled = [
                row_name == col_name or frozenset((row_name, col_name)) in allowed_pairs
                for col_name in all_names
            ]
            acm.entry_values.append(entry)
        return acm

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

        if self._attached_objects:
            scene.robot_state.is_diff = True
            for aco in self._attached_objects.values():
                scene.robot_state.attached_collision_objects.append(aco)

        scene.allowed_collision_matrix = self._build_allowed_collision_matrix()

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
