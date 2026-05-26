import rclpy
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from ai_arm_control.planning_scene_manager import PlanningSceneManager


def _is_allowed(acm, link1, link2):
    idx1 = acm.entry_names.index(link1)
    idx2 = acm.entry_names.index(link2)
    return acm.entry_values[idx1].enabled[idx2]


class TestPlanningSceneManagerAcm:
    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = PlanningSceneManager()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_ground_plane_does_not_clear_srdf_self_collision_exemptions(self):
        acm = self.node._build_allowed_collision_matrix()

        # These pairs showed up as START_STATE_IN_COLLISION in the runtime log.
        assert _is_allowed(acm, 'Gripper_link1', 'Link_6')
        assert _is_allowed(acm, 'Gripper_link2', 'Link_6')
        assert _is_allowed(acm, 'Link_1', 'Link_2')
        assert _is_allowed(acm, 'Link_1', 'base_link')
        assert _is_allowed(acm, 'Link_2', 'Link_3')
        assert _is_allowed(acm, 'Link_3', 'Link_4')
        assert _is_allowed(acm, 'Link_4', 'Link_5')
        assert _is_allowed(acm, 'Link_5', 'Link_6')

    def test_ground_plane_remains_checked_for_moving_links(self):
        acm = self.node._build_allowed_collision_matrix()

        assert _is_allowed(acm, 'base_link', 'ground_plane')
        for link in self.node.ROBOT_LINKS:
            if link == 'base_link':
                continue
            assert not _is_allowed(acm, link, 'ground_plane')
            assert not _is_allowed(acm, 'ground_plane', link)

    def test_unlisted_robot_pairs_remain_checked(self):
        """ALLOWED_SELF_COLLISION_PAIRS'da olmayan çiftler collision check'te kalmalı.

        Not: Aşağıdaki üç çift ('base_link/Link_3', 'Link_1/Link_6',
        'Link_2/Gripper_link1') eskiden 'checked kalmalı' diye test ediliyordu
        ama runtime'da START_STATE_IN_COLLISION yaratıyorlardı; bilinçli olarak
        ALLOWED_SELF_COLLISION_PAIRS'a eklendiler (planning_scene_manager.py:60-66).
        Bu test sadece gerçekten allow EDİLMEMİŞ çiftleri kontrol eder.
        """
        acm = self.node._build_allowed_collision_matrix()

        # base_link ↔ Link_6: hiç beklenmeyen, allow edilmemiş
        assert not _is_allowed(acm, 'base_link', 'Link_6')
        # base_link ↔ Link_4 / Link_5: doğal olarak collision check'te kalır
        assert not _is_allowed(acm, 'base_link', 'Link_4')
        assert not _is_allowed(acm, 'base_link', 'Link_5')

    def test_tcp_neighbor_pairs_allowed_per_srdf(self):
        """SRDF disable_collisions girdileri (my_robot.srdf:39-41) ACM'de yansımalı."""
        acm = self.node._build_allowed_collision_matrix()

        # tcp ↔ Link_6 (Adjacent), tcp ↔ Gripper_link{1,2} (Default)
        assert _is_allowed(acm, 'Link_6', 'tcp')
        assert _is_allowed(acm, 'tcp', 'Gripper_link1')
        assert _is_allowed(acm, 'tcp', 'Gripper_link2')

    def test_tcp_in_robot_links(self):
        """tcp resmi tip-link; ACM tablosunda mevcut olmalı."""
        assert 'tcp' in self.node.ROBOT_LINKS

    def test_attached_object_only_allows_touch_links(self):
        aco = AttachedCollisionObject()
        aco.link_name = 'tcp'
        aco.touch_links = ['tcp', 'Gripper_link1']
        aco.object.id = 'box'
        aco.object.operation = CollisionObject.ADD
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [0.05, 0.05, 0.05]
        aco.object.primitives.append(primitive)
        aco.object.primitive_poses.append(Pose())

        self.node._on_attach_request(aco)
        acm = self.node._build_allowed_collision_matrix()

        assert _is_allowed(acm, 'box', 'tcp')
        assert _is_allowed(acm, 'box', 'Gripper_link1')
        assert not _is_allowed(acm, 'box', 'Link_3')
        assert not _is_allowed(acm, 'box', 'ground_plane')
