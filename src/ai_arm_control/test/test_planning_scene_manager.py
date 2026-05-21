import rclpy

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

    def test_ground_plane_allowed_for_every_robot_link(self):
        acm = self.node._build_allowed_collision_matrix()

        for link in self.node.ROBOT_LINKS:
            assert _is_allowed(acm, link, 'ground_plane')
            assert _is_allowed(acm, 'ground_plane', link)

    def test_unlisted_robot_pairs_remain_checked(self):
        acm = self.node._build_allowed_collision_matrix()

        assert not _is_allowed(acm, 'base_link', 'Link_3')
