import pytest
from unittest.mock import MagicMock
import rclpy
from ai_arm_control.arm_controller import ArmController, ArmState
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class TestGripperCommand:
    def _capture_publisher(self, node, attr_name):
        pub = getattr(node, attr_name)
        msgs = []
        orig = pub.publish

        def stub(msg):
            msgs.append(msg)
            orig(msg)

        pub.publish = stub
        return msgs

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_close_command_positions(self):
        msgs = self._capture_publisher(self.node, "_gripper_pub")
        self.node._gripper_command_callback(String(data="close"))

        assert len(msgs) == 1
        assert msgs[0].joint_names == ["Gripper_joint1", "Gripper_joint2"]
        assert msgs[0].points[0].positions == pytest.approx(
            [0.0873, 0.0873], abs=1e-4
        )
        assert msgs[0].points[0].time_from_start.sec == 1

    def test_open_command_positions(self):
        msgs = self._capture_publisher(self.node, "_gripper_pub")
        self.node._gripper_command_callback(String(data="open"))

        assert len(msgs) == 1
        assert msgs[0].points[0].positions == pytest.approx(
            [-0.6981, -0.6981], abs=1e-4
        )
        assert msgs[0].points[0].time_from_start.sec == 1

    def test_unknown_command_ignored(self):
        msgs = self._capture_publisher(self.node, "_gripper_pub")
        self.node._gripper_command_callback(String(data="dance"))

        # "dance" falls to the else branch -> treated as open
        assert len(msgs) == 1
        assert msgs[0].points[0].positions == pytest.approx(
            [-0.6981, -0.6981], abs=1e-4
        )


class TestIKResultHandling:
    def _capture_status(self, node):
        msgs = []
        orig = node._status_pub.publish

        def stub(msg):
            msgs.append(msg)
            orig(msg)

        node._status_pub.publish = stub
        return msgs

    def _make_ik_future(self, joint_positions, error_val=MoveItErrorCodes.SUCCESS):
        future = MagicMock()
        response = MagicMock()
        response.error_code.val = error_val
        js = JointState()
        js.name = ["Joint_1", "Joint_2", "Joint_3", "Joint_4", "Joint_5", "Joint_6"]
        js.position = joint_positions
        response.solution.joint_state = js
        future.result.return_value = response
        return future

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_ik_failure_sets_aborted(self):
        statuses = self._capture_status(self.node)
        self.node._state = ArmState.PLANNING
        # Retry sayacini max'a set et ki retry dongusune girmesin
        self.node._ik_retry_count = self.node._ik_max_retries
        self.node._ik_target_pose = MagicMock()

        future = self._make_ik_future([0.0] * 6, error_val=MoveItErrorCodes.FAILURE)
        self.node._on_ik_result(future)

        assert self.node._state == ArmState.ABORTED
        assert statuses[-1].data == ArmState.ABORTED

    def test_ik_success_triggers_send_joint_goal(self):
        called_positions = []
        self.node._send_joint_goal = lambda positions: called_positions.append(positions)
        # Prevent real call_async if FK validation unexpectedly triggers a retry
        self.node._try_ik = MagicMock()
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = 0

        # FK([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) = (-0.1451, -0.2896, 0.2957)
        # Provide matching target so FK error < 5cm and no retry is triggered
        target = PoseStamped()
        target.pose.position.x = -0.1451
        target.pose.position.y = -0.2896
        target.pose.position.z = 0.2957
        self.node._ik_target_pose = target

        future = self._make_ik_future([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.node._on_ik_result(future)

        assert len(called_positions) == 1
        assert called_positions[0] == pytest.approx(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], abs=1e-6
        )

    def test_ik_missing_joint_sets_aborted(self):
        statuses = self._capture_status(self.node)
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = 0
        self.node._ik_target_pose = MagicMock()

        future = MagicMock()
        response = MagicMock()
        response.error_code.val = MoveItErrorCodes.SUCCESS
        js = JointState()
        js.name = ["Joint_1", "Joint_2", "Joint_3"]  # missing joints
        js.position = [0.1, 0.2, 0.3]
        response.solution.joint_state = js
        future.result.return_value = response

        self.node._on_ik_result(future)

        assert self.node._state == ArmState.ABORTED
        assert statuses[-1].data == ArmState.ABORTED


class TestSendJointGoal:
    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_goal_constraints_match_ik_result(self):
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        self.node._send_joint_goal([0.0, -0.5, 1.0, -1.0, 0.5, 3.0])

        args = self.node._action_client.send_goal_async.call_args[0]
        goal = args[0]
        assert goal.request.group_name == "arm"
        assert goal.request.num_planning_attempts == 10
        constraints = goal.request.goal_constraints[0].joint_constraints
        assert len(constraints) == 6
        assert constraints[0].joint_name == "Joint_1"
        assert constraints[0].position == pytest.approx(0.0, abs=1e-6)
        assert constraints[0].tolerance_above == pytest.approx(0.01, abs=1e-6)
        assert constraints[0].tolerance_below == pytest.approx(0.01, abs=1e-6)
        assert constraints[5].joint_name == "Joint_6"
        assert constraints[5].position == pytest.approx(3.0, abs=1e-6)

    def test_action_server_unavailable_sets_error(self):
        statuses = []
        orig = self.node._status_pub.publish

        def stub(msg):
            statuses.append(msg)
            orig(msg)

        self.node._status_pub.publish = stub
        self.node._action_client.wait_for_server = MagicMock(return_value=False)

        self.node._send_joint_goal([0.0] * 6)

        assert self.node._state == ArmState.ERROR
        assert statuses[-1].data == ArmState.ERROR


class TestBoundaryJointValues:
    """Verify that extreme IK solutions are forwarded correctly to the action goal."""

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_max_joint_limits_propagated(self):
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        # Joint_1 upper limit = 3.14, Joint_2 upper = 1.57, etc.
        boundary_positions = [3.14, 1.57, 1.57, 3.14, 1.57, 3.14]
        self.node._send_joint_goal(boundary_positions)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        constraints = goal.request.goal_constraints[0].joint_constraints
        for i, expected in enumerate(boundary_positions):
            assert constraints[i].position == pytest.approx(expected, abs=1e-4)

    def test_min_joint_limits_propagated(self):
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        boundary_positions = [-3.14, -1.57, -1.57, -3.14, -1.57, -3.14]
        self.node._send_joint_goal(boundary_positions)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        constraints = goal.request.goal_constraints[0].joint_constraints
        for i, expected in enumerate(boundary_positions):
            assert constraints[i].position == pytest.approx(expected, abs=1e-4)


class TestPilzPlannerSelection:
    """Verify Pilz Cartesian LIN/PTP pipeline is correctly set in MoveGroup goal."""

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_pilz_pipeline_id_set(self):
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        self.node._send_joint_goal([0.0] * 6)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        assert goal.request.pipeline_id == "pilz_industrial_motion_planner"

    def test_ptp_planner_selected(self):
        self.node._planner_type = "PTP"
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        self.node._send_joint_goal([0.0] * 6)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        assert goal.request.planner_id == "PTP"

    def test_lin_planner_selected(self):
        self.node._planner_type = "LIN"
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        self.node._send_joint_goal([0.0] * 6)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        assert goal.request.planner_id == "LIN"

    def test_velocity_scaling_lowered(self):
        self.node._action_client.wait_for_server = MagicMock(return_value=True)
        self.node._action_client.send_goal_async = MagicMock(return_value=MagicMock())

        self.node._send_joint_goal([0.0] * 6)

        goal = self.node._action_client.send_goal_async.call_args[0][0]
        assert goal.request.max_velocity_scaling_factor == pytest.approx(0.3, abs=1e-6)
        assert goal.request.max_acceleration_scaling_factor == pytest.approx(0.3, abs=1e-6)


class TestAdaptiveGripperCommands:
    """Verify adaptive gripper width commands are correctly handled."""

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()
        self.gripper_trajs = self._capture_publisher(self.node, "_gripper_pub")

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def _capture_publisher(self, node, attr_name):
        pub = getattr(node, attr_name)
        msgs = []
        orig = pub.publish

        def stub(msg):
            msgs.append(msg)
            orig(msg)

        pub.publish = stub
        return msgs

    def test_open_span_command_sets_correct_angle(self):
        self.node._target_span = 0.055  # 5cm nesne + 5mm pay
        self.node._gripper_command_callback(String(data="open_span"))

        assert len(self.gripper_trajs) == 1
        pos = self.gripper_trajs[0].points[0].positions
        assert len(pos) == 2
        assert pos[0] == pos[1]  # Simetrik
        assert pos[0] < 0.0
        assert pos[0] >= -0.6981

    def test_close_steps_command_sets_target_angle(self):
        self.node._target_span = 0.055
        self.node._gripper_command_callback(String(data="close_steps"))

        assert len(self.gripper_trajs) == 1
        pos = self.gripper_trajs[0].points[0].positions
        assert pos[0] < 0.0873
        assert pos[0] > -0.6981
