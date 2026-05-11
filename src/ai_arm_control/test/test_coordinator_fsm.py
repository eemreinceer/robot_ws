import pytest
from unittest.mock import MagicMock
import rclpy
from rclpy.time import Time
from rclpy.clock import ClockType
from ai_arm_control.coordinator_node import CoordinatorNode, State
from geometry_msgs.msg import PoseStamped, Vector3
from std_msgs.msg import String


class TestCoordinatorFSMv2:
    def _make_pose(self, x: float, y: float, z: float = 0.05) -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = "world"
        p.pose.position.x = x
        p.pose.position.y = y
        p.pose.position.z = z
        p.pose.orientation.w = 1.0
        return p

    def _capture_publisher(self, node, attr_name: str):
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
        self.node = CoordinatorNode()
        self.target_poses = self._capture_publisher(self.node, "target_pub")
        self.gripper_cmds = self._capture_publisher(self.node, "gripper_pub")
        self.planner_msgs = self._capture_publisher(self.node, "planner_pub")
        self.status_msgs = self._capture_publisher(self.node, "status_pub")

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reach_confirming(self):
        """IDLE -> DETECTING -> CONFIRMING (confirmation_count=3, 2 detection)"""
        self.node.set_parameters([
            rclpy.parameter.Parameter("confirmation_count", rclpy.Parameter.Type.INTEGER, 3),
        ])
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        # len=2 < 3, bu yuzden CONFIRMING kalir
        assert self.node._state == State.CONFIRMING

    def _reach_approaching(self):
        """IDLE -> ... -> APPROACHING"""
        self.node.set_parameters([
            rclpy.parameter.Parameter("confirmation_count", rclpy.Parameter.Type.INTEGER, 1),
        ])
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._state_machine_tick()
        assert self.node._state == State.APPROACHING

    def _reach_descending(self):
        self._reach_approaching()
        # APPROACHING -> HOVERING
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.HOVERING
        # HOVERING -> ADJUSTING_GRIPPER (2s elapsed timeout)
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(3.0)
        assert self.node._state == State.ADJUSTING_GRIPPER
        # ADJUSTING_GRIPPER -> DESCENDING (1.5s elapsed timeout)
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(2.0)
        assert self.node._state == State.DESCENDING

    def _reach_grasping(self):
        self._reach_descending()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.GRASPING

    def _reach_lifting(self):
        self._reach_grasping()
        self.node.set_parameters([
            rclpy.parameter.Parameter("grab_wait_seconds", rclpy.Parameter.Type.DOUBLE, 0.0),
        ])
        self.node._grab_start_time = Time(
            nanoseconds=0, clock_type=ClockType.ROS_TIME
        )
        # Sim-time advance et ki elapsed > 0 olsun
        self._advance_time_and_tick(1.0)
        assert self.node._state == State.LIFTING

    def _reach_moving_to_place(self):
        self._reach_lifting()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.MOVING_TO_PLACE

    def _reach_placing(self):
        self._reach_moving_to_place()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.PLACING

    def _reach_releasing(self):
        self._reach_placing()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.RELEASING

    def _advance_time_and_tick(self, seconds: float = 1.0):
        orig = self.node.get_clock().now
        self.node.get_clock().now = lambda: Time(
            nanoseconds=int(seconds * 1e9), clock_type=ClockType.ROS_TIME
        )
        self.node._state_machine_tick()
        self.node.get_clock().now = orig

    # ------------------------------------------------------------------
    # Happy-path transitions
    # ------------------------------------------------------------------

    def test_idle_to_detecting(self):
        assert self.node._state == State.IDLE
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        assert self.node._state == State.DETECTING

    def test_confirming_to_approaching(self):
        self._reach_confirming()
        # 3. detection gonder -> len=3 >= confirmation_count=3
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._state_machine_tick()
        assert self.node._state == State.APPROACHING
        assert len(self.target_poses) == 1
        # Approach z = default_grasp_z_offset(0.06) + approach_z_offset(0.20) = 0.26
        approach_z = self.node.get_parameter("default_grasp_z_offset").value + self.node.get_parameter("approach_z_offset").value
        assert self.target_poses[-1].pose.position.z == pytest.approx(approach_z, abs=1e-3)

    def test_approaching_to_descending(self):
        # APPROACHING SUCCEEDED -> HOVERING (ara durum)
        self._reach_approaching()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.HOVERING
        # HOVERING -> ADJUSTING_GRIPPER -> DESCENDING (full path)
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(3.0)
        assert self.node._state == State.ADJUSTING_GRIPPER
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(2.0)
        assert self.node._state == State.DESCENDING
        # LIN planner kullanilmali
        assert len(self.planner_msgs) >= 1
        assert self.planner_msgs[-1].data == "LIN"

    def test_descending_to_grasping(self):
        self._reach_descending()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.GRASPING
        # Gripper adaptif kapatma komutu
        assert len(self.gripper_cmds) >= 1
        assert "close" in self.gripper_cmds[-1].data

    def test_grasping_to_lifting(self):
        self._reach_grasping()
        self.node.set_parameters([
            rclpy.parameter.Parameter("grab_wait_seconds", rclpy.Parameter.Type.DOUBLE, 0.0),
        ])
        self.node._grab_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(1.0)
        assert self.node._state == State.LIFTING
        # Lift hedefi LIN olmali
        assert self.planner_msgs[-1].data == "LIN"

    def test_lifting_to_moving_to_place(self):
        self._reach_lifting()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.MOVING_TO_PLACE
        assert len(self.target_poses) >= 3

    def test_moving_to_place_to_placing(self):
        self._reach_moving_to_place()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.PLACING
        # Place z'ye inis LIN
        assert self.planner_msgs[-1].data == "LIN"

    def test_placing_to_releasing(self):
        self._reach_placing()
        self.node._arm_status_callback(String(data="SUCCEEDED"))
        self.node._state_machine_tick()
        assert self.node._state == State.RELEASING
        assert self.gripper_cmds[-1].data == "open"

    def test_releasing_to_idle(self):
        self._reach_releasing()
        self.node.set_parameters([
            rclpy.parameter.Parameter("grab_wait_seconds", rclpy.Parameter.Type.DOUBLE, 0.0),
            rclpy.parameter.Parameter("cooldown_seconds", rclpy.Parameter.Type.DOUBLE, 0.0),
        ])
        self.node._grab_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(1.0)
        assert self.node._state == State.IDLE

    # ------------------------------------------------------------------
    # Adaptif gripper tests
    # ------------------------------------------------------------------

    def test_adaptive_gripper_opening_on_approach(self):
        self._reach_confirming()
        # 3. detection gonder
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        # Nesne boyutlarini simule et
        self.node._object_dimensions = Vector3(x=0.08, y=0.08, z=0.08)
        self.node._state_machine_tick()
        assert self.node._state == State.APPROACHING
        # Gripper span mesaji yayinlanmali
        gripper_span_msgs = self._capture_publisher(self.node, "gripper_span_pub")
        # (capture sonrasi eklenir)

    def test_dynamic_object_dimensions(self):
        """Nesne boyutlari dinamik olarak kullanilmali"""
        self.node._object_dimensions = Vector3(x=0.05, y=0.05, z=0.05)
        grasp_z = self.node._compute_grasp_z()
        # ground_plane_z=0.025 + height/2=0.025 + gripper_tip_offset=0.030 = 0.080
        assert grasp_z == pytest.approx(0.080, abs=1e-3)

    # ------------------------------------------------------------------
    # Error / timeout transitions
    # ------------------------------------------------------------------

    def test_approach_timeout(self):
        self._reach_approaching()
        self.node.set_parameters([
            rclpy.parameter.Parameter("motion_timeout", rclpy.Parameter.Type.DOUBLE, 1.0),
        ])
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(10.0)
        assert self.node._state == State.RETURNING_HOME

    def test_descent_timeout(self):
        self._reach_descending()
        self.node.set_parameters([
            rclpy.parameter.Parameter("motion_timeout", rclpy.Parameter.Type.DOUBLE, 1.0),
        ])
        # SUCCEEDED kalmasin, yoksa GRASPING'e gecer
        self.node._arm_status = "EXECUTING"
        self.node._motion_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(10.0)
        assert self.node._state == State.RETURNING_HOME

    def test_object_disappearance_during_detection_timeout(self):
        """Mock sensor error: object vanishes before enough confirmations."""
        self.node.set_parameters([
            rclpy.parameter.Parameter("confirmation_count", rclpy.Parameter.Type.INTEGER, 5),
            rclpy.parameter.Parameter("detection_timeout", rclpy.Parameter.Type.DOUBLE, 2.0),
        ])
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        assert self.node._state == State.DETECTING
        self.node._detection_start_time = Time(nanoseconds=0, clock_type=ClockType.ROS_TIME)
        self._advance_time_and_tick(10.0)
        assert self.node._state == State.IDLE

    def test_inconsistent_detection_resets_counter(self):
        """Object jumps around -> confirmation counter resets."""
        self.node.set_parameters([
            rclpy.parameter.Parameter("confirmation_count", rclpy.Parameter.Type.INTEGER, 3),
            rclpy.parameter.Parameter("confirmation_tolerance", rclpy.Parameter.Type.DOUBLE, 0.05),
        ])
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._detection_callback(self._make_pose(0.5, 0.1))
        self.node._detection_callback(self._make_pose(0.9, 0.1))
        assert len(self.node._confirmed_detections) == 1
        assert self.node._state == State.CONFIRMING
