"""
Unit tests: FK / IK maths and gripper calculation
==================================================

Validates:
  ForwardKinematics  — home pose, determinism, quaternion norm, SE(3) validity,
                       transform-to-pose consistency, joint_1 rotation semantics
  InverseKinematics  — FK→IK→FK roundtrip < 5 mm, output shape, NaN/Inf guard,
                       unreachable target behaviour, multi-seed robustness,
                       6-DOF orientation roundtrip
  GripperCalculator  — boundary values, roundtrip accuracy, monotonicity, clamp

rclpy.init() is NOT required — all classes are pure Python.
Run: colcon test --packages-select ai_arm_control
"""

import math
import pytest
import numpy as np

from geometry_msgs.msg import Pose

from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.inverse_kinematics import InverseKinematics
from ai_arm_control.gripper_calculator import (
    span_to_joint_angle,
    joint_angle_to_span,
    object_width_to_gripper_angle,
    compute_gripper_steps,
    _GRIPPER_SPAN_CLOSED,
    _GRIPPER_SPAN_OPEN,
    _THETA_CLOSED,
    _THETA_OPEN,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _quat_norm(pose: Pose) -> float:
    o = pose.orientation
    return math.sqrt(o.x**2 + o.y**2 + o.z**2 + o.w**2)


def _pos_dist(p1, p2) -> float:
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)


# ──────────────────────────────────────────────────────────────────────────────
# Forward Kinematics
# ──────────────────────────────────────────────────────────────────────────────

class TestForwardKinematics:

    def setup_method(self):
        self.fk = ForwardKinematics()

    def test_home_position_z_above_base(self):
        pose = self.fk.compute_pose([0.0] * 6)
        assert pose.position.z > 0.0, (
            f"Home z={pose.position.z:.4f} must be above the base"
        )

    def test_home_position_is_finite(self):
        pose = self.fk.compute_pose([0.0] * 6)
        for attr in ('x', 'y', 'z'):
            val = getattr(pose.position, attr)
            assert math.isfinite(val), f"Home position {attr}={val}"

    def test_output_is_deterministic(self):
        joints = [0.5, -0.3, 0.2, -0.1, 0.4, -0.2]
        p1 = self.fk.compute_pose(joints)
        p2 = self.fk.compute_pose(joints)
        assert p1.position.x == p2.position.x
        assert p1.position.y == p2.position.y
        assert p1.position.z == p2.position.z

    def test_quaternion_is_unit_norm(self):
        configs = [
            [0.0] * 6,
            [0.5, -0.5,  0.5, -0.5,  0.5, -0.5],
            [math.pi / 4] * 6,
            [math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        for joints in configs:
            pose = self.fk.compute_pose(joints)
            norm = _quat_norm(pose)
            assert abs(norm - 1.0) < 1e-6, f"|q|={norm:.8f} for joints={joints}"

    def test_joint1_rotation_changes_xy_not_z(self):
        pose0   = self.fk.compute_pose([0.0] * 6)
        pose90  = self.fk.compute_pose([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0])
        dz      = abs(pose0.position.z - pose90.position.z)
        dist_xy = math.sqrt(
            (pose0.position.x - pose90.position.x)**2
            + (pose0.position.y - pose90.position.y)**2
        )
        assert dz      < 0.05, f"Joint_1 rotation changed z by {dz*100:.1f} cm"
        assert dist_xy > 0.01, "Joint_1 rotation did not change x/y"

    def test_wrong_joint_count_raises_valueerror(self):
        for bad in [0, 5, 7, 12]:
            with pytest.raises(ValueError):
                self.fk.compute_pose([0.0] * bad)

    def test_compute_all_transforms_returns_seven_4x4_matrices(self):
        # compute_all_transforms 6 link + 1 TCP frame döndürür (toplam 7).
        transforms = self.fk.compute_all_transforms([0.0] * 6)
        assert len(transforms) == 7
        for T in transforms:
            assert T.shape == (4, 4)

    def test_transform_matrices_are_valid_se3(self):
        joints = [0.3, -0.5, 0.7, -0.3, 0.5, -0.1]
        for i, T in enumerate(self.fk.compute_all_transforms(joints)):
            R = T[:3, :3]
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-10), (
                f"Transform {i}: R not orthogonal"
            )
            assert abs(np.linalg.det(R) - 1.0) < 1e-10, (
                f"Transform {i}: det(R)={np.linalg.det(R):.8f}"
            )

    def test_last_transform_position_matches_compute_pose(self):
        joints  = [0.2, -0.3, 0.4, -0.2, 0.1, -0.5]
        T_last  = self.fk.compute_all_transforms(joints)[-1]
        pose    = self.fk.compute_pose(joints)
        assert abs(T_last[0, 3] - pose.position.x) < 1e-10
        assert abs(T_last[1, 3] - pose.position.y) < 1e-10
        assert abs(T_last[2, 3] - pose.position.z) < 1e-10

    def test_different_configs_give_different_poses(self):
        pose_a = self.fk.compute_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        pose_b = self.fk.compute_pose([1.0, -0.5, 0.5, 0.0, 0.5, 0.0])
        assert _pos_dist(pose_a.position, pose_b.position) > 0.01


# ──────────────────────────────────────────────────────────────────────────────
# Inverse Kinematics
# ──────────────────────────────────────────────────────────────────────────────

class TestInverseKinematics:

    def setup_method(self):
        self.fk = ForwardKinematics()
        self.ik = InverseKinematics()

    def _target_from_joints(self, joints) -> Pose:
        src = self.fk.compute_pose(joints)
        t = Pose()
        t.position.x   = src.position.x
        t.position.y   = src.position.y
        t.position.z   = src.position.z
        t.orientation  = src.orientation
        return t

    def test_ik_roundtrip_within_5mm(self):
        source_joints = [0.3, -0.4, 0.5, -0.2, 0.3, 0.1]
        target        = self._target_from_joints(source_joints)
        solution      = self.ik.solve_jacobian(target, seed=source_joints)
        result        = self.fk.compute_pose(solution)
        error_m       = _pos_dist(result.position, target.position)
        assert error_m < 0.005, f"IK roundtrip error {error_m*1000:.2f} mm, threshold 5 mm"

    def test_ik_6dof_orientation_roundtrip(self):
        """FK→IK→FK orientation error < 5° for a reachable pose."""
        source_joints = [0.5, -0.3, 0.4, 0.2, -0.2, 0.3]
        target        = self._target_from_joints(source_joints)
        solution      = self.ik.solve_jacobian(target, seed=source_joints,
                                                max_iterations=200)
        result        = self.fk.compute_pose(solution)
        # Quaternion dot product → angle between orientations
        q_t = target.orientation
        q_r = result.orientation
        dot = abs(q_t.x*q_r.x + q_t.y*q_r.y + q_t.z*q_r.z + q_t.w*q_r.w)
        dot = min(1.0, dot)
        angle_deg = math.degrees(2 * math.acos(dot))
        assert angle_deg < 5.0, f"Orientation error {angle_deg:.2f}° > 5°"

    def test_ik_returns_exactly_six_joints(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 0.2, 0.0, 0.3
        t.orientation.w = 1.0
        assert len(self.ik.solve_jacobian(t)) == 6

    def test_ik_output_is_finite(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 0.1, 0.0, 0.5
        t.orientation.w = 1.0
        for j, val in enumerate(self.ik.solve_jacobian(t)):
            assert math.isfinite(val), f"Joint {j} = {val}"

    def test_ik_out_of_reach_does_not_raise(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 5.0, 0.0, 5.0
        t.orientation.w = 1.0
        sol = self.ik.solve_jacobian(t)
        assert len(sol) == 6
        for val in sol:
            assert math.isfinite(val)

    def test_ik_out_of_reach_has_large_residual(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 5.0, 3.0, 5.0
        t.orientation.w = 1.0
        sol    = self.ik.solve_jacobian(t, max_iterations=50)
        result = self.fk.compute_pose(sol)
        assert _pos_dist(result.position, t.position) > 0.1

    def test_ik_nine_retry_seeds_all_finite(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 0.25, 0.10, 0.20
        t.orientation.w = 1.0
        seeds = [
            [ 0.0, -0.5,  0.5,  0.0,  0.5,  0.0],
            [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
            [ 0.5, -0.5,  0.5,  0.0,  0.0,  0.0],
            [-0.5, -0.5,  0.5,  0.0,  0.0,  0.0],
            [ 0.0, -1.0,  1.0,  0.0,  0.5,  0.0],
            [ 1.0, -0.5,  0.5,  0.0,  0.5,  0.0],
            [-1.0, -0.5,  0.5,  0.0,  0.5,  0.0],
            [ 0.0, -0.5,  0.5,  1.0,  0.5,  0.0],
            [ 0.0, -0.5,  0.5, -1.0,  0.5,  0.0],
        ]
        for i, seed in enumerate(seeds):
            for j, val in enumerate(self.ik.solve_jacobian(t, seed=seed)):
                assert math.isfinite(val), f"Seed {i}, joint {j} = {val}"

    def test_get_ik_solution_matches_solve_jacobian(self):
        t = Pose()
        t.position.x, t.position.y, t.position.z = 0.20, 0.05, 0.25
        t.orientation.w = 1.0
        seed = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]
        sol1 = self.ik.solve_jacobian(t, seed=seed)
        sol2 = self.ik.get_ik_solution(t, seed=seed)
        for v1, v2 in zip(sol1, sol2):
            assert abs(v1 - v2) < 1e-10

    @pytest.mark.parametrize("joints", [
        [ 3.14, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-3.14, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0,  3.14, 0.0, 0.0, 0.0, 0.0],
        [0.0,  0.0,  0.0, 0.0, 0.0, 3.14],
    ])
    def test_ik_at_joint_boundary_does_not_crash(self, joints):
        target = self._target_from_joints(joints)
        sol    = self.ik.solve_jacobian(target, seed=joints)
        assert len(sol) == 6
        for val in sol:
            assert math.isfinite(val)


# ──────────────────────────────────────────────────────────────────────────────
# Gripper Calculator
# ──────────────────────────────────────────────────────────────────────────────

class TestGripperCalculatorBoundaries:

    def test_span_closed_yields_theta_closed(self):
        assert abs(span_to_joint_angle(_GRIPPER_SPAN_CLOSED) - _THETA_CLOSED) < 1e-6

    def test_span_open_yields_theta_open(self):
        assert abs(span_to_joint_angle(_GRIPPER_SPAN_OPEN) - _THETA_OPEN) < 1e-6

    def test_span_below_min_clamps_to_closed(self):
        assert span_to_joint_angle(-0.5) == pytest.approx(_THETA_CLOSED, abs=1e-6)

    def test_span_above_max_clamps_to_open(self):
        assert span_to_joint_angle(1.0) == pytest.approx(_THETA_OPEN, abs=1e-6)

    @pytest.mark.parametrize("span", [0.038, 0.050, 0.065, 0.080, 0.095])
    def test_span_angle_span_roundtrip(self, span):
        theta     = span_to_joint_angle(span)
        recovered = joint_angle_to_span(theta)
        assert abs(recovered - span) < 1e-5, (
            f"Roundtrip error: span={span}, got={recovered}"
        )

    @pytest.mark.parametrize("theta", [-0.6981, -0.5, -0.3, 0.0, 0.0873])
    def test_angle_span_angle_roundtrip(self, theta):
        theta_c   = max(_THETA_OPEN, min(_THETA_CLOSED, theta))
        span      = joint_angle_to_span(theta_c)
        recovered = span_to_joint_angle(span)
        assert abs(recovered - theta_c) < 1e-5, (
            f"Roundtrip error: theta={theta_c:.4f}, got={recovered:.4f}"
        )

    def test_object_width_uses_safety_margin(self):
        width, margin = 0.05, 0.005
        expected = span_to_joint_angle(width + margin)
        actual   = object_width_to_gripper_angle(width, safety_margin_m=margin)
        assert abs(actual - expected) < 1e-10

    def test_compute_gripper_steps_count(self):
        steps = compute_gripper_steps(0.0, _THETA_OPEN, num_steps=5)
        assert len(steps) == 5

    def test_compute_gripper_steps_monotonic_closing(self):
        steps = compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=5)
        for i in range(len(steps) - 1):
            assert steps[i] < steps[i + 1], (
                f"Step {i}={steps[i]:.4f} ≥ step {i+1}={steps[i+1]:.4f}"
            )

    def test_compute_gripper_steps_clamps_to_limits(self):
        steps = compute_gripper_steps(-2.0, 2.0, num_steps=10)
        for step in steps:
            assert _THETA_OPEN <= step <= _THETA_CLOSED, (
                f"Step {step:.4f} outside valid range"
            )

    def test_zero_steps_returns_empty_list(self):
        assert compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=0) == []

    def test_single_step_reaches_target(self):
        steps = compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=1)
        assert len(steps) == 1
        assert steps[0] == pytest.approx(_THETA_CLOSED, abs=1e-6)
