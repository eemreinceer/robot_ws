import pytest

from ai_arm_control.gripper_calculator import span_to_joint_angle
from ai_arm_control.gripper_fk import GripperFK
from ai_arm_control.gripper_ik import GripperIK
from ai_arm_control.grasp_validation import (
    BOX_SIZE_M,
    compute_contact_z_offset,
    compute_red_box_grasp_report,
    load_gripper_joint_geometry,
    workspace_sample_points,
)


def test_gripper_joint_geometry_matches_urdf_limits_and_axes():
    joints = load_gripper_joint_geometry()

    assert joints["Gripper_joint1"].axis.tolist() == pytest.approx([0.0, 0.0, -1.0])
    assert joints["Gripper_joint2"].axis.tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert joints["Gripper_joint1"].lower == pytest.approx(-0.6981, abs=1e-4)
    assert joints["Gripper_joint1"].upper == pytest.approx(0.0873, abs=1e-4)
    assert joints["Gripper_joint2"].lower == pytest.approx(-0.6981, abs=1e-4)
    assert joints["Gripper_joint2"].upper == pytest.approx(0.0873, abs=1e-4)


def test_red_box_grasp_math_is_numerically_proven_from_meshes():
    report = compute_red_box_grasp_report()

    assert report.box_size_m == pytest.approx(0.05, abs=1e-9)
    assert report.open_span_m == pytest.approx(0.055, abs=1e-9)
    assert report.grasp_span_m == pytest.approx(0.048, abs=1e-9)
    assert report.recovered_grasp_span_m == pytest.approx(report.grasp_span_m, abs=1e-6)

    measured_offset = compute_contact_z_offset(BOX_SIZE_M, report.grasp_span_m)
    assert report.gripper_tip_offset_m == pytest.approx(measured_offset, abs=1e-9)
    assert report.gripper_tip_offset_m == pytest.approx(0.132, abs=0.002)
    assert report.grasp_z_m == pytest.approx(0.182, abs=0.002)
    assert report.hover_z_m == pytest.approx(report.grasp_z_m + 0.20, abs=1e-9)
    assert report.lift_z_m == pytest.approx(report.hover_z_m, abs=1e-9)


def test_workspace_samples_match_vision_bounds():
    samples = workspace_sample_points()

    assert len(samples) >= 7
    for x, y, z in samples:
        assert 0.10 <= x <= 0.35
        assert abs(y) <= 0.20
        assert z == pytest.approx(0.05, abs=1e-9)


def test_gripper_ik_wrapper_uses_canonical_calculator():
    gik = GripperIK()

    for span in [0.038, 0.048, 0.055, 0.095]:
        assert gik.span_to_joint_angle(span) == pytest.approx(
            span_to_joint_angle(span), abs=1e-12
        )


def test_gripper_fk_contact_points_match_mesh_gap():
    gfk = GripperFK()
    theta = span_to_joint_angle(0.048)
    p1, p2 = gfk.compute_contact_points_link6([theta, theta], target_span=0.05)

    gap = p1[1] - p2[1]
    contact_z = (p1[2] + p2[2]) / 2.0

    assert gap == pytest.approx(0.05, abs=0.001)
    assert contact_z == pytest.approx(0.132, abs=0.002)
