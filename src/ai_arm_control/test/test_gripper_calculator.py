import pytest
from ai_arm_control.gripper_calculator import (
    span_to_joint_angle,
    joint_angle_to_span,
    object_width_to_gripper_angle,
    compute_gripper_steps,
)


class TestSpanToJointAngle:
    def test_closed_position(self):
        """Tam kapali: span = 0.038m -> theta ≈ 0.0873 rad"""
        theta = span_to_joint_angle(0.038)
        assert theta == pytest.approx(0.0873, abs=1e-3)

    def test_open_position(self):
        """Tam acik: span = 0.095m -> theta ≈ -0.6981 rad"""
        theta = span_to_joint_angle(0.095)
        assert theta == pytest.approx(-0.6981, abs=1e-3)

    def test_mid_position(self):
        """Orta aciklik: span = 0.0665m -> ~ -0.305 rad"""
        theta = span_to_joint_angle(0.0665)
        assert -0.6981 < theta < 0.0873

    def test_clamp_too_large(self):
        """11cm (limit asimi) -> max acik -0.6981"""
        theta = span_to_joint_angle(0.11)
        assert theta == pytest.approx(-0.6981, abs=1e-3)

    def test_clamp_too_small(self):
        """1cm (limit alti) -> min kapali 0.0873"""
        theta = span_to_joint_angle(0.01)
        assert theta == pytest.approx(0.0873, abs=1e-3)


class TestObjectWidthToGripperAngle:
    def test_5cm_box(self):
        """5cm kutu + 5mm pay = 5.5cm span"""
        theta = object_width_to_gripper_angle(0.05, safety_margin_m=0.005)
        assert -0.6981 < theta < 0.0873
        # 5.5cm, kapali (3.8cm) ile acik (9.5cm) arasinda
        assert theta < 0.0  # negatif = acik pozisyon

    def test_8cm_box(self):
        """8cm kutu + 5mm pay = 8.5cm span"""
        theta = object_width_to_gripper_angle(0.08, safety_margin_m=0.005)
        assert -0.6981 < theta < 0.0873
        assert theta < 0.0

    def test_3cm_cylinder(self):
        """3cm silindir + 5mm pay = 3.5cm span (minimum span altinda -> clamp)"""
        theta = object_width_to_gripper_angle(0.03, safety_margin_m=0.005)
        # 3.5cm < minimum kapali span (3.8cm), bu yuzden clamp edilir
        assert theta == pytest.approx(0.0873, abs=1e-3)

    def test_zero_safety_margin(self):
        """0 pay"""
        theta = object_width_to_gripper_angle(0.05, safety_margin_m=0.0)
        assert -0.6981 < theta < 0.0873

    def test_negative_width_raises_nothing(self):
        """Negatif genislik clamp edilir"""
        theta = object_width_to_gripper_angle(-0.01)
        assert theta == pytest.approx(0.0873, abs=1e-3)


class TestJointAngleToSpan:
    def test_round_trip(self):
        """span -> theta -> span dogrulugu"""
        original_span = 0.06
        theta = span_to_joint_angle(original_span)
        recovered_span = joint_angle_to_span(theta)
        assert recovered_span == pytest.approx(original_span, abs=1e-3)

    def test_open_angle(self):
        span = joint_angle_to_span(-0.6981)
        assert span == pytest.approx(0.095, abs=1e-3)

    def test_closed_angle(self):
        span = joint_angle_to_span(0.0873)
        assert span == pytest.approx(0.038, abs=1e-3)


class TestComputeGripperSteps:
    def test_five_steps(self):
        steps = compute_gripper_steps(-0.6981, 0.0873, num_steps=5)
        assert len(steps) == 5
        assert steps[0] > -0.6981
        assert steps[-1] == pytest.approx(0.0873, abs=1e-6)

    def test_monotonically_increasing(self):
        steps = compute_gripper_steps(-0.6981, 0.0873, num_steps=10)
        for i in range(len(steps) - 1):
            assert steps[i] <= steps[i + 1]

    def test_already_at_target(self):
        steps = compute_gripper_steps(0.0873, 0.0873, num_steps=5)
        assert all(s == pytest.approx(0.0873, abs=1e-6) for s in steps)
