# Copyright 2024 ai_arm_control contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Katman 1 — Birim Testleri: FK / IK Matematiği ve Gripper Hesaplama
===================================================================

Ne doğrulanır:
  - ForwardKinematics: home pozisyonu, determinizm, quaternion norm,
    SE(3) geçerliliği, son transform ile compute_pose tutarlılığı
  - InverseKinematics: roundtrip < 5 mm, çıkış sayısı (6), NaN/Inf yok,
    erişilemez hedef → büyük artık hata, 9 tohum stratejisi
  - GripperCalculator: sınır değerleri, ters dönüşüm roundtrip,
    adım monotonluğu, clamp davranışı

rclpy.init() GEREKMEZ — tüm sınıflar saf Python'dur.
Çalıştırma: colcon test --packages-select ai_arm_control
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


# ─────────────────────────────────────────────────────────────────────
# Yardımcı fonksiyonlar
# ─────────────────────────────────────────────────────────────────────

def _quat_norm(pose: Pose) -> float:
    o = pose.orientation
    return math.sqrt(o.x ** 2 + o.y ** 2 + o.z ** 2 + o.w ** 2)


def _pos_dist(p1, p2) -> float:
    return math.sqrt(
        (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
    )


# ─────────────────────────────────────────────────────────────────────
# İleri Kinematik Testleri
# ─────────────────────────────────────────────────────────────────────

class TestForwardKinematics:
    """ForwardKinematics sınıfının matematiksel doğruluğunu test eder."""

    def setup_method(self):
        self.fk = ForwardKinematics()

    def test_home_position_z_above_base(self):
        """Tüm eklemler sıfırken end-effector z > 0 olmalı (robot zeminin altında olamaz)."""
        pose = self.fk.compute_pose([0.0] * 6)
        assert pose.position.z > 0.0, (
            f"Home pozisyonu z={pose.position.z:.4f} baz üzerinde olmalı"
        )

    def test_home_position_is_finite(self):
        """Home pozisyonu sonlu sayılar içermeli (NaN / Inf yok)."""
        pose = self.fk.compute_pose([0.0] * 6)
        for attr in ('x', 'y', 'z'):
            val = getattr(pose.position, attr)
            assert math.isfinite(val), f"Home pozisyonu {attr}={val}"

    def test_output_is_deterministic(self):
        """Aynı girdi → her zaman özdeş çıktı (deterministik)."""
        joints = [0.5, -0.3, 0.2, -0.1, 0.4, -0.2]
        p1 = self.fk.compute_pose(joints)
        p2 = self.fk.compute_pose(joints)
        assert p1.position.x == p2.position.x
        assert p1.position.y == p2.position.y
        assert p1.position.z == p2.position.z

    def test_quaternion_is_unit_norm(self):
        """Yönelim quaternion'u birim uzunluğa sahip olmalı (|q| ≈ 1.0)."""
        configs = [
            [0.0] * 6,
            [0.5, -0.5, 0.5, -0.5, 0.5, -0.5],
            [math.pi / 4] * 6,
            [math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        for joints in configs:
            pose = self.fk.compute_pose(joints)
            norm = _quat_norm(pose)
            assert abs(norm - 1.0) < 1e-6, (
                f"|q|={norm:.8f}, eklemler={joints}"
            )

    def test_joint1_rotation_changes_xy_not_z(self):
        """Eklem_1 (baz rotasyonu) x/y'yi değiştirmeli, z'yi önemli ölçüde etkilememeli."""
        pose0 = self.fk.compute_pose([0.0] * 6)
        pose90 = self.fk.compute_pose([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0])
        dz = abs(pose0.position.z - pose90.position.z)
        assert dz < 0.05, f"Baz rotasyonu z'yi {dz*100:.1f}cm değiştirdi (beklenen < 5cm)"
        dist_xy = math.sqrt(
            (pose0.position.x - pose90.position.x) ** 2
            + (pose0.position.y - pose90.position.y) ** 2
        )
        assert dist_xy > 0.01, "Baz rotasyonu x/y'yi değiştirmiyor"

    def test_wrong_joint_count_raises_valueerror(self):
        """6'dan farklı eklem sayısı ValueError yükseltmeli."""
        for bad_count in [0, 5, 7, 12]:
            with pytest.raises(ValueError):
                self.fk.compute_pose([0.0] * bad_count)

    def test_compute_all_transforms_returns_six_4x4_matrices(self):
        """compute_all_transforms 6 adet 4×4 matris döndürmeli."""
        transforms = self.fk.compute_all_transforms([0.0] * 6)
        assert len(transforms) == 6
        for T in transforms:
            assert T.shape == (4, 4)

    def test_transform_matrices_are_valid_se3(self):
        """Her kümülatif transform geçerli bir SE(3) elemanı olmalı:
        R ortogonal (R @ Rᵀ ≈ I) ve det(R) ≈ +1.
        """
        joints = [0.3, -0.5, 0.7, -0.3, 0.5, -0.1]
        for i, T in enumerate(self.fk.compute_all_transforms(joints)):
            R = T[:3, :3]
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-10), (
                f"Transform {i}: R ortogonal değil"
            )
            assert abs(np.linalg.det(R) - 1.0) < 1e-10, (
                f"Transform {i}: det(R)={np.linalg.det(R):.8f}"
            )

    def test_last_transform_position_matches_compute_pose(self):
        """Son kümülatif transform pozisyonu compute_pose() ile eşleşmeli."""
        joints = [0.2, -0.3, 0.4, -0.2, 0.1, -0.5]
        T_last = self.fk.compute_all_transforms(joints)[-1]
        pose = self.fk.compute_pose(joints)
        assert abs(T_last[0, 3] - pose.position.x) < 1e-10
        assert abs(T_last[1, 3] - pose.position.y) < 1e-10
        assert abs(T_last[2, 3] - pose.position.z) < 1e-10

    def test_different_configs_give_different_poses(self):
        """Farklı eklem konfigürasyonları farklı end-effector pozisyonları üretmeli."""
        joints_a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        joints_b = [1.0, -0.5, 0.5, 0.0, 0.5, 0.0]
        pose_a = self.fk.compute_pose(joints_a)
        pose_b = self.fk.compute_pose(joints_b)
        dist = _pos_dist(pose_a.position, pose_b.position)
        assert dist > 0.01, (
            f"Farklı konfigürasyonlar aynı pozisyon üretiyor (dist={dist:.4f}m)"
        )


# ─────────────────────────────────────────────────────────────────────
# Ters Kinematik Testleri
# ─────────────────────────────────────────────────────────────────────

class TestInverseKinematics:
    """InverseKinematics sınıfının doğruluğunu ve sağlamlığını test eder."""

    def setup_method(self):
        self.fk = ForwardKinematics()
        self.ik = InverseKinematics()

    def _pose_at(self, joints):
        return self.fk.compute_pose(joints)

    def _target_from_joints(self, joints) -> Pose:
        src = self._pose_at(joints)
        t = Pose()
        t.position.x = src.position.x
        t.position.y = src.position.y
        t.position.z = src.position.z
        t.orientation = src.orientation
        return t

    def test_ik_roundtrip_within_5mm(self):
        """FK→IK→FK: erişilebilir pozisyon için hata < 5 mm olmalı."""
        source_joints = [0.3, -0.4, 0.5, -0.2, 0.3, 0.1]
        target = self._target_from_joints(source_joints)
        solution = self.ik.solve_jacobian(target, seed=source_joints)
        result = self.fk.compute_pose(solution)
        error_m = _pos_dist(result.position, target.position)
        assert error_m < 0.005, (
            f"IK roundtrip hatası {error_m * 1000:.2f}mm, eşik 5mm"
        )

    def test_ik_returns_exactly_six_joints(self):
        """IK çözümü her zaman tam olarak 6 eklem değeri içermeli."""
        t = Pose()
        t.position.x = 0.2
        t.position.y = 0.0
        t.position.z = 0.3
        t.orientation.w = 1.0
        sol = self.ik.solve_jacobian(t)
        assert len(sol) == 6, f"Beklenen 6, alınan {len(sol)}"

    def test_ik_output_is_finite(self):
        """IK çıkışı NaN veya Inf içermemeli (tekillik yakını konfigürasyonlar dahil)."""
        t = Pose()
        t.position.x = 0.1
        t.position.y = 0.0
        t.position.z = 0.5
        t.orientation.w = 1.0
        for j, val in enumerate(self.ik.solve_jacobian(t)):
            assert math.isfinite(val), f"Eklem {j} = {val} (NaN/Inf)"

    def test_ik_out_of_reach_does_not_raise(self):
        """5m uzaktaki hedef istisna/çökme üretmemeli."""
        t = Pose()
        t.position.x = 5.0
        t.position.y = 0.0
        t.position.z = 5.0
        t.orientation.w = 1.0
        sol = self.ik.solve_jacobian(t)
        assert len(sol) == 6
        for val in sol:
            assert math.isfinite(val)

    def test_ik_out_of_reach_has_large_residual(self):
        """Erişilemez hedefe IK çözümü > 100mm artık hata içermeli."""
        t = Pose()
        t.position.x = 5.0
        t.position.y = 3.0
        t.position.z = 5.0
        t.orientation.w = 1.0
        sol = self.ik.solve_jacobian(t, max_iterations=50)
        result = self.fk.compute_pose(sol)
        error_m = _pos_dist(result.position, t.position)
        assert error_m > 0.1, (
            f"Erişilemez hedef için büyük artık beklendi, alınan {error_m * 1000:.1f}mm"
        )

    def test_ik_nine_retry_seeds_all_finite(self):
        """arm_controller'ın kullandığı 9 tohum stratejisi sonlu değer üretmeli."""
        t = Pose()
        t.position.x = 0.25
        t.position.y = 0.10
        t.position.z = 0.20
        t.orientation.w = 1.0
        seeds = [
            [0.0, -0.5, 0.5, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, -0.5, 0.5, 0.0, 0.0, 0.0],
            [-0.5, -0.5, 0.5, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.5, 0.0],
            [1.0, -0.5, 0.5, 0.0, 0.5, 0.0],
            [-1.0, -0.5, 0.5, 0.0, 0.5, 0.0],
            [0.0, -0.5, 0.5, 1.0, 0.5, 0.0],
            [0.0, -0.5, 0.5, -1.0, 0.5, 0.0],
        ]
        for i, seed in enumerate(seeds):
            sol = self.ik.solve_jacobian(t, seed=seed)
            for j, val in enumerate(sol):
                assert math.isfinite(val), (
                    f"Tohum {i}, eklem {j} = {val} (NaN/Inf)"
                )

    def test_get_ik_solution_matches_solve_jacobian(self):
        """get_ik_solution() ve solve_jacobian() aynı sonucu döndürmeli."""
        t = Pose()
        t.position.x = 0.20
        t.position.y = 0.05
        t.position.z = 0.25
        t.orientation.w = 1.0
        seed = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]
        sol1 = self.ik.solve_jacobian(t, seed=seed)
        sol2 = self.ik.get_ik_solution(t, seed=seed)
        for j1, j2 in zip(sol1, sol2):
            assert abs(j1 - j2) < 1e-10

    @pytest.mark.parametrize("joints", [
        [3.14, 0.0, 0.0, 0.0, 0.0, 0.0],    # Eklem_1 üst sınır
        [-3.14, 0.0, 0.0, 0.0, 0.0, 0.0],   # Eklem_1 alt sınır
        [0.0, 3.14, 0.0, 0.0, 0.0, 0.0],    # Eklem_2 üst sınır
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.14],    # Eklem_6 üst sınır
    ])
    def test_ik_at_joint_boundary_does_not_crash(self, joints):
        """Eklem sınır değerlerinde FK→IK akışı çökmemeli."""
        target = self._target_from_joints(joints)
        sol = self.ik.solve_jacobian(target, seed=joints)
        assert len(sol) == 6
        for val in sol:
            assert math.isfinite(val)


# ─────────────────────────────────────────────────────────────────────
# Gripper Hesaplama Testleri (Sınır Değerler)
# ─────────────────────────────────────────────────────────────────────

class TestGripperCalculatorBoundaries:
    """gripper_calculator modülünün sınır değer davranışını test eder."""

    def test_span_closed_yields_theta_closed(self):
        """SPAN_CLOSED girişi tam olarak THETA_CLOSED döndürmeli."""
        assert abs(span_to_joint_angle(_GRIPPER_SPAN_CLOSED) - _THETA_CLOSED) < 1e-6

    def test_span_open_yields_theta_open(self):
        """SPAN_OPEN girişi tam olarak THETA_OPEN döndürmeli."""
        assert abs(span_to_joint_angle(_GRIPPER_SPAN_OPEN) - _THETA_OPEN) < 1e-6

    def test_span_below_min_clamps_to_closed(self):
        """SPAN_CLOSED altındaki değer THETA_CLOSED'a clamp edilmeli."""
        theta = span_to_joint_angle(-0.5)
        assert theta == pytest.approx(_THETA_CLOSED, abs=1e-6)

    def test_span_above_max_clamps_to_open(self):
        """SPAN_OPEN üzerindeki değer THETA_OPEN'a clamp edilmeli."""
        theta = span_to_joint_angle(1.0)
        assert theta == pytest.approx(_THETA_OPEN, abs=1e-6)

    @pytest.mark.parametrize("span", [0.038, 0.050, 0.065, 0.080, 0.095])
    def test_span_angle_span_roundtrip(self, span):
        """span → angle → span roundtrip < 10 µm hata içermeli."""
        theta = span_to_joint_angle(span)
        recovered = joint_angle_to_span(theta)
        assert abs(recovered - span) < 1e-5, (
            f"Roundtrip hatası: span={span}, alınan={recovered}"
        )

    @pytest.mark.parametrize("theta", [-0.6981, -0.5, -0.3, 0.0, 0.0873])
    def test_angle_span_angle_roundtrip(self, theta):
        """angle → span → angle roundtrip < 10 µrad hata içermeli."""
        theta_clamped = max(_THETA_OPEN, min(_THETA_CLOSED, theta))
        span = joint_angle_to_span(theta_clamped)
        recovered = span_to_joint_angle(span)
        assert abs(recovered - theta_clamped) < 1e-5, (
            f"Roundtrip hatası: theta={theta_clamped:.4f}, alınan={recovered:.4f}"
        )

    def test_object_width_uses_safety_margin(self):
        """object_width_to_gripper_angle emniyet payını (margin) eklemiş olmalı."""
        width, margin = 0.05, 0.005
        expected = span_to_joint_angle(width + margin)
        actual = object_width_to_gripper_angle(width, safety_margin_m=margin)
        assert abs(actual - expected) < 1e-10

    def test_compute_gripper_steps_count(self):
        """compute_gripper_steps num_steps adet değer döndürmeli."""
        steps = compute_gripper_steps(0.0, _THETA_OPEN, num_steps=5)
        assert len(steps) == 5

    def test_compute_gripper_steps_monotonic_closing(self):
        """Açık→kapalı adımları monoton olarak artmalı (daha fazla kapalı)."""
        steps = compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=5)
        for i in range(len(steps) - 1):
            assert steps[i] < steps[i + 1], (
                f"Adım {i}={steps[i]:.4f} ≥ adım {i+1}={steps[i+1]:.4f}"
            )

    def test_compute_gripper_steps_clamps_to_limits(self):
        """Sınır dışı giriş olsa bile tüm adımlar [THETA_OPEN, THETA_CLOSED] içinde kalmalı."""
        steps = compute_gripper_steps(-2.0, 2.0, num_steps=10)
        for step in steps:
            assert _THETA_OPEN <= step <= _THETA_CLOSED, (
                f"Adım {step:.4f} geçerli aralık dışında"
            )

    def test_zero_steps_returns_empty_list(self):
        """num_steps=0 boş liste döndürmeli."""
        steps = compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=0)
        assert steps == []

    def test_single_step_reaches_target(self):
        """num_steps=1 ile tek adım tam olarak hedef açıya gitmiş olmalı."""
        steps = compute_gripper_steps(_THETA_OPEN, _THETA_CLOSED, num_steps=1)
        assert len(steps) == 1
        assert steps[0] == pytest.approx(_THETA_CLOSED, abs=1e-6)
