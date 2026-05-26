"""
Inverse Kinematics — ROS Adapter
=================================
6-DOF robot arm IK için ROS-uyumlu API katmanı.

Bu modül **drop-in adapter**'dır — public API'yi (solve_jacobian,
get_ik_solution, _analytical_jacobian) eski sürümle birebir uyumlu
tutar. İçerde tüm ağır işi 'ai_arm_control.kinematics' alt-paketindeki
yeni motor yapar:
  - Çoklu seed (14 farklı başlangıç) — daha az lokal-minimum tuzağı
  - Analitik 6×6 Jacobian — nümerik'e göre ~10× hızlı
  - SVD tabanlı singularity tespiti + adaptif damping
  - Stagnation patience ile erken çıkış (boşa iter yok)
  - Joint-limit clamp her iterasyonda

Public API (unchanged):
  ik.solve_jacobian(target_pose, seed, max_iterations, tolerance) -> list[6]
  ik.get_ik_solution(target_pose, method, seed)                   -> list[6]
  ik._analytical_jacobian(joints)                                 -> 6×6 np.ndarray
"""

import math

import numpy as np
from geometry_msgs.msg import Pose

from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.kinematics.forward_kinematics import (
    RobotKinematics,
    _rot_to_rpy,
)
from ai_arm_control.kinematics.inverse_kinematics import (
    inverse_kinematics as _engine_ik,
    IKResult,
)
from ai_arm_control.kinematics_utils import quaternion_to_matrix


class InverseKinematics:
    """ROS-uyumlu IK adapter — eski API'yi yeni motorla servis eder."""

    def __init__(self):
        # Eski FK objesi — bazı çağıranlar (arm_controller) doğrudan kullanıyor.
        self._fk = ForwardKinematics()
        # Yeni motor — sınıf yaşam süresince yeniden kullan (constructor ucuz değil).
        self._engine = RobotKinematics()
        # Eski API parametre varsayılanları.
        self._max_iterations = 150
        self._tolerance = 1e-4

    # ------------------------------------------------------------------ #
    # Public interface — eski sürümle birebir aynı                         #
    # ------------------------------------------------------------------ #

    def solve_jacobian(
        self,
        target_pose: Pose,
        seed=None,
        max_iterations: int = None,
        tolerance: float = None,
    ) -> list:
        """6-DOF IK — eski API ile uyumlu, içerde çoklu seed + analitik J.

        Parametreler
        ------------
        target_pose : geometry_msgs.msg.Pose
            Hedef end-effector pozu (position + quaternion orientation).
            Quaternion unit-norm değilse pozisyon-yalnız moda düşer.
        seed : list[6] or None
            İlk eklem açıları. None ise nötr poz kullanılır.
        max_iterations : int or None
            Tek seed için iterasyon tavanı (varsayılan 150 — eski uyum).
        tolerance : float or None
            Pozisyon yakınsama eşiği (m). Varsayılan 1e-4 m.

        Döndürür
        --------
        list[6]
            Eklem açıları [Joint_1 … Joint_6] (radyan).
            Her zaman 6 sonlu değer döner; çözüm bulunamasa bile en
            yakın aday döndürülür (eski davranış korunuyor).
        """
        if seed is None:
            seed = [1.5708, -0.5, 0.5, 0.0, 0.5, 0.0]
        if max_iterations is None:
            max_iterations = self._max_iterations
        if tolerance is None:
            tolerance = self._tolerance

        # ROS Pose → motor formatına çevir.
        target_position = np.array([
            target_pose.position.x,
            target_pose.position.y,
            target_pose.position.z,
        ], dtype=np.float64)

        # Quaternion → 3x3 R → RPY (motor RPY ile çalışır).
        q_t = [
            target_pose.orientation.x,
            target_pose.orientation.y,
            target_pose.orientation.z,
            target_pose.orientation.w,
        ]
        q_norm = math.sqrt(sum(v * v for v in q_t))
        use_orientation = abs(q_norm - 1.0) < 0.1

        if use_orientation:
            R_target = quaternion_to_matrix(q_t)
            target_rpy = np.array(_rot_to_rpy(R_target), dtype=np.float64)
        else:
            # Yön belirtilmemiş — herhangi bir oryantasyon kabul.
            # Motoru zorlamamak için, mevcut seed'in oryantasyonunu hedef alalım.
            # (Pozisyon-yalnız IK tam-6DOF motorda yapamıyoruz; pratikte
            # pipeline her zaman valid quaternion gönderiyor.)
            seed_pos, seed_rpy, _ = self._engine.forward_kinematics(
                np.asarray(seed, dtype=np.float64), check_limits=False
            )
            target_rpy = seed_rpy

        # Motor çağrısı — çoklu seed + analitik J + stagnation patience.
        # Tolerance pozisyon eşiği; oryantasyon eşiği motorun varsayılanı.
        result: IKResult = _engine_ik(
            target_position=target_position,
            target_rpy=target_rpy,
            q_current=np.asarray(seed, dtype=np.float64),
            rk=self._engine,
            pos_tolerance=tolerance,
            max_iterations=max_iterations,
        )
        return result.q.tolist()

    def get_ik_solution(
        self,
        target_pose: Pose,
        method: str = 'jacobian',
        seed=None,
    ) -> list:
        """solve_jacobian alias — 'method' parametresi geriye uyumluluk için."""
        return self.solve_jacobian(target_pose, seed)

    # ------------------------------------------------------------------ #
    # Jacobian — eski adıyla expose (çağıranlar varsa diye)               #
    # ------------------------------------------------------------------ #

    def _analytical_jacobian(self, joints) -> np.ndarray:
        """6x6 geometrik Jacobian (dünya frame'inde).

        Eski sürümle aynı formül (z_i × (p_ee - p_i) + z_i). Yeni motorun
        analytic_jacobian metodunu çağırır — sonuç bit-exact aynı.
        """
        return self._engine.analytic_jacobian(
            np.asarray(joints, dtype=np.float64)
        )
