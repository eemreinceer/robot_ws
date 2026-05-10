"""
Inverse Kinematics
==================
6-DOF robot kol icin ters kinematik cozumleri.

Desteklenen yontemler:
1. Analitik IK - Kapali form cozum (UR5e icin)
2. Jacobian Iterative - Iteratif yontem
3. Jacobian Pseudo-inverse - Moore-Penrose pseudo-inverse

Usage:
    ik = InverseKinematics()
    joint_positions = ik.solve_analytical(target_pose)
    joint_positions = ik.solve_jacobian(target_pose, seed)
"""

import math
import numpy as np
from geometry_msgs.msg import Pose, PoseStamped
from sensor_msgs.msg import JointState

from ai_arm_control.forward_kinematics import ForwardKinematics


class InverseKinematics:
    DH_PARAMS = {
        'd1': 0.089159,
        'a2': -0.42500,
        'a3': -0.39225,
        'd4': 0.10915,
        'd5': 0.09465,
        'd6': 0.0823,
    }

    def __init__(self):
        self._fk = ForwardKinematics()
        self._max_iterations = 100
        self._tolerance = 1e-4

    def solve_analytical(self, target_pose, seed=None):
        """
        Analitik IK cozumu - UR5e formu.

        Not: Basitlestirilmis versiyon. Tam analitik cozum karmaşik
        trigonometrik denklem sistemi gerektirir.

        Args:
            target_pose: Pose - Hedef poze
            seed: List[float] - Baslangic joint pozisyonlari (opsiyonel)

        Returns:
            List[float] - 6 joint pozisyonu veya None
        """
        px = target_pose.position.x
        py = target_pose.position.y
        pz = target_pose.position.z

        d1 = self.DH_PARAMS['d1']
        d4 = self.DH_PARAMS['d4']
        d5 = self.DH_PARAMS['d5']
        d6 = self.DH_PARAMS['d6']
        a2 = self.DH_PARAMS['a2']
        a3 = self.DH_PARAMS['a3']

        wrist_center_x = px
        wrist_center_y = py
        wrist_center_z = pz - d6

        c2 = wrist_center_x**2 + wrist_center_y**2 + (wrist_center_z - d1)**2
        c2 = c2 - a2**2 - a3**2 - d4**2
        c2 = c2 / (2 * a2)

        try:
            s2 = math.sqrt(max(0, -a3**2 - d4**2 - c2**2 + 2*a2*c2*(a3**2 + d4**2)**0.5))
            theta2 = math.atan2(-a3, d4) - math.atan2(c2, s2)
        except:
            theta2 = 0.0

        theta1 = math.atan2(py, px)

        c3 = (wrist_center_x**2 + wrist_center_y**2 + (wrist_center_z - d1)**2
              - a2**2 - a3**2 - d4**2) / (2 * a2 * a3)
        c3 = max(-1.0, min(1.0, c3))
        theta3 = math.atan2(math.sqrt(1 - c3**2), c3) - math.atan2(a3, d4)

        theta4 = 0.0
        theta5 = math.pi / 2
        theta6 = 0.0

        return [theta1, theta2, theta3, theta4, theta5, theta6]

    def solve_jacobian(self, target_pose, seed=None, max_iterations=None, tolerance=None):
        """
        Jacobian iteratif yontem - CCD (Cyclic Coordinate Descent) benzeri.

        Args:
            target_pose: Pose - Hedef poze
            seed: List[float] - Baslangic joint pozisyonlari
            max_iterations: int - Maksimum iterasyon sayisi
            tolerance: float - Yakinsama toleransi

        Returns:
            List[float] - 6 joint pozisyonu veya None
        """
        if seed is None:
            seed = [0.0, -math.pi/4, math.pi/4, 0.0, math.pi/4, 0.0]

        if max_iterations is None:
            max_iterations = self._max_iterations

        if tolerance is None:
            tolerance = self._tolerance

        joints = list(seed)
        joint_names = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']

        for iteration in range(max_iterations):
            current_pose = self._fk.compute_pose(joints)

            error_x = target_pose.position.x - current_pose.position.x
            error_y = target_pose.position.y - current_pose.position.y
            error_z = target_pose.position.z - current_pose.position.z

            error_mag = math.sqrt(error_x**2 + error_y**2 + error_z**2)

            if error_mag < tolerance:
                break

            J = self._compute_jacobian(joints)
            J_pinv = self._pseudo_inverse(J)

            error = np.array([error_x, error_y, error_z])
            delta_theta = J_pinv @ error

            for i in range(6):
                joints[i] += delta_theta[i]

        return joints

    def _compute_jacobian(self, joint_positions):
        """Basitlestirilmis Jacobian - simplifikye edilmis."""
        if len(joint_positions) != 6:
            joint_positions = list(joint_positions) + [0.0] * (6 - len(joint_positions))

        pose = self._fk.compute_pose(joint_positions)
        ee_pos = np.array([pose.position.x, pose.position.y, pose.position.z])

        J = np.zeros((3, 6))

        link_lengths = [0.089, 0.425, 0.392, 0.109, 0.094, 0.082]

        for i in range(6):
            angle_sum = sum(joint_positions[:i+1])
            z_axis = np.array([
                -math.sin(angle_sum),
                math.cos(angle_sum),
                0.0
            ])

            dist = sum(link_lengths[i:])
            joint_pos = ee_pos - np.array([0, 0, dist])
            J[:, i] = np.cross(z_axis, ee_pos - joint_pos)

        return J

    def _pseudo_inverse(self, J, regularization=1e-6):
        """Moore-Penrose pseudo-inverse."""
        J_T = J.T
        JJ_T = J @ J_T + regularization * np.eye(J.shape[0])
        return J_T @ np.linalg.inv(JJ_T)

    def solve_puma_style(self, target_pose, wrist_offset=0.0):
        """
        Puma-style analitik IK - Basitlestirilmis.

        Args:
            target_pose: Pose - Hedef poze
            wrist_offset: float - Bilek offset

        Returns:
            List[float] - Joint pozisyonlari veya None
        """
        px = target_pose.position.x
        py = target_pose.position.y
        pz = target_pose.position.z

        d1 = self.DH_PARAMS['d1']
        a2 = self.DH_PARAMS['a2']
        a3 = self.DH_PARAMS['a3']

        theta1 = math.atan2(py, px)

        wx = px - d1 * math.sin(theta1)
        wz = pz - d1 * math.cos(theta1)

        c3 = (wx**2 + wz**2 - a2**2 - a3**2) / (2 * a2 * a3)
        c3 = max(-1.0, min(1.0, c3))
        theta3 = math.acos(c3)

        k1 = a2 + a3 * math.cos(theta3)
        k2 = a3 * math.sin(theta3)
        theta2 = math.atan2(wz, wx) - math.atan2(k2, k1)

        theta4 = 0.0
        theta5 = -theta2 - theta3
        theta6 = 0.0

        return [theta1, theta2, theta3, theta4, theta5, theta6]

    def get_ik_solution(self, target_pose, method='jacobian', seed=None):
        """
        IK cozumu getir - farkli yontemlerle.

        Args:
            target_pose: Pose - Hedef poze
            method: str - 'analytical', 'jacobian', 'puma'
            seed: List[float] - Baslangic pozisyonu

        Returns:
            List[float] veya None
        """
        if method == 'analytical':
            return self.solve_analytical(target_pose, seed)
        elif method == 'jacobian':
            return self.solve_jacobian(target_pose, seed)
        elif method == 'puma':
            return self.solve_puma_style(target_pose)
        else:
            return self.solve_jacobian(target_pose, seed)


if __name__ == '__main__':
    from geometry_msgs.msg import Pose

    ik = InverseKinematics()

    target = Pose()
    target.position.x = 0.4
    target.position.y = 0.2
    target.position.z = 0.3

    seed = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]

    print("Jacobian IK cozumu:")
    joints = ik.solve_jacobian(target, seed)
    print(joints)

    print("\nAnalitik IK cozumu:")
    joints = ik.solve_analytical(target, seed)
    print(joints)