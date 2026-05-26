"""
Inverse Kinematics
==================
6-DOF robot kol için ters kinematik çözümleri.
Numerical Jacobian yöntemi kullanarak her türlü robot yapısına uyum sağlar.
"""

import math
import numpy as np
from geometry_msgs.msg import Pose
from ai_arm_control.forward_kinematics import ForwardKinematics

class InverseKinematics:
    def __init__(self):
        self._fk = ForwardKinematics()
        self._max_iterations = 100
        self._tolerance = 1e-4

    def solve_jacobian(self, target_pose, seed=None, max_iterations=None, tolerance=None):
        """
        Jacobian iteratif yöntem (Damped Least Squares).
        Her türlü robot zinciri için sayısal türev kullanarak çözüm üretir.

        Not: Bu özel çözücü yalnızca uç efektör pozisyonunu (3-DOF)
        minimize eder; hedef orientation kontrol edilmez. Runtime hareketlerde
        MoveIt/TRAC-IK kullanılır.

        TODO: Gerekirse orientation hatasını da içeren 6-DOF Jacobian
        çözücüsüne genişlet.
        """
        if seed is None:
            seed = [1.5708, -0.5, 0.5, 0.0, 0.5, 0.0]

        if max_iterations is None:
            max_iterations = self._max_iterations
        if tolerance is None:
            tolerance = self._tolerance

        joints = np.array(seed, dtype=float)
        target_p = np.array([target_pose.position.x, target_pose.position.y, target_pose.position.z])

        for _ in range(max_iterations):
            current_pose = self._fk.compute_pose(joints)
            current_p = np.array([current_pose.position.x, current_pose.position.y, current_pose.position.z])
            
            error = target_p - current_p
            if np.linalg.norm(error) < tolerance:
                return joints.tolist()

            J = self._compute_jacobian_numerical(joints)
            # Damped Least Squares (Levenberg-Marquardt style damping)
            lambda_param = 0.01
            J_T = J.T
            delta_theta = J_T @ np.linalg.inv(J @ J_T + lambda_param**2 * np.eye(3)) @ error
            
            # Step size limiting
            max_step = 0.2
            step_norm = np.linalg.norm(delta_theta)
            if step_norm > max_step:
                delta_theta = (delta_theta / step_norm) * max_step
                
            joints += delta_theta

        return joints.tolist()

    def _compute_jacobian_numerical(self, joint_positions):
        """Sayısal türev (finite difference) ile Jacobian hesaplama."""
        eps = 1e-6
        J = np.zeros((3, 6))
        current_pose = self._fk.compute_pose(joint_positions)
        p0 = np.array([current_pose.position.x, current_pose.position.y, current_pose.position.z])
        
        for i in range(6):
            joints_plus = list(joint_positions)
            joints_plus[i] += eps
            pose_plus = self._fk.compute_pose(joints_plus)
            p_plus = np.array([pose_plus.position.x, pose_plus.position.y, pose_plus.position.z])
            J[:, i] = (p_plus - p0) / eps
        return J

    def get_ik_solution(self, target_pose, method='jacobian', seed=None):
        # Artik sadece güvenilir olan jacobian yöntemini destekliyoruz
        return self.solve_jacobian(target_pose, seed)