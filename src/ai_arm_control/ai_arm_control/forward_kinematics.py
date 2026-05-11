"""
Forward Kinematics
===================
6-DOF robot kol için ileri kinematik hesaplama.
URDF transformasyonlarını kullanarak end-effector pozisyonunu hesaplar.
"""

import math
import numpy as np
from geometry_msgs.msg import Pose

class ForwardKinematics:
    def __init__(self):
        # URDF'den alinan eklem transformasyonlari (xyz, rpy, axis)
        self.JOINT_DATA = [
            {'xyz': [0, 0, 0.084], 'rpy': [0, 0, 0], 'axis': [0, 0, 1]},        # Joint_1
            {'xyz': [0.11106, 0.11837, 0.16], 'rpy': [-1.5708, 0, 1.2093], 'axis': [0, 0, -1]}, # Joint_2
            {'xyz': [-0.019287, -0.29938, 0.0020019], 'rpy': [0, 0, 0], 'axis': [0, 0, -1]},     # Joint_3
            {'xyz': [-0.22999, 0.014126, 0.088023], 'rpy': [1.5708, 1.5199, -1.4356], 'axis': [0, 0, -1]}, # Joint_4
            {'xyz': [-0.011421, 0.0051115, 0.133], 'rpy': [1.5707, 0.74125, 1.1495], 'axis': [0, 0, 1]},   # Joint_5
            {'xyz': [-0.073341, 0.073736, 0.0125], 'rpy': [-1.5708, -1.1641, 0.78271], 'axis': [0, 0, 1]}   # Joint_6
        ]

    def _rpy_to_matrix(self, rpy):
        r, p, y = rpy
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        return np.array([
            [cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy],
            [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy],
            [-sp, sr*cp, cr*cp]
        ])

    def _get_joint_transform(self, joint_idx, theta):
        data = self.JOINT_DATA[joint_idx]
        xyz = data['xyz']
        rpy = data['rpy']
        axis = data['axis']

        # Sabit transformasyon (URDF origin)
        R_fixed = self._rpy_to_matrix(rpy)
        T_fixed = np.eye(4)
        T_fixed[:3, :3] = R_fixed
        T_fixed[:3, 3] = xyz

        # Eklem rotasyonu
        T_rot = np.eye(4)
        c = math.cos(theta)
        s = math.sin(theta)
        
        # Sadece Z ekseni etrafinda rotasyon (axis[2] * theta)
        # Eger axis[2] == -1 ise ters yonde doner
        actual_theta = theta * axis[2]
        c = math.cos(actual_theta)
        s = math.sin(actual_theta)
        
        T_rot[0, 0] = c
        T_rot[0, 1] = -s
        T_rot[1, 0] = s
        T_rot[1, 1] = c
        
        return T_fixed @ T_rot

    def compute_all_transforms(self, joint_positions):
        """Tum eklemlerin transformasyon matrislerini dondur."""
        if len(joint_positions) != 6:
            raise ValueError("6 joint pozisyonu gereklidir")

        transforms = []
        T = np.eye(4)
        for i in range(6):
            T = T @ self._get_joint_transform(i, joint_positions[i])
            transforms.append(T.copy())
        return transforms

    def compute_pose(self, joint_positions):
        if len(joint_positions) != 6:
            raise ValueError("6 joint pozisyonu gereklidir")

        T = np.eye(4)
        for i in range(6):
            T = T @ self._get_joint_transform(i, joint_positions[i])

        pose = Pose()
        pose.position.x = float(T[0, 3])
        pose.position.y = float(T[1, 3])
        pose.position.z = float(T[2, 3])

        R = T[:3, :3]
        q = self._rotation_to_quaternion(R)
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]

        return pose

    def _rotation_to_quaternion(self, R):
        trace = R[0,0] + R[1,1] + R[2,2]
        if trace > 0:
            s = 0.5 / math.sqrt(trace + 1.0)
            qw = 0.25 / s
            qx = (R[2,1] - R[1,2]) * s
            qy = (R[0,2] - R[2,0]) * s
            qz = (R[1,0] - R[0,1]) * s
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0 * math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            qw = (R[2,1] - R[1,2]) / s
            qx = 0.25 * s
            qy = (R[0,1] + R[1,0]) / s
            qz = (R[0,2] + R[2,0]) / s
        elif R[1,1] > R[2,2]:
            s = 2.0 * math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            qw = (R[0,2] - R[2,0]) / s
            qx = (R[0,1] + R[1,0]) / s
            qy = 0.25 * s
            qz = (R[1,2] + R[2,1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            qw = (R[1,0] - R[0,1]) / s
            qx = (R[0,2] + R[2,0]) / s
            qy = (R[1,2] + R[2,1]) / s
            qz = 0.25 * s
        return [float(qx), float(qy), float(qz), float(qw)]