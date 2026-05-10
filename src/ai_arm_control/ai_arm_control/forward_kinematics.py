"""
Forward Kinematics
===================
6-DOF robot kol icin ileri kinematik hesaplama.
DH (Denavit-Hartenberg) parametreleri kullanarak end-effector pozisyonu hesaplar.

UR5e benzeri 6-DOF robot icin standart DH parametreleri:
- Joint 1: theta1, d1=0.089159
- Joint 2: theta2, a2=-0.42500
- Joint 3: theta3, a3=-0.39225
- Joint 4: theta4, d4=0.10915
- Joint 5: theta5, d5=0.09465
- Joint 6: theta6, d6=0.0823
"""

import math
import numpy as np
from geometry_msgs.msg import Pose, PoseStamped


class ForwardKinematics:
    DH_PARAMS = {
        'd1': 0.089159,
        'a2': -0.42500,
        'a3': -0.39225,
        'd4': 0.10915,
        'd5': 0.09465,
        'd6': 0.0823,
    }

    def __init__(self):
        pass

    def _dh_transform(self, theta, d, a, alpha):
        """Homojen transformasyon matresi olusturur."""
        ct = math.cos(theta)
        st = math.sin(theta)
        cd = math.cos(d)
        sd = math.sin(d)
        ca = math.cos(alpha)
        sa = math.sin(alpha)

        T = np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
        return T

    def compute_pose(self, joint_positions):
        """
        Joint acilarindan end-effector pozisyonunu hesaplar.

        Args:
            joint_positions: List[float] - 6 joint acisi (radyan)

        Returns:
            geometry_msgs.msg.Pose - End-effector pozu
        """
        if len(joint_positions) != 6:
            raise ValueError("6 joint pozisyonu gereklidir")

        t1, t2, t3, t4, t5, t6 = joint_positions
        d1 = self.DH_PARAMS['d1']
        a2 = self.DH_PARAMS['a2']
        a3 = self.DH_PARAMS['a3']
        d4 = self.DH_PARAMS['d4']
        d5 = self.DH_PARAMS['d5']
        d6 = self.DH_PARAMS['d6']

        T01 = self._dh_transform(t1, d1, 0, math.pi/2)
        T12 = self._dh_transform(t2, 0, a2, 0)
        T23 = self._dh_transform(t3, 0, a3, 0)
        T34 = self._dh_transform(t4, d4, 0, math.pi/2)
        T45 = self._dh_transform(t5, d5, 0, -math.pi/2)
        T56 = self._dh_transform(t6, d6, 0, 0)

        T06 = T01 @ T12 @ T23 @ T34 @ T45 @ T56

        pose = Pose()
        pose.position.x = T06[0, 3]
        pose.position.y = T06[1, 3]
        pose.position.z = T06[2, 3]

        R = T06[:3, :3]
        q = self._rotation_to_quaternion(R)
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]

        return pose

    def _rotation_to_quaternion(self, R):
        """Rotasyon matrisinden quaternion hesapla."""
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

        return [qx, qy, qz, qw]

    def compute_pose_numpy(self, joint_positions):
        """Joint pozisyonlarindan Pozisyon + Rotasyon dondurur (numpy)."""
        pose = self.compute_pose(joint_positions)
        position = np.array([pose.position.x, pose.position.y, pose.position.z])
        orientation = np.array([pose.orientation.x, pose.orientation.y,
                               pose.orientation.z, pose.orientation.w])
        return position, orientation


if __name__ == '__main__':
    fk = ForwardKinematics()

    test_positions = [0.0, -1.57, 1.57, 0.0, 1.57, 0.0]
    pose = fk.compute_pose(test_positions)

    print(f"End-Effector Pozisyonu:")
    print(f"  X: {pose.position.x:.4f}")
    print(f"  Y: {pose.position.y:.4f}")
    print(f"  Z: {pose.position.z:.4f}")
    print(f"  Quaternion: ({pose.orientation.x:.4f}, {pose.orientation.y:.4f}, "
          f"{pose.orientation.z:.4f}, {pose.orientation.w:.4f})")