"""
Gripper Forward Kinematics
=========================
Parallel gripper için ileri kinematik hesaplama.

Gripper geometrisi (URDF analizinden):
- Link_6 base'inde iki bağımsız parmak
- Her parmak bir pivot etrafında döner
- Açı [-0.6981, 0.0873] rad aralığında

Kullanım:
    gfk = GripperFK()
    pose = gfk.compute_finger_pose(arm_joints, gripper_joints, finger_id=0)
    tip_pose = gfk.compute_gripper_tip_pose(arm_joints, gripper_joints)
"""

import math
import numpy as np
from geometry_msgs.msg import Pose


class GripperFK:
    GRIPPER_DATA = {
        0: {
            'pivot_xyz': [0.016384, 0.038223, 0.022892],
            'pivot_rpy': [-1.5708, 1.0809, 1.3594],
            'axis': [0, 0, -1],
            'L': 0.065,
            'base_offset': 0.025,
        },
        1: {
            'pivot_xyz': [-0.00074056, -0.04158, 0.022892],
            'pivot_rpy': [-1.5708, 1.0809, 1.3594],
            'axis': [0, 0, -1],
            'L': 0.065,
            'base_offset': 0.025,
        },
    }

    def __init__(self, arm_fk=None):
        self._arm_fk = arm_fk
        self._link6_pose = None

    def _rpy_to_matrix(self, rpy):
        r, p, y = rpy
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        return np.array([
            [cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy, 0],
            [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy, 0],
            [-sp, sr*cp, cr*cp, 0],
            [0, 0, 0, 1]
        ])

    def _quaternion_to_matrix(self, q):
        x, y, z, w = q
        x2, y2, z2 = x*x, y*y, z*z
        xy, xz, xw = x*y, x*z, x*w
        yz, yw = y*z, y*w
        zw = z*w
        return np.array([
            [1-2*(y2+z2), 2*(xy-zw), 2*(xz+yw), 0],
            [2*(xy+zw), 1-2*(x2+z2), 2*(yz-xw), 0],
            [2*(xz-yw), 2*(yz+xw), 1-2*(x2+y2), 0],
            [0, 0, 0, 1]
        ])

    def _update_link6_pose(self, arm_joints):
        if self._arm_fk is not None:
            self._link6_pose = self._arm_fk.compute_pose(arm_joints)
        else:
            from ai_arm_control.forward_kinematics import ForwardKinematics
            if not hasattr(self, '_arm_fk_obj'):
                self._arm_fk_obj = ForwardKinematics()
            self._link6_pose = self._arm_fk_obj.compute_pose(arm_joints)

    def compute_link6_pose(self, arm_joints):
        self._update_link6_pose(arm_joints)
        return self._link6_pose

    def compute_finger_pose(self, arm_joints, gripper_joints, finger_id=0):
        self._update_link6_pose(arm_joints)
        l6 = self._link6_pose

        data = self.GRIPPER_DATA[finger_id]
        pivot_xyz = np.array(data['pivot_xyz'])
        pivot_rpy = data['pivot_rpy']
        axis = np.array(data['axis'])
        theta = gripper_joints[finger_id]
        actual_theta = theta * axis[2]
        L = data['L']

        R_fixed = self._rpy_to_matrix(pivot_rpy)[:3, :3]
        base_pos = np.array([l6.position.x, l6.position.y, l6.position.z])

        # Link_6'nın world frame rotasyonu
        R_l6 = self._quaternion_to_matrix([
            l6.orientation.x, l6.orientation.y,
            l6.orientation.z, l6.orientation.w
        ])[:3, :3]

        # pivot pozisyonunu Link_6 lokal frame'den world frame'e dönüştür
        local_pivot = R_l6 @ pivot_xyz
        pivot_global = base_pos + local_pivot

        c = math.cos(actual_theta)
        s = math.sin(actual_theta)
        R_rot_local = np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

        # joint açı rotasyonunu da dahil et
        R_final = R_l6 @ R_fixed @ R_rot_local

        tip_local = np.array([0, L, 0])
        tip_global = pivot_global + R_final @ tip_local

        pose = Pose()
        pose.position.x = float(tip_global[0])
        pose.position.y = float(tip_global[1])
        pose.position.z = float(tip_global[2])

        q = self._rotation_to_quaternion(R_final)
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]

        return pose

    def compute_gripper_tip_pose(self, arm_joints, gripper_joints):
        pose1 = self.compute_finger_pose(arm_joints, gripper_joints, finger_id=0)
        pose2 = self.compute_finger_pose(arm_joints, gripper_joints, finger_id=1)

        center = Pose()
        center.position.x = (pose1.position.x + pose2.position.x) / 2.0
        center.position.y = (pose1.position.y + pose2.position.y) / 2.0
        center.position.z = (pose1.position.z + pose2.position.z) / 2.0
        center.orientation = pose1.orientation

        return center

    def compute_gripper_span(self, gripper_joints):
        theta1, theta2 = gripper_joints[0], gripper_joints[1]
        theta_avg = (theta1 + theta2) / 2.0
        span_closed = 0.038
        span_open = 0.095
        theta_closed = 0.0873
        theta_open = -0.6981
        slope = (theta_closed - theta_open) / (span_open - span_closed)
        span = span_closed + (theta_closed - theta_avg) / slope
        return max(0.0, min(span_open, span))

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


if __name__ == '__main__':
    gfk = GripperFK()

    arm_joints = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]
    gripper_joints = [-0.6981, -0.6981]

    l6 = gfk.compute_link6_pose(arm_joints)
    print(f"Link_6: x={l6.position.x:.3f} y={l6.position.y:.3f} z={l6.position.z:.3f}")

    f1 = gfk.compute_finger_pose(arm_joints, gripper_joints, finger_id=0)
    f2 = gfk.compute_finger_pose(arm_joints, gripper_joints, finger_id=1)
    print(f"Finger1: x={f1.position.x:.3f} y={f1.position.y:.3f} z={f1.position.z:.3f}")
    print(f"Finger2: x={f2.position.x:.3f} y={f2.position.y:.3f} z={f2.position.z:.3f}")

    center = gfk.compute_gripper_tip_pose(arm_joints, gripper_joints)
    print(f"Center: x={center.position.x:.3f} y={center.position.y:.3f} z={center.position.z:.3f}")

    span = gfk.compute_gripper_span(gripper_joints)
    print(f"Span (open): {span:.3f}m")

    gripper_joints_closed = [0.0873, 0.0873]
    span_closed = gfk.compute_gripper_span(gripper_joints_closed)
    print(f"Span (closed): {span_closed:.3f}m")
