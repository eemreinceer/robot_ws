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

from ai_arm_control.grasp_validation import transformed_gripper_meshes
from ai_arm_control.gripper_calculator import joint_angle_to_span
from ai_arm_control.kinematics_utils import rotation_to_quaternion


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
            'axis': [0, 0, 1],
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
            [cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy],
            [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy],
            [-sp, sr*cp, cr*cp]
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

    def _link6_world_transform(self):
        l6 = self._link6_pose
        base_pos = np.array([l6.position.x, l6.position.y, l6.position.z])
        R_l6 = self._quaternion_to_matrix([
            l6.orientation.x, l6.orientation.y,
            l6.orientation.z, l6.orientation.w
        ])[:3, :3]
        return base_pos, R_l6

    def _mesh_contact_points_link6(self, gripper_joints, target_span=None):
        theta = (gripper_joints[0] + gripper_joints[1]) / 2.0
        expected_gap = joint_angle_to_span(theta) if target_span is None else target_span
        finger1, finger2 = transformed_gripper_meshes(theta)

        z_min = max(float(finger1[:, 2].min()), float(finger2[:, 2].min()))
        z_max = min(float(finger1[:, 2].max()), float(finger2[:, 2].max()))
        z_resolution = 0.001
        best = None
        z = z_min

        while z <= z_max:
            next_z = z + z_resolution
            slice1 = finger1[(finger1[:, 2] >= z) & (finger1[:, 2] < next_z)]
            slice2 = finger2[(finger2[:, 2] >= z) & (finger2[:, 2] < next_z)]
            z = next_z
            if len(slice1) < 5 or len(slice2) < 5:
                continue

            x_overlap_min = max(float(slice1[:, 0].min()), float(slice2[:, 0].min()))
            x_overlap_max = min(float(slice1[:, 0].max()), float(slice2[:, 0].max()))
            if x_overlap_min > x_overlap_max:
                continue

            gap = float(slice1[:, 1].min() - slice2[:, 1].max())
            error = abs(gap - expected_gap)
            if best is None or error < best[0]:
                x_center = (x_overlap_min + x_overlap_max) / 2.0
                inner1 = slice1[np.isclose(slice1[:, 1], slice1[:, 1].min(), atol=1e-4)]
                inner2 = slice2[np.isclose(slice2[:, 1], slice2[:, 1].max(), atol=1e-4)]
                p1 = inner1[np.argmin(np.abs(inner1[:, 0] - x_center))]
                p2 = inner2[np.argmin(np.abs(inner2[:, 0] - x_center))]
                best = (error, p1, p2)

        if best is None:
            raise ValueError("Could not find gripper mesh contact points")
        return best[1], best[2]

    def compute_contact_points_link6(self, gripper_joints, target_span=None):
        """Return finger contact points in Link_6 frame from mesh geometry."""
        return self._mesh_contact_points_link6(gripper_joints, target_span=target_span)

    def compute_finger_pose(self, arm_joints, gripper_joints, finger_id=0, target_span=None):
        """Compute the finger contact pose in world frame.

        This intentionally returns the mesh-derived inner contact point, not a
        synthetic fingertip. The old synthetic model did not match the STL
        geometry and produced non-monotonic spans.
        """
        self._update_link6_pose(arm_joints)
        base_pos, R_l6 = self._link6_world_transform()
        contact_points = self._mesh_contact_points_link6(gripper_joints, target_span=target_span)
        contact_global = base_pos + R_l6 @ contact_points[finger_id]

        pose = Pose()
        pose.position.x = float(contact_global[0])
        pose.position.y = float(contact_global[1])
        pose.position.z = float(contact_global[2])

        q = rotation_to_quaternion(R_l6)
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
        return joint_angle_to_span(theta_avg)

if __name__ == '__main__':
    gfk = GripperFK()

    arm_joints = [1.5708, -0.5, 0.5, 0.0, 0.5, 0.0]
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
