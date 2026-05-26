"""
Gripper Forward Kinematics
==========================
Computes finger tip poses using URDF joint transforms and a constant finger
length.  No mesh data is required.

Gripper geometry extracted from my_robot.urdf:

  Gripper_joint1 — Link_6 → Gripper_link1 (finger 1)
    pivot xyz =  [ 0.016384,   0.038223,  0.022892]
    pivot rpy =  [-1.5708,     1.0809,    1.3594  ]
    axis      =  [0, 0, -1]
    limits    =  lower=-0.6981, upper=0.0873  rad

  Gripper_joint2 — Link_6 → Gripper_link2 (finger 2, mirrored)
    pivot xyz =  [-0.00074056, -0.04158,  0.022892]
    pivot rpy =  [-1.5708,     1.0809,    1.3594  ]
    axis      =  [0, 0,  1]
    limits    =  lower=-0.6981, upper=0.0873  rad

Fingertip chain (in Link_6 frame):
    T_pivot (fixed URDF origin) → R_joint(theta, axis) → [0, 0, L_FINGER]

where L_FINGER ≈ 0.065 m is the distance from the pivot to the fingertip.
"""

import numpy as np
from geometry_msgs.msg import Pose

from ai_arm_control.kinematics_utils import (
    rpy_to_matrix,
    rotation_about_axis,
    rotation_to_quaternion,
    quaternion_to_matrix,
)
from ai_arm_control.gripper_calculator import (
    _THETA_CLOSED,
    joint_angle_to_span,
    span_to_joint_angle,
)

# Pivot-to-tip along local -X (URDF chain); closed-gripper midpoint z ≈ 0.12 m.
_FINGER_LENGTH = 0.110
# Mesh-validated Link_6 → inner contact slice z (coordinator grasp_z uses this).
DEFAULT_LINK6_TIP_OFFSET_Z = 0.132


class GripperFK:
    # Gripper joint data extracted verbatim from my_robot.urdf.
    GRIPPER_DATA = {
        0: {  # Gripper_joint1
            'pivot_xyz': [ 0.016384,    0.038223,  0.022892],
            'pivot_rpy': [-1.5708,      1.0809,    1.3594  ],
            'axis':      [0, 0, -1],
        },
        1: {  # Gripper_joint2
            'pivot_xyz': [-0.00074056, -0.04158,   0.022892],
            'pivot_rpy': [-1.5708,      1.0809,    1.3594  ],
            'axis':      [0, 0,  1],
        },
    }

    def __init__(self, arm_fk=None):
        if arm_fk is not None:
            self._arm_fk = arm_fk
        else:
            from ai_arm_control.forward_kinematics import ForwardKinematics
            self._arm_fk = ForwardKinematics()

    # ------------------------------------------------------------------ #
    # Link_6 helpers                                                       #
    # ------------------------------------------------------------------ #

    def compute_link6_pose(self, arm_joints) -> Pose:
        """Return the Link_6 (end-effector) pose in the world frame."""
        return self._arm_fk.compute_pose(arm_joints)

    def _link6_world_transform(self, arm_joints):
        """Return (p_3, R_3x3) for Link_6 in the world frame."""
        pose = self._arm_fk.compute_pose(arm_joints)
        p = np.array([pose.position.x, pose.position.y, pose.position.z])
        R = quaternion_to_matrix([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
        ])
        return p, R

    # ------------------------------------------------------------------ #
    # Finger kinematics                                                    #
    # ------------------------------------------------------------------ #

    def _finger_tip_in_link6(self, finger_id: int, theta: float) -> np.ndarray:
        """Compute fingertip position in the Link_6 frame.

        Chain: T_pivot_fixed → R_joint(theta) → [0, 0, L_FINGER]
        """
        d       = self.GRIPPER_DATA[finger_id]
        R_fixed = rpy_to_matrix(d['pivot_rpy'])
        t_fixed = np.array(d['pivot_xyz'])
        R_joint = rotation_about_axis(d['axis'], theta)

        # Fingertip extends _FINGER_LENGTH along local -X of the pivot frame.
        # (URDF inertial data shows finger COM at -54.6mm in local X; tip ≈ -110mm)
        tip_local  = np.array([-_FINGER_LENGTH, 0.0, 0.0])
        return t_fixed + R_fixed @ (R_joint @ tip_local)

    def compute_finger_pose(self, arm_joints, gripper_joints,
                            finger_id: int = 0,
                            target_span=None) -> Pose:
        """Return fingertip pose in the world frame.

        *target_span* is accepted for API compatibility but ignored; the pose
        is derived from gripper_joints[finger_id] directly.
        """
        theta      = gripper_joints[finger_id]
        p_l6, R_l6 = self._link6_world_transform(arm_joints)

        tip_l6    = self._finger_tip_in_link6(finger_id, theta)
        tip_world = p_l6 + R_l6 @ tip_l6

        pose = Pose()
        pose.position.x = float(tip_world[0])
        pose.position.y = float(tip_world[1])
        pose.position.z = float(tip_world[2])
        q = rotation_to_quaternion(R_l6)
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]
        return pose

    def compute_gripper_tip_pose(self, arm_joints, gripper_joints) -> Pose:
        """Return the midpoint between the two fingertips (grasp centre)."""
        p1 = self.compute_finger_pose(arm_joints, gripper_joints, finger_id=0)
        p2 = self.compute_finger_pose(arm_joints, gripper_joints, finger_id=1)

        center = Pose()
        center.position.x = (p1.position.x + p2.position.x) / 2.0
        center.position.y = (p1.position.y + p2.position.y) / 2.0
        center.position.z = (p1.position.z + p2.position.z) / 2.0
        center.orientation = p1.orientation
        return center

    def compute_gripper_span(self, gripper_joints) -> float:
        """Return the gripper opening in metres using the linear model."""
        theta_avg = (gripper_joints[0] + gripper_joints[1]) / 2.0
        return joint_angle_to_span(theta_avg)

    def compute_link6_tip_offset_z(
        self,
        gripper_joints=None,
        target_span: float | None = None,
    ) -> float:
        """Positive Link_6-local z from origin to fingertip midpoint (grasp-down)."""
        if gripper_joints is None:
            theta = (
                span_to_joint_angle(target_span)
                if target_span is not None
                else _THETA_CLOSED
            )
            gripper_joints = [theta, theta]
        tip0 = self._finger_tip_in_link6(0, gripper_joints[0])
        tip1 = self._finger_tip_in_link6(1, gripper_joints[1])
        return float((tip0[2] + tip1[2]) / 2.0)

    def compute_contact_points_link6(
        self,
        gripper_joints,
        target_span: float | None = None,
    ) -> tuple:
        """Inner contact points in Link_6: y-gap = span, z from mesh-calibrated offset."""
        grasp_span = joint_angle_to_span(
            (gripper_joints[0] + gripper_joints[1]) / 2.0
        )
        if target_span is not None:
            object_width = float(target_span)
        else:
            object_width = grasp_span
        try:
            from ai_arm_control.grasp_validation import compute_contact_z_offset
            contact_z = compute_contact_z_offset(object_width, grasp_span)
        except (ImportError, ValueError, OSError):
            contact_z = self.compute_link6_tip_offset_z(gripper_joints)
        tip0 = self._finger_tip_in_link6(0, gripper_joints[0])
        tip1 = self._finger_tip_in_link6(1, gripper_joints[1])
        center_x = float((tip0[0] + tip1[0]) / 2.0)
        half_gap = object_width / 2.0
        return (
            np.array([center_x, half_gap, contact_z]),
            np.array([center_x, -half_gap, contact_z]),
        )
