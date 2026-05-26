"""
Gripper Inverse Kinematics
==========================
Parallel gripper için ters kinematik hesaplama.

Verilen span (açıklık) değerine göre gripper joint açılarını hesaplar.
Bu, kavrama pozisyonu planlamak için kullanılır.

Kullanım:
    gik = GripperIK()
    gripper_joints = gik.span_to_joint_angles(target_span)
"""

import math

from ai_arm_control.gripper_calculator import (
    _GRIPPER_SPAN_OPEN,
    _GRIPPER_SPAN_CLOSED,
    _THETA_CLOSED,
    _THETA_OPEN,
    joint_angle_to_span,
    span_to_joint_angle,
)


class GripperIK:
    SPAN_CLOSED = _GRIPPER_SPAN_CLOSED
    SPAN_OPEN = _GRIPPER_SPAN_OPEN
    THETA_CLOSED = _THETA_CLOSED
    THETA_OPEN = _THETA_OPEN

    def __init__(self):
        pass

    def span_to_joint_angle(self, span_m):
        return span_to_joint_angle(span_m)

    def span_to_joint_angles(self, span_m):
        theta = self.span_to_joint_angle(span_m)
        return [theta, theta]

    def joint_angle_to_span(self, theta):
        return joint_angle_to_span(theta)

    def object_width_to_joint_angles(self, object_width_m, safety_margin=0.005):
        target_span = object_width_m + safety_margin
        return self.span_to_joint_angles(target_span)

    def compute_joint_limits(self):
        return {
            'lower': self.THETA_OPEN,
            'upper': self.THETA_CLOSED,
        }

    def is_valid_span(self, span_m):
        return self.SPAN_CLOSED <= span_m <= self.SPAN_OPEN

    def compute_span_from_distance(self, pos1, pos2):
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        dz = pos1[2] - pos2[2]
        distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        return distance


if __name__ == '__main__':
    gripper_ik = GripperIK()

    print("Span -> Joint Angle:")
    for span in [0.038, 0.05, 0.07, 0.095]:
        theta = gripper_ik.span_to_joint_angle(span)
        print(f"  span={span:.3f}m -> theta={theta:.4f} rad")

    print("\nJoint Angle -> Span:")
    for theta in [-0.6981, -0.3, 0.0, 0.0873]:
        span = gripper_ik.joint_angle_to_span(theta)
        print(f"  theta={theta:.4f} rad -> span={span:.3f}m")

    limits = gripper_ik.compute_joint_limits()
    print(f"\nJoint limits: {limits}")
