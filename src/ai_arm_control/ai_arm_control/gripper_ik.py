"""
Gripper Inverse Kinematics
==========================
Maps a desired gripper opening (span in metres) to symmetric joint angles.

Delegates to gripper_calculator for the linear span ↔ angle model derived
from my_robot.urdf gripper geometry.

Joint limits (from URDF):
  lower = -0.6981 rad (≈ −40° — fully open)
  upper =  0.0873 rad (≈   5° — fully closed)

Gripper span range:
  open   ≈ 0.095 m  (theta = THETA_OPEN   = -0.6981 rad)
  closed ≈ 0.038 m  (theta = THETA_CLOSED =  0.0873 rad)
"""

from ai_arm_control.gripper_calculator import (
    _GRIPPER_SPAN_CLOSED,
    _GRIPPER_SPAN_OPEN,
    _THETA_CLOSED,
    _THETA_OPEN,
    joint_angle_to_span,
    span_to_joint_angle,
)


class GripperIK:
    SPAN_CLOSED  = _GRIPPER_SPAN_CLOSED
    SPAN_OPEN    = _GRIPPER_SPAN_OPEN
    THETA_CLOSED = _THETA_CLOSED
    THETA_OPEN   = _THETA_OPEN

    def span_to_joint_angle(self, span_m: float) -> float:
        """Convert a target span (metres) to a joint angle (radians)."""
        return span_to_joint_angle(span_m)

    def span_to_joint_angles(self, span_m: float) -> list:
        """Return [theta, theta] for both gripper joints (symmetric)."""
        theta = span_to_joint_angle(span_m)
        return [theta, theta]

    def joint_angle_to_span(self, theta: float) -> float:
        """Convert a joint angle (radians) back to a span (metres)."""
        return joint_angle_to_span(theta)

    def object_width_to_joint_angles(self, object_width_m: float,
                                      safety_margin: float = 0.005) -> list:
        """Return joint angles to grasp an object of *object_width_m* metres."""
        return self.span_to_joint_angles(object_width_m + safety_margin)

    def is_valid_span(self, span_m: float) -> bool:
        """Return True if *span_m* is within the reachable gripper range."""
        return self.SPAN_CLOSED <= span_m <= self.SPAN_OPEN
