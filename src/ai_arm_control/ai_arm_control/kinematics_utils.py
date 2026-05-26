"""Shared kinematics math helpers.

Provides the primitive rotation operations used by ForwardKinematics,
InverseKinematics, GripperFK, and GripperIK.
"""

import math

import numpy as np


def rpy_to_matrix(rpy) -> np.ndarray:
    """Roll-pitch-yaw → 3×3 rotation matrix (ROS extrinsic XYZ convention)."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cp * cy,  sr * sp * cy - cr * sy,  cr * sp * cy + sr * sy],
        [cp * sy,  sr * sp * sy + cr * cy,  cr * sp * sy - sr * cy],
        [-sp,      sr * cp,                 cr * cp                ],
    ])


def rotation_about_axis(axis, theta: float) -> np.ndarray:
    """Rodrigues rotation formula: rotate *theta* rad about unit vector *axis*.

    Works for any joint axis, not only Z-axis joints.
    """
    nx, ny, nz = float(axis[0]), float(axis[1]), float(axis[2])
    c, s = math.cos(theta), math.sin(theta)
    t = 1.0 - c
    return np.array([
        [t * nx * nx + c,      t * nx * ny - s * nz,  t * nx * nz + s * ny],
        [t * nx * ny + s * nz, t * ny * ny + c,        t * ny * nz - s * nx],
        [t * nx * nz - s * ny, t * ny * nz + s * nx,   t * nz * nz + c     ],
    ])


def rotation_to_quaternion(R) -> list:
    """3×3 rotation matrix → quaternion [x, y, z, w] (numerically stable)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return [float(qx), float(qy), float(qz), float(qw)]


def quaternion_to_matrix(q) -> np.ndarray:
    """Quaternion [x, y, z, w] → 3×3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y*y + z*z),  2 * (x*y - z*w),      2 * (x*z + y*w)     ],
        [2 * (x*y + z*w),       1 - 2 * (x*x + z*z),  2 * (y*z - x*w)     ],
        [2 * (x*z - y*w),       2 * (y*z + x*w),       1 - 2 * (x*x + y*y)],
    ])
