"""
Vision Utilities
================
Helper functions for camera geometry and pixel-to-ground projection.
These utilities support testing the image-processing pipeline independently
of Gazebo CLI polling.
"""

import math
from typing import Tuple, Dict


def _quat_rotate(
    q: Tuple[float, float, float, float], p: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Rotate point p by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    px, py, pz = p

    # t = 2 * cross(q.xyz, p)
    tx = 2.0 * (y * pz - z * py)
    ty = 2.0 * (z * px - x * pz)
    tz = 2.0 * (x * py - y * px)

    # p' = p + w*t + cross(q.xyz, t)
    cx = y * tz - z * ty
    cy = z * tx - x * tz
    cz = x * ty - y * tx

    return (
        px + w * tx + cx,
        py + w * ty + cy,
        pz + w * tz + cz,
    )


def compute_intrinsics_from_fov(
    width: int, height: int, horizontal_fov: float
) -> Dict[str, float]:
    """Compute pinhole intrinsics from image size and horizontal FOV (radians)."""
    fx = (width / 2.0) / math.tan(horizontal_fov / 2.0)
    fy = fx  # square pixels
    return {
        "fx": fx,
        "fy": fy,
        "cx": width / 2.0,
        "cy": height / 2.0,
    }


def pixel_to_ground(
    pixel_u: float,
    pixel_v: float,
    intrinsics: Dict[str, float],
    cam_pos: Tuple[float, float, float],
    cam_quat: Tuple[float, float, float, float],
    ground_z: float,
) -> Tuple[float, float, float]:
    """
    Convert an image pixel to a ground-plane point in world coordinates.

    Parameters
    ----------
    pixel_u, pixel_v : float
        Image coordinates with (0,0) at the top-left.
    intrinsics : dict
        {'fx': float, 'fy': float, 'cx': float, 'cy': float}
    cam_pos : (x, y, z)
        Camera position in the world frame.
    cam_quat : (qx, qy, qz, qw)
        Quaternion that rotates points from the camera frame to the world frame.
    ground_z : float
        Z coordinate of the ground plane.

    Returns
    -------
    (x, y, z) in the world frame on the ground plane.

    Raises
    ------
    ValueError
        If the camera ray is parallel to the ground plane.
    """
    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]

    # Ray in camera frame (camera looks along its local +Z axis)
    x_c = (pixel_u - cx) / fx
    y_c = (pixel_v - cy) / fy
    z_c = 1.0

    # Transform ray direction to the world frame
    r_world = _quat_rotate(cam_quat, (x_c, y_c, z_c))

    # Line-plane intersection with ground plane z = ground_z
    if abs(r_world[2]) < 1e-9:
        raise ValueError("Camera ray is parallel to the ground plane.")

    t = (ground_z - cam_pos[2]) / r_world[2]

    x_w = cam_pos[0] + t * r_world[0]
    y_w = cam_pos[1] + t * r_world[1]
    z_w = ground_z  # by definition

    return (x_w, y_w, z_w)
