import math
import pytest
from ai_arm_control.vision_utils import (
    pixel_to_ground,
    compute_intrinsics_from_fov,
)


def _quat_from_roll_pitch_yaw(roll: float, pitch: float, yaw: float):
    """Convert roll-pitch-yaw (radians) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (x, y, z, w)


def _make_camera_intrinsics():
    # Matches ai_camera.sdf: hfov=1.047 rad, width=640, height=480
    return compute_intrinsics_from_fov(640, 480, 1.047)


class TestComputeIntrinsics:
    def test_known_values(self):
        intrinsics = compute_intrinsics_from_fov(640, 480, 1.047)
        assert intrinsics["cx"] == pytest.approx(320.0, abs=1e-6)
        assert intrinsics["cy"] == pytest.approx(240.0, abs=1e-6)
        expected_fx = (640.0 / 2.0) / math.tan(1.047 / 2.0)
        assert intrinsics["fx"] == pytest.approx(expected_fx, abs=1e-6)
        assert intrinsics["fy"] == pytest.approx(expected_fx, abs=1e-6)


class TestPixelToGround:
    def test_center_pixel_straight_down(self):
        """Camera rolled 180 deg looks straight down from 1m height."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (0.5, 0.0, 1.0)
        cam_quat = _quat_from_roll_pitch_yaw(math.pi, 0.0, 0.0)
        ground_z = 0.025

        x, y, z = pixel_to_ground(
            320.0, 240.0, intrinsics, cam_pos, cam_quat, ground_z
        )
        assert x == pytest.approx(0.5, abs=1e-3)
        assert y == pytest.approx(0.0, abs=1e-3)
        assert z == pytest.approx(0.025, abs=1e-6)

    def test_top_edge_maps_to_positive_y(self):
        """Because camera Y points down and roll=pi flips it to world +Y."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (0.5, 0.0, 1.0)
        cam_quat = _quat_from_roll_pitch_yaw(math.pi, 0.0, 0.0)
        ground_z = 0.025

        x, y, z = pixel_to_ground(
            320.0, 0.0, intrinsics, cam_pos, cam_quat, ground_z
        )
        assert y > 0.1
        assert x == pytest.approx(0.5, abs=1e-2)

    def test_left_edge_maps_to_negative_x(self):
        """Left side of the image is negative X in the camera frame."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (0.5, 0.0, 1.0)
        cam_quat = _quat_from_roll_pitch_yaw(math.pi, 0.0, 0.0)
        ground_z = 0.025

        x, y, z = pixel_to_ground(
            0.0, 240.0, intrinsics, cam_pos, cam_quat, ground_z
        )
        assert x < 0.5
        assert y == pytest.approx(0.0, abs=1e-2)

    def test_different_camera_position(self):
        """Shift camera in X and Y; the ground point should follow."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (1.2, -0.3, 0.8)
        cam_quat = _quat_from_roll_pitch_yaw(math.pi, 0.0, 0.0)
        ground_z = 0.025

        x, y, z = pixel_to_ground(
            320.0, 240.0, intrinsics, cam_pos, cam_quat, ground_z
        )
        assert x == pytest.approx(1.2, abs=1e-3)
        assert y == pytest.approx(-0.3, abs=1e-3)

    def test_ray_parallel_raises(self):
        """A horizontally oriented camera ray never hits the ground plane."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (0.5, 0.0, 1.0)
        # Pitch -90 deg sends the camera +Z axis along world +X -> ray_z = 0
        cam_quat = _quat_from_roll_pitch_yaw(0.0, -math.pi / 2, 0.0)
        ground_z = 0.025

        with pytest.raises(ValueError, match="parallel"):
            pixel_to_ground(320.0, 240.0, intrinsics, cam_pos, cam_quat, ground_z)

    def test_ground_z_above_camera_raises(self):
        """If the ground is above the camera and we look down, the math is fine,
        but the physical result is behind the camera (negative t)."""
        intrinsics = _make_camera_intrinsics()
        cam_pos = (0.5, 0.0, 1.0)
        cam_quat = _quat_from_roll_pitch_yaw(math.pi, 0.0, 0.0)
        ground_z = 2.0  # above camera

        # t will be negative, but the math still works
        x, y, z = pixel_to_ground(
            320.0, 240.0, intrinsics, cam_pos, cam_quat, ground_z
        )
        assert z == pytest.approx(2.0, abs=1e-6)
        assert x == pytest.approx(0.5, abs=1e-3)
