"""
Red box grasp validation utilities.

The functions here intentionally use the URDF joint transforms and STL mesh
vertices instead of hand-tuned constants. They provide a repeatable way to
prove the grasp z offset, gripper span math, and workspace sample targets used
by the red-box pick scenario.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from ai_arm_control.gripper_calculator import joint_angle_to_span, span_to_joint_angle


BOX_SIZE_M = 0.05
DEFAULT_SAFETY_MARGIN_M = 0.005
DEFAULT_GRIP_COMPRESSION_M = 0.002
GROUND_PLANE_Z_M = 0.025
APPROACH_Z_OFFSET_M = 0.20


@dataclass(frozen=True)
class JointGeometry:
    name: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass(frozen=True)
class GraspMathReport:
    box_size_m: float
    open_span_m: float
    grasp_span_m: float
    open_theta_rad: float
    grasp_theta_rad: float
    recovered_grasp_span_m: float
    gripper_tip_offset_m: float
    grasp_z_m: float
    hover_z_m: float
    lift_z_m: float


def repository_root() -> Path:
    """Return the workspace root for source-tree execution."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "src" / "my_robot_description").exists():
            return parent
    return current.parents[3]


def robot_description_root(root: Path | None = None) -> Path:
    """Return the my_robot_description package root."""
    base = repository_root() if root is None else Path(root)
    source_path = base / "src" / "my_robot_description"
    if source_path.exists():
        return source_path

    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        if not prefix:
            continue
        share_path = Path(prefix) / "share" / "my_robot_description"
        if share_path.exists():
            return share_path

    install_path = base / "install" / "my_robot_description" / "share" / "my_robot_description"
    if install_path.exists():
        return install_path

    return source_path


def _parse_vector(text: str) -> np.ndarray:
    return np.array([float(value) for value in text.split()], dtype=float)


def load_gripper_joint_geometry(root: Path | None = None) -> dict[str, JointGeometry]:
    """Read gripper joint origins, axes, and limits from URDF."""
    urdf_dir = robot_description_root(root) / "urdf"
    urdf_path = urdf_dir / "my_robot.urdf"
    if not urdf_path.exists():
        urdf_path = urdf_dir / "my_robot.urdf.xacro"
    tree = ET.parse(urdf_path)
    joints: dict[str, JointGeometry] = {}

    for joint in tree.getroot().iter("joint"):
        name = joint.attrib.get("name", "")
        if name not in {"Gripper_joint1", "Gripper_joint2"}:
            continue

        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        if origin is None or axis is None or limit is None:
            continue

        joints[name] = JointGeometry(
            name=name,
            origin_xyz=_parse_vector(origin.attrib["xyz"]),
            origin_rpy=_parse_vector(origin.attrib["rpy"]),
            axis=_parse_vector(axis.attrib["xyz"]),
            lower=float(limit.attrib["lower"]),
            upper=float(limit.attrib["upper"]),
        )

    if set(joints) != {"Gripper_joint1", "Gripper_joint2"}:
        raise ValueError("URDF must define both gripper joints")
    return joints


def load_stl_vertices(path: Path) -> np.ndarray:
    """Load binary or ASCII STL vertices into an Nx3 array."""
    data = path.read_bytes()
    vertices: list[tuple[float, float, float]] = []

    if len(data) >= 84:
        triangle_count = struct.unpack("<I", data[80:84])[0]
        expected_size = 84 + triangle_count * 50
        if expected_size == len(data):
            offset = 84
            for _ in range(triangle_count):
                offset += 12  # normal
                for _ in range(3):
                    vertices.append(struct.unpack("<fff", data[offset:offset + 12]))
                    offset += 12
                offset += 2
            return np.asarray(vertices, dtype=float)

    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0] == "vertex":
            vertices.append(tuple(float(value) for value in parts[1:]))

    if not vertices:
        raise ValueError(f"No STL vertices found in {path}")
    return np.asarray(vertices, dtype=float)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp, sr * cp, cr * cp],
    ])


def _rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def transform_finger_mesh_to_link6(
    vertices: np.ndarray,
    joint: JointGeometry,
    theta: float,
) -> np.ndarray:
    """Transform a finger mesh from child-link frame into Link_6 frame."""
    transform = _rpy_to_matrix(joint.origin_rpy) @ _rz(theta * joint.axis[2])
    return joint.origin_xyz + (transform @ vertices.T).T


def transformed_gripper_meshes(
    theta: float,
    root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return gripper finger vertices in Link_6 frame for a shared joint angle."""
    description = robot_description_root(root)
    joints = load_gripper_joint_geometry(root)
    mesh_dir = description / "meshes"
    finger1 = load_stl_vertices(mesh_dir / "Gripper_link1.STL")
    finger2 = load_stl_vertices(mesh_dir / "Gripper_link2.STL")

    return (
        transform_finger_mesh_to_link6(finger1, joints["Gripper_joint1"], theta),
        transform_finger_mesh_to_link6(finger2, joints["Gripper_joint2"], theta),
    )


def compute_contact_z_offset(
    object_width_m: float = BOX_SIZE_M,
    grasp_span_m: float | None = None,
    root: Path | None = None,
    z_resolution_m: float = 0.001,
) -> float:
    """
    Estimate the Link_6-to-contact z offset from mesh geometry.

    For the down-facing grasp orientation used by the coordinator, positive
    Link_6-local z points toward the object. The chosen slice is where the
    opposing inner finger surfaces match the object width most closely while
    both finger meshes overlap in x.
    """
    span = (
        max(0.0, object_width_m - DEFAULT_GRIP_COMPRESSION_M)
        if grasp_span_m is None
        else grasp_span_m
    )
    theta = span_to_joint_angle(span)
    finger1, finger2 = transformed_gripper_meshes(theta, root)

    z_min = max(float(finger1[:, 2].min()), float(finger2[:, 2].min()))
    z_max = min(float(finger1[:, 2].max()), float(finger2[:, 2].max()))
    best: tuple[float, float] | None = None

    z = z_min
    while z <= z_max:
        next_z = z + z_resolution_m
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
        error = abs(gap - object_width_m)
        center_z = z - z_resolution_m / 2.0
        if best is None or error < best[0]:
            best = (error, center_z)

    if best is None:
        raise ValueError("Could not find an overlapping gripper contact slice")
    return best[1]


def compute_red_box_grasp_report(
    gripper_tip_offset_m: float | None = None,
    root: Path | None = None,
) -> GraspMathReport:
    """Compute the numeric proof values for the 5 cm red-box scenario."""
    open_span = BOX_SIZE_M + DEFAULT_SAFETY_MARGIN_M
    grasp_span = max(0.0, BOX_SIZE_M - DEFAULT_GRIP_COMPRESSION_M)
    tip_offset = (
        compute_contact_z_offset(BOX_SIZE_M, grasp_span, root)
        if gripper_tip_offset_m is None
        else gripper_tip_offset_m
    )
    grasp_z = GROUND_PLANE_Z_M + BOX_SIZE_M / 2.0 + tip_offset

    return GraspMathReport(
        box_size_m=BOX_SIZE_M,
        open_span_m=open_span,
        grasp_span_m=grasp_span,
        open_theta_rad=span_to_joint_angle(open_span),
        grasp_theta_rad=span_to_joint_angle(grasp_span),
        recovered_grasp_span_m=joint_angle_to_span(span_to_joint_angle(grasp_span)),
        gripper_tip_offset_m=tip_offset,
        grasp_z_m=grasp_z,
        hover_z_m=grasp_z + APPROACH_Z_OFFSET_M,
        lift_z_m=grasp_z + APPROACH_Z_OFFSET_M,
    )


def workspace_sample_points() -> list[tuple[float, float, float]]:
    """Representative red-box spawn points inside the configured vision workspace."""
    return [
        (0.10, -0.20, 0.05),
        (0.10, 0.20, 0.05),
        (0.225, 0.0, 0.05),
        (0.35, -0.20, 0.05),
        (0.35, 0.20, 0.05),
        (0.20, -0.10, 0.05),
        (0.20, 0.10, 0.05),
    ]


def main() -> None:
    report = compute_red_box_grasp_report()
    print("Red box grasp validation")
    print(f"box_size_m={report.box_size_m:.3f}")
    print(f"open_span_m={report.open_span_m:.3f}")
    print(f"grasp_span_m={report.grasp_span_m:.3f}")
    print(f"open_theta_rad={report.open_theta_rad:.6f}")
    print(f"grasp_theta_rad={report.grasp_theta_rad:.6f}")
    print(f"gripper_tip_offset_m={report.gripper_tip_offset_m:.6f}")
    print(f"grasp_z_m={report.grasp_z_m:.6f}")
    print(f"hover_z_m={report.hover_z_m:.6f}")
    print(f"lift_z_m={report.lift_z_m:.6f}")


if __name__ == "__main__":
    main()
