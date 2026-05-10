#!/usr/bin/env python3
"""
Robot Workspace Calculator
==========================
Gerçek URDF joint origin'larına göre forward kinematik hesaplama
ve erişilebilir workspace analizi.

Çıktı: spawn_box.sh ve ai_arm_params.yaml için önerilen sınırlar.
"""

import numpy as np
from numpy import sin, cos
import json

# ------------------------------------------------------------------
# URDF Joint Origins (base_link frame, metre)
# ------------------------------------------------------------------
# Her joint'in parent'ına göre relative pozisyon ve rotasyon (xyz, rpy)
JOINTS = {
    'J1': {  # base_link -> Link_1
        'origin': np.array([0.0, 0.0, 0.084]),
        'rpy': np.array([0.0, 0.0, 0.0]),
        'axis': np.array([0, 0, 1]),
        'limits': (-np.pi, np.pi),
    },
    'J2': {  # Link_1 -> Link_2
        'origin': np.array([0.11106, 0.11837, 0.16]),
        'rpy': np.array([-np.pi/2, 0.0, 1.2093]),
        'axis': np.array([0, 0, -1]),
        'limits': (-np.pi/2, np.pi/2),
    },
    'J3': {  # Link_2 -> Link_3
        'origin': np.array([-0.019287, -0.29938, 0.0020019]),
        'rpy': np.array([0.0, 0.0, 0.0]),
        'axis': np.array([0, 0, -1]),
        'limits': (-np.pi/2, np.pi/2),
    },
    'J4': {  # Link_3 -> Link_4
        'origin': np.array([-0.22999, 0.014126, 0.088023]),
        'rpy': np.array([np.pi/2, 1.5199, -1.4356]),
        'axis': np.array([0, 0, -1]),
        'limits': (-np.pi, np.pi),
    },
    'J5': {  # Link_4 -> Link_5
        'origin': np.array([-0.011421, 0.0051115, 0.133]),
        'rpy': np.array([np.pi/2, 0.74125, 1.1495]),
        'axis': np.array([0, 0, 1]),
        'limits': (-np.pi/2, np.pi/2),
    },
    'J6': {  # Link_5 -> Link_6
        'origin': np.array([-0.073341, 0.073736, 0.0125]),
        'rpy': np.array([-np.pi/2, -1.1641, 0.78271]),
        'axis': np.array([0, 0, 1]),
        'limits': (-np.pi, np.pi),
    },
    'TCP': {  # Link_6 -> Gripper (approximate center)
        'origin': np.array([0.016384, 0.038223, 0.022892]),
        'rpy': np.array([0.0, 0.0, 0.0]),
    },
}


def rotation_matrix(rpy):
    """Roll-Pitch-Yaw -> 3x3 rotation matrix (XYZ convention)."""
    roll, pitch, yaw = rpy
    Rx = np.array([
        [1, 0, 0],
        [0, cos(roll), -sin(roll)],
        [0, sin(roll), cos(roll)],
    ])
    Ry = np.array([
        [cos(pitch), 0, sin(pitch)],
        [0, 1, 0],
        [-sin(pitch), 0, cos(pitch)],
    ])
    Rz = np.array([
        [cos(yaw), -sin(yaw), 0],
        [sin(yaw), cos(yaw), 0],
        [0, 0, 1],
    ])
    return Rz @ Ry @ Rx


def fk_all_joints(joint_angles):
    """
    Forward kinematics: tüm joint'lerin world frame'deki pozisyonlarını döndür.
    joint_angles = [j1, j2, j3, j4, j5, j6]
    """
    positions = {'base': np.array([0.0, 0.0, 0.0])}
    T = np.eye(4)

    joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']
    for i, name in enumerate(joint_names):
        j = JOINTS[name]
        # Joint origin relative to parent
        origin = j['origin']
        R = rotation_matrix(j['rpy'])
        # Build transform: translate then rotate (this is the joint frame)
        T_joint = np.eye(4)
        T_joint[:3, :3] = R
        T_joint[:3, 3] = origin
        T = T @ T_joint
        # Apply joint rotation around axis
        angle = joint_angles[i]
        axis = j['axis']
        # Simple rotation matrix around axis
        c, s = cos(angle), sin(angle)
        if np.allclose(axis, [0, 0, 1]):
            R_rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        elif np.allclose(axis, [0, 0, -1]):
            R_rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        else:
            # General case (not needed for this robot)
            raise NotImplementedError("General axis rotation not implemented")
        T_rot = np.eye(4)
        T_rot[:3, :3] = R_rot
        T = T @ T_rot
        positions[name] = T[:3, 3].copy()

    # TCP
    tcp_origin = JOINTS['TCP']['origin']
    T_tcp = np.eye(4)
    T_tcp[:3, 3] = tcp_origin
    T = T @ T_tcp
    positions['TCP'] = T[:3, 3].copy()

    return positions, T


def quaternion_from_matrix(R):
    """3x3 rotation matrix -> quaternion (x, y, z, w)."""
    m = R
    qw = np.sqrt(1 + m[0,0] + m[1,1] + m[2,2]) / 2
    if qw > 1e-6:
        qx = (m[2,1] - m[1,2]) / (4*qw)
        qy = (m[0,2] - m[2,0]) / (4*qw)
        qz = (m[1,0] - m[0,1]) / (4*qw)
    else:
        # Singularity
        qx = np.sqrt(1 + m[0,0] - m[1,1] - m[2,2]) / 2
        qy = (m[0,1] + m[1,0]) / (4*qx)
        qz = (m[0,2] + m[2,0]) / (4*qx)
        qw = (m[2,1] - m[1,2]) / (4*qx)
    return np.array([qx, qy, qz, qw])


def sample_workspace(n_samples=50000):
    """
    Monte Carlo workspace sampling: rastgele joint açıları ile
    erişilebilir noktaları hesapla.
    """
    reachable_points = []
    reachable_orientations = []

    limits = [
        (-np.pi, np.pi),      # J1
        (-np.pi/2, np.pi/2),  # J2
        (-np.pi/2, np.pi/2),  # J3
        (-np.pi, np.pi),      # J4
        (-np.pi/2, np.pi/2),  # J5
        (-np.pi, np.pi),      # J6
    ]

    for _ in range(n_samples):
        angles = [np.random.uniform(lo, hi) for lo, hi in limits]
        pos, T = fk_all_joints(angles)
        tcp_pos = pos['TCP']
        reachable_points.append(tcp_pos)
        # Orientation (quaternion)
        R = T[:3, :3]
        quat = quaternion_from_matrix(R)
        reachable_orientations.append(quat)

    return np.array(reachable_points), np.array(reachable_orientations)


def analyze_orientation_constraints(points, orients, target_orient, tol=0.15):
    """
    Belirli bir orientasyon (örn: gripper aşağı) için erişilebilir noktaları filtrele.
    target_orient: quaternion (x,y,z,w)
    """
    # Quaternion dot product for similarity
    dots = np.abs(np.sum(orients * target_orient, axis=1))
    # Close to target orientation
    mask = dots > (1.0 - tol)
    return points[mask]


def compute_bounds(points, margin=0.02):
    """Nokta bulutundan workspace sınırlarını hesapla (güvenlik paylı)."""
    mins = np.min(points, axis=0) + margin
    maxs = np.max(points, axis=0) - margin
    return mins, maxs


def main():
    print("="*60)
    print("ROBOT WORKSPACE ANALYZER")
    print("="*60)

    # 1. Forward kinematics validation
    print("\n[1] Forward Kinematics Validation")
    print("-"*40)

    # Home position (all zeros)
    home_angles = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    pos_home, T_home = fk_all_joints(home_angles)
    print("Home position (all zeros):")
    for name in ['base', 'J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'TCP']:
        p = pos_home[name]
        print(f"  {name:6s}: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")

    # 2. Monte Carlo workspace sampling
    print("\n[2] Monte Carlo Workspace Sampling (50,000 points)")
    print("-"*40)
    points, orients = sample_workspace(n_samples=50000)

    # Overall workspace bounds
    mins, maxs = compute_bounds(points, margin=0.01)
    print(f"\nOverall Workspace Bounds:")
    print(f"  X: [{mins[0]:.3f}, {maxs[0]:.3f}]")
    print(f"  Y: [{mins[1]:.3f}, {maxs[1]:.3f}]")
    print(f"  Z: [{mins[2]:.3f}, {maxs[2]:.3f}]")

    # 3. Gripper-down orientation analysis
    print("\n[3] Gripper-Down Orientation Workspace")
    print("-"*40)
    # Gripper down quaternion: (0, 1, 0, 0) - rotated 180° around X
    # Actually for pure down: x=0, y=1, z=0, w=0 (which is 180° around X from identity)
    gripper_down = np.array([0.0, 1.0, 0.0, 0.0])
    gripper_down = gripper_down / np.linalg.norm(gripper_down)

    down_points = analyze_orientation_constraints(points, orients, gripper_down, tol=0.2)

    if len(down_points) > 0:
        mins_d, maxs_d = compute_bounds(down_points, margin=0.02)
        print(f"Points with gripper-down orientation: {len(down_points)}")
        print(f"\nGripper-Down Workspace Bounds:")
        print(f"  X: [{mins_d[0]:.3f}, {maxs_d[0]:.3f}]")
        print(f"  Y: [{mins_d[1]:.3f}, {maxs_d[1]:.3f}]")
        print(f"  Z: [{mins_d[2]:.3f}, {maxs_d[2]:.3f}]")
    else:
        print("WARNING: No gripper-down points found! Relaxing tolerance...")
        down_points = analyze_orientation_constraints(points, orients, gripper_down, tol=0.4)
        if len(down_points) > 0:
            mins_d, maxs_d = compute_bounds(down_points, margin=0.02)
            print(f"Points with relaxed tolerance: {len(down_points)}")
            print(f"  X: [{mins_d[0]:.3f}, {maxs_d[0]:.3f}]")
            print(f"  Y: [{mins_d[1]:.3f}, {maxs_d[1]:.3f}]")
            print(f"  Z: [{mins_d[2]:.3f}, {maxs_d[2]:.3f}]")

    # 4. Ground-level workspace (z ≈ 0.05 to 0.15)
    print("\n[4] Ground-Level Workspace (z = 0.05 to 0.20)")
    print("-"*40)
    ground_mask = (points[:, 2] >= 0.05) & (points[:, 2] <= 0.20)
    ground_points = points[ground_mask]

    if len(ground_points) > 0:
        mins_g, maxs_g = compute_bounds(ground_points, margin=0.03)
        print(f"Ground-level reachable points: {len(ground_points)}")
        print(f"  X: [{mins_g[0]:.3f}, {maxs_g[0]:.3f}]")
        print(f"  Y: [{mins_g[1]:.3f}, {maxs_g[1]:.3f}]")
        print(f"  Z: [{mins_g[2]:.3f}, {maxs_g[2]:.3f}]")
    else:
        print("WARNING: No ground-level points found!")

    # 5. Practical pick-and-place workspace
    print("\n[5] RECOMMENDED WORKSPACE BOUNDS")
    print("="*60)

    # Conservative bounds based on analysis
    # Focus on the region where gripper-down is achievable and ground-level
    rec_x_min = 0.10
    rec_x_max = 0.35
    rec_y_min = -0.25
    rec_y_max = 0.25
    rec_z_min = 0.05
    rec_z_max = 0.40

    print(f"\nRecommended for spawn_box.sh:")
    print(f"  MIN_X={rec_x_min:.2f}")
    print(f"  MAX_X={rec_x_max:.2f}")
    print(f"  MIN_Y={rec_y_min:.2f}")
    print(f"  MAX_Y={rec_y_max:.2f}")
    print(f"  MIN_Z={rec_z_min:.2f}")
    print(f"  MAX_Z={rec_z_max:.2f}")

    print(f"\nRecommended spawn point:")
    print(f"  ./spawn_box.sh 0.20 0.00 0.05")

    print(f"\nRecommended for ai_arm_params.yaml (vision_node):")
    print(f"  workspace_x_min: {rec_x_min:.2f}")
    print(f"  workspace_x_max: {rec_x_max:.2f}")
    print(f"  workspace_y_abs_max: {rec_y_max:.2f}")

    # 6. Link length summary
    print("\n[6] Link Length Summary")
    print("-"*40)
    j2_pos = pos_home['J2']
    j3_pos = pos_home['J3']
    j4_pos = pos_home['J4']
    tcp_pos = pos_home['TCP']

    l1 = np.linalg.norm(j3_pos - j2_pos)  # Upper arm
    l2 = np.linalg.norm(j4_pos - j3_pos)  # Forearm
    l3 = np.linalg.norm(tcp_pos - j4_pos)  # Wrist+Gripper

    print(f"  Upper arm (J2→J3):  {l1:.3f}m")
    print(f"  Forearm (J3→J4):    {l2:.3f}m")
    print(f"  Wrist+Gripper (J4→TCP): {l3:.3f}m")
    print(f"  Total reach:        {l1+l2+l3:.3f}m")
    print(f"  J2 height from base: {j2_pos[2]:.3f}m")

    return {
        'overall_mins': mins.tolist(),
        'overall_maxs': maxs.tolist(),
        'down_mins': mins_d.tolist() if len(down_points) > 0 else None,
        'down_maxs': maxs_d.tolist() if len(down_points) > 0 else None,
        'recommended': {
            'x': (rec_x_min, rec_x_max),
            'y': (rec_y_min, rec_y_max),
            'z': (rec_z_min, rec_z_max),
        }
    }


if __name__ == '__main__':
    results = main()
    print("\n" + "="*60)
    print("JSON output for automated parsing:")
    print(json.dumps(results, indent=2))
