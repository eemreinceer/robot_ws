"""
Collision Checker
=================
Robot yorungesinde carpisma kontrolu.

Ozellikler:
- Simple AABB (Axis-Aligned Bounding Box) kontrolu
- Sphere-based collision detection
- Robot link bounding box'lari
- Ortam obstacle'lari ile kontrol

Usage:
    cc = CollisionChecker()
    is_collision = cc.check_collision(joint_positions, obstacles)
    safe_path = cc.find_collision_free_path(trajectory, obstacles)
"""

import math
import numpy as np
from typing import List, Tuple, Optional
from geometry_msgs.msg import Pose, PoseStamped


class BoundingBox:
    """3D axis-aligned bounding box."""

    def __init__(self, min_point: List[float], max_point: List[float]):
        self.min = np.array(min_point)
        self.max = np.array(max_point)

    def contains(self, point: np.ndarray) -> bool:
        """Nokta kutu icinde mi?"""
        return np.all(point >= self.min) and np.all(point <= self.max)

    def intersects(self, other: 'BoundingBox') -> bool:
        """Iki kutu kesisiyor mu?"""
        return (np.any(self.max >= other.min) and np.any(self.min <= other.max))

    def volume(self) -> float:
        """Kutu hacmi."""
        return np.prod(self.max - self.min)

    def center(self) -> np.ndarray:
        """Kutu merkezi."""
        return (self.min + self.max) / 2


class Sphere:
    """3D sphere for collision detection."""

    def __init__(self, center: List[float], radius: float):
        self.center = np.array(center)
        self.radius = radius

    def contains(self, point: np.ndarray) -> bool:
        """Nokta kure icinde mi?"""
        return np.linalg.norm(point - self.center) <= self.radius

    def intersects(self, other: 'Sphere') -> bool:
        """Iki kure kesisiyor mu?"""
        distance = np.linalg.norm(self.center - other.center)
        return distance <= (self.radius + other.radius)

    def intersects_box(self, box: BoundingBox) -> bool:
        """Kure ve kutu kesisiyor mu?"""
        closest = np.maximum(box.min, np.minimum(self.center, box.max))
        return np.linalg.norm(closest - self.center) <= self.radius


class RobotLink:
    """Robot link bounding box bilgisi."""

    def __init__(self, name: str, box: BoundingBox, parent_joint: int):
        self.name = name
        self.box = box
        self.parent_joint = parent_joint

    def update_position(self, position: np.ndarray):
        """Link pozisyonunu guncelle."""
        center = self.box.center
        self.box.min = position - (center - self.box.min)
        self.box.max = position + (self.box.max - center)


class CollisionChecker:
    LINK_BOUNDS = {
        'base_link': BoundingBox([-0.1, -0.1, -0.1], [0.1, 0.1, 0.2]),
        'Link_1': BoundingBox([-0.08, -0.08, 0.0], [0.08, 0.08, 0.35]),
        'Link_2': BoundingBox([-0.06, -0.06, 0.0], [0.06, 0.06, 0.4]),
        'Link_3': BoundingBox([-0.05, -0.05, 0.0], [0.05, 0.05, 0.35]),
        'Link_4': BoundingBox([-0.04, -0.04, 0.0], [0.04, 0.04, 0.25]),
        'Link_5': BoundingBox([-0.03, -0.03, 0.0], [0.03, 0.03, 0.15]),
        'Link_6': BoundingBox([-0.03, -0.03, 0.0], [0.03, 0.03, 0.1]),
    }

    def __init__(self):
        from ai_arm_control.forward_kinematics import ForwardKinematics
        self._fk = ForwardKinematics()
        self._obstacles = []
        self._workspace_limits = {
            'x_min': -1.0, 'x_max': 1.0,
            'y_min': -1.0, 'y_max': 1.0,
            'z_min': -0.5, 'z_max': 1.0
        }

    def add_obstacle(self, box: BoundingBox, name: str = ""):
        """Obstacle ekle."""
        self._obstacles.append({'box': box, 'name': name})

    def clear_obstacles(self):
        """Tum obstacle'lari temizle."""
        self._obstacles.clear()

    def check_collision(self, joint_positions: List[float],
                        check_workspace: bool = True) -> Tuple[bool, str]:
        """
        Verilen joint pozisyonlarinda carpisma kontrolu yap.

        Args:
            joint_positions: List[float] - 6 joint acisi
            check_workspace: bool - Workspace sinirlari kontrol edilsin mi

        Returns:
            (bool, str) - (carpisma_var_mi, aciklama)
        """
        if len(joint_positions) != 6:
            return True, "Yanlis joint sayisi"

        current_pose = self._fk.compute_pose(joint_positions)
        ee_pos = np.array([
            current_pose.position.x,
            current_pose.position.y,
            current_pose.position.z
        ])

        if check_workspace:
            ws = self._workspace_limits
            if (ee_pos[0] < ws['x_min'] or ee_pos[0] > ws['x_max'] or
                ee_pos[1] < ws['y_min'] or ee_pos[1] > ws['y_max'] or
                ee_pos[2] < ws['z_min'] or ee_pos[2] > ws['z_max']):
                return True, f"Workspace disi: {ee_pos}"

        for i in range(6):
            try:
                partial_pose = self._fk.compute_pose(joint_positions[:i+1])
                link_pos = np.array([
                    partial_pose.position.x,
                    partial_pose.position.y,
                    partial_pose.position.z
                ])

                link_name = f'Link_{i+1}' if i < 6 else 'Link_6'
                if link_name in self.LINK_BOUNDS:
                    link_box = self.LINK_BOUNDS[link_name]
                    translated_box = BoundingBox(
                        link_pos + link_box.min,
                        link_pos + link_box.max
                    )

                    for obs in self._obstacles:
                        if translated_box.intersects(obs['box']):
                            return True, f"Obstacle carpismasi: {obs['name']}"
            except:
                pass

        return False, "Guvenli"

    def check_trajectory_collision(self, trajectory: List[List[float]],
                                     check_workspace: bool = True) -> Tuple[bool, int]:
        """
        Tüm yorunge boyunca carpisma kontrolu yap.

        Returns:
            (bool, int) - (carpisma_var_mi, carpisma_indeksi)
        """
        for i, waypoint in enumerate(trajectory):
            has_collision, _ = self.check_collision(waypoint, check_workspace)
            if has_collision:
                return True, i

        return False, -1

    def find_collision_free_path(self, start: List[float], end: List[float],
                                   obstacles: List[BoundingBox],
                                   max_attempts: int = 10) -> Optional[List[List[float]]]:
        """
        Carpismasiz yol bul - basit deneme yanilma yontemi.

        Not: Basit implementasyon. Gercek uygulamada
        RRT-Connect gibi algoritmalar kullanilir.

        Args:
            start: List[float] - Baslangic joint pozisyonu
            end: List[float] - Bitis joint pozisyonu
            obstacles: List[BoundingBox] - Engel listesi
            max_attempts: int - Maksimum deneme sayisi

        Returns:
            List[List[float]] veya None
        """
        self.clear_obstacles()
        for obs in obstacles:
            self.add_obstacle(obs)

        from ai_arm_control.trajectory_planner import TrajectoryPlanner
        planner = TrajectoryPlanner()

        for attempt in range(max_attempts):
            if attempt == 0:
                trajectory = planner.plan_linear(start, end)
            elif attempt == 1:
                trajectory = planner.plan_minimum_jerk(start, end, 2.0)
            else:
                alpha = 0.5 + (attempt / max_attempts) * 0.5
                perturbed_end = [
                    end[j] + np.random.uniform(-alpha, alpha) for j in range(6)
                ]
                trajectory = planner.plan_cubic_bezier(start, perturbed_end, 2.0)

            has_collision, idx = self.check_trajectory_collision(trajectory)

            if not has_collision:
                self.clear_obstacles()
                return trajectory

        self.clear_obstacles()
        return None

    def compute_clearance(self, joint_positions: List[float],
                          num_directions: int = 8) -> float:
        """
        En yakin obstacle'a olan mesafeyi hesapla.

        Returns:
            float - Minimum mesafe (metre)
        """
        current_pose = self._fk.compute_pose(joint_positions)
        ee_pos = np.array([
            current_pose.position.x,
            current_pose.position.y,
            current_pose.position.z
        ])

        min_distance = float('inf')

        for obs in self._obstacles:
            obs_center = obs.box.center()
            distance = np.linalg.norm(ee_pos - obs_center) - obs.box.volume()**(1/3)
            min_distance = min(min_distance, distance)

        return min_distance if min_distance != float('inf') else 0.0

    def get_workspace_bounds(self) -> dict:
        """Workspace sinirlarini getir."""
        return self._workspace_limits.copy()

    def set_workspace_limits(self, x_min: float, x_max: float,
                              y_min: float, y_max: float,
                              z_min: float, z_max: float):
        """Workspace sinirlarini ayarla."""
        self._workspace_limits = {
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'z_min': z_min, 'z_max': z_max
        }


if __name__ == '__main__':
    cc = CollisionChecker()

    test_positions = [0.0, -1.57, 1.57, 0.0, 1.57, 0.0]
    collision, msg = cc.check_collision(test_positions)
    print(f"Test pozisyon: carpisma={collision}, mesaj={msg}")

    obs1 = BoundingBox([0.3, 0.0, 0.0], [0.4, 0.2, 0.3])
    cc.add_obstacle(obs1, "red_box")

    collision, msg = cc.check_collision(test_positions)
    print(f"Obstacle ile: carpisma={collision}, mesaj={msg}")

    print(f"Workspace: {cc.get_workspace_bounds()}")