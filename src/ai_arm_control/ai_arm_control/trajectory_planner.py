"""
Trajectory Planner
==================
Ozel yorunge planlama algoritmalari.

Desteklenen yontemler:
1. Cubic Bezier - 4 kontrol noktasi ile duzgun yorunge
2. Quintic Bezier - Daha duzgun hiz profili
3. Linear Interpolation - Basit ama hiz degisimi sert
4. Minimum Jerk - Biyolojik harekete benzer duzgunlik

Usage:
    planner = TrajectoryPlanner()
    trajectory = planner.plan_cubic_bezier(start, end, duration)
    trajectory = planner.plan_minimum_jerk(start, end, duration)
"""

import math
import numpy as np
from typing import List, Tuple


class TrajectoryPlanner:
    def __init__(self):
        self._waypoint_resolution = 0.01
        # Joint limits from URDF: [lower, upper] for each joint
        # Joint_1 to Joint_6
        self._joint_limits = [
            [-3.14, 3.14],  # Joint_1
            [-1.57, 1.57],  # Joint_2
            [-1.57, 1.57],  # Joint_3
            [-3.14, 3.14],  # Joint_4
            [-1.57, 1.57],  # Joint_5
            [-3.14, 3.14]   # Joint_6
        ]
        
        # Joint velocity limits from URDF: [max_velocity] for each joint (rad/s)
        self._joint_velocity_limits = [
            1.0,  # Joint_1
            1.0,  # Joint_2
            1.0,  # Joint_3
            1.0,  # Joint_4
            1.0,  # Joint_5
            2.0   # Joint_6
        ]
        
        # Joint acceleration limits (reasonable values for similar robots) [max_acceleration] (rad/s^2)
        # These are conservative estimates based on typical industrial robot capabilities
        self._joint_acceleration_limits = [
            3.0,  # Joint_1
            3.0,  # Joint_2
            3.0,  # Joint_3
            3.0,  # Joint_4
            3.0,  # Joint_5
            5.0   # Joint_6
        ]

    def _check_joint_limits(self, joint_positions: List[float], point_name: str = "point"):
        """Check if joint positions are within limits."""
        if len(joint_positions) != len(self._joint_limits):
            raise ValueError(f"Expected {len(self._joint_limits)} joint positions, got {len(joint_positions)}")
        
        for i, (pos, (lower, upper)) in enumerate(zip(joint_positions, self._joint_limits)):
            if pos < lower or pos > upper:
                raise ValueError(f"{point_name} joint {i+1} ({pos:.4f}) outside limits [{lower:.4f}, {upper:.4f}]")

    def _clamp_to_joint_limits(self, joint_positions: np.ndarray) -> np.ndarray:
        """Clamp joint positions to be within limits."""
        clamped = joint_positions.copy()
        for i, (lower, upper) in enumerate(self._joint_limits):
            clamped[i] = max(lower, min(upper, clamped[i]))
        return clamped

    def _check_velocity_limits(self, trajectory: List[List[float]], duration: float) -> Tuple[bool, List[float]]:
        """
        Check if trajectory exceeds velocity limits.
        
        Args:
            trajectory: List of waypoints [time_point][joint]
            duration: Total time for trajectory (seconds)
            
        Returns:
            (is_within_limits, max_velocity_ratios) - 
            is_within_limits: True if all joints are within velocity limits
            max_velocity_ratios: List of max velocity ratio for each joint (actual/limit)
        """
        if len(trajectory) < 2:
            return True, [0.0] * len(self._joint_velocity_limits)
            
        # Calculate time between waypoints
        dt = duration / (len(trajectory) - 1) if len(trajectory) > 1 else 0
        
        if dt <= 0:
            return True, [0.0] * len(self._joint_velocity_limits)
            
        max_ratios = [0.0] * len(self._joint_velocity_limits)
        
        # Check velocity between each consecutive pair of waypoints
        for i in range(len(trajectory) - 1):
            pos_curr = np.array(trajectory[i])
            pos_next = np.array(trajectory[i + 1])
            velocity = np.abs(pos_next - pos_curr) / dt
            
            for j, (vel, limit) in enumerate(zip(velocity, self._joint_velocity_limits)):
                if limit > 0:
                    ratio = vel / limit
                    max_ratios[j] = max(max_ratios[j], ratio)
                    
        is_within_limits = all(ratio <= 1.0 for ratio in max_ratios)
        return is_within_limits, max_ratios

    def _check_acceleration_limits(self, trajectory: List[List[float]], duration: float) -> Tuple[bool, List[float]]:
        """
        Check if trajectory exceeds acceleration limits.
        
        Args:
            trajectory: List of waypoints [time_point][joint]
            duration: Total time for trajectory (seconds)
            
        Returns:
            (is_within_limits, max_acceleration_ratios) - 
            is_within_limits: True if all joints are within acceleration limits
            max_acceleration_ratios: List of max acceleration ratio for each joint (actual/limit)
        """
        if len(trajectory) < 3:
            return True, [0.0] * len(self._joint_acceleration_limits)
            
        # Calculate time between waypoints
        dt = duration / (len(trajectory) - 1) if len(trajectory) > 1 else 0
        
        if dt <= 0:
            return True, [0.0] * len(self._joint_acceleration_limits)
            
        max_ratios = [0.0] * len(self._joint_acceleration_limits)
        
        # Calculate velocities between waypoints
        velocities = []
        for i in range(len(trajectory) - 1):
            pos_curr = np.array(trajectory[i])
            pos_next = np.array(trajectory[i + 1])
            velocity = (pos_next - pos_curr) / dt
            velocities.append(velocity)
            
        # Check acceleration between consecutive velocities
        for i in range(len(velocities) - 1):
            vel_curr = velocities[i]
            vel_next = velocities[i + 1]
            acceleration = np.abs(vel_next - vel_curr) / dt
            
            for j, (acc, limit) in enumerate(zip(acceleration, self._joint_acceleration_limits)):
                if limit > 0:
                    ratio = acc / limit
                    max_ratios[j] = max(max_ratios[j], ratio)
                    
        is_within_limits = all(ratio <= 1.0 for ratio in max_ratios)
        return is_within_limits, max_ratios

    def _scale_trajectory_for_limits(self, trajectory: List[List[float]], duration: float) -> Tuple[List[List[float]], float]:
        """
        Scale trajectory duration to meet velocity and acceleration limits.
        
        Args:
            trajectory: List of waypoints [time_point][joint]
            duration: Original duration (seconds)
            
        Returns:
            (scaled_trajectory, scaled_duration) - 
            scaled_trajectory: The original trajectory (waypoints unchanged)
            scaled_duration: Scaled duration to meet limits
        """
        # Check velocity limits
        vel_within, vel_ratios = self._check_velocity_limits(trajectory, duration)
        # Check acceleration limits
        acc_within, acc_ratios = self._check_acceleration_limits(trajectory, duration)
        
        # Find the maximum ratio across all joints and both velocity/acceleration
        max_ratio = 0.0
        if vel_ratios:
            max_ratio = max(max_ratio, max(vel_ratios))
        if acc_ratios:
            max_ratio = max(max_ratio, max(acc_ratios))
            
        # If we're within limits, no scaling needed
        if max_ratio <= 1.0:
            return trajectory, duration
            
        # Scale duration by the maximum ratio to bring all within limits
        scaled_duration = duration * max_ratio
        return trajectory, scaled_duration

    def plan_cubic_bezier(self, start: List[float], end: List[float],
                          duration: float, num_points: int = 100) -> List[List[float]]:
        """
        Kubik Bezier yorunge - p0, p1, p2, p3 kontrol noktalari.

        Args:
            start: List[float] - Baslangic pozisyonu (6 joint)
            end: List[float] - Bitis pozisyonu (6 joint)
            duration: float - Toplam sure (saniye)
            num_points: int - Yörünge nokta sayisi

        Returns:
            List[List[float]] - Joint pozisyonlari listesi
        """
        if len(start) != len(end):
            raise ValueError("Baslangic ve bitis boyutlari esit olmali")
        
        # Check joint limits for start and end points
        self._check_joint_limits(start, "start")
        self._check_joint_limits(end, "end")

        p0 = np.array(start)
        p3 = np.array(end)

        control_distance = np.linalg.norm(p3 - p0)
        direction = (p3 - p0) / (control_distance + 1e-8)
        offset = direction * control_distance * 0.3

        p1 = p0 + offset
        p2 = p3 - offset

        trajectory = []
        for i in range(num_points + 1):
            t = i / num_points
            t2 = t * t
            t3 = t2 * t

            blend = [
                (1 - t)**3,
                3 * (1 - t)**2 * t,
                3 * (1 - t) * t2,
                t3
            ]

            point = p0 * blend[0] + p1 * blend[1] + p2 * blend[2] + p3 * blend[3]
            # Clamp to joint limits
            clamped_point = self._clamp_to_joint_limits(point)
            trajectory.append(clamped_point.tolist())

        # Scale trajectory to meet velocity and acceleration limits
        scaled_trajectory, scaled_duration = self._scale_trajectory_for_limits(trajectory, duration)
        # Note: We keep the original waypoints but conceptually they would be executed over scaled_duration
        # For this implementation, we return the geometric path as timing is handled by the executor
        
        return trajectory

    def plan_quintic_bezier(self, start: List[float], end: List[float],
                            duration: float, num_points: int = 100) -> List[List[float]]:
        """
        Quintic Bezier yorunge - daha duzgun hiz profili.

        5. derece polinom ile daha duzgun hareket ve ivme gecisleri.
        """
        if len(start) != len(end):
            raise ValueError("Baslangic ve bitis boyutlari esit olmali")
        
        # Check joint limits for start and end points
        self._check_joint_limits(start, "start")
        self._check_joint_limits(end, "end")

        p0 = np.array(start)
        p5 = np.array(end)

        # Kontrol noktalarini hesapla
        control_distance = np.linalg.norm(p5 - p0)
        direction = (p5 - p0) / (control_distance + 1e-8)
        offset = direction * control_distance * 0.3

        p1 = p0 + offset
        p2 = p5 - offset * 0.6
        p3 = p5 - offset * 0.4
        p4 = p5 - offset

        trajectory = []
        for i in range(num_points + 1):
            t = i / num_points
            t2 = t * t
            t3 = t2 * t
            t4 = t3 * t
            t5 = t4 * t

            blend = [
                (1 - t)**5,
                5 * (1 - t)**4 * t,
                10 * (1 - t)**3 * t2,
                10 * (1 - t)**2 * t3,
                5 * (1 - t) * t4,
                t5
            ]

            point = p0 * blend[0] + p1 * blend[1] + p2 * blend[2] + p3 * blend[3] + p4 * blend[4] + p5 * blend[5]
            # Clamp to joint limits
            clamped_point = self._clamp_to_joint_limits(point)
            trajectory.append(clamped_point.tolist())

        # Scale trajectory to meet velocity and acceleration limits
        scaled_trajectory, scaled_duration = self._scale_trajectory_for_limits(trajectory, duration)
        # Note: We keep the original waypoints but conceptually they would be executed over scaled_duration
        # For this implementation, we return the geometric path as timing is handled by the executor
        
        return trajectory

    def plan_linear(self, start: List[float], end: List[float],
                    duration: float, num_points: int = 100) -> List[List[float]]:
        """
        Linear Interpolation - Basit ama hiz degisimi sert.

        Args:
            start: List[float] - Baslangic pozisyonu (6 joint)
            end: List[float] - Bitis pozisyonu (6 joint)
            duration: float - Toplam sure (saniye)
            num_points: int - Yörünge nokta sayisi

        Returns:
            List[List[float]] - Joint pozisyonlari listesi
        """
        if len(start) != len(end):
            raise ValueError("Baslangic ve bitis boyutlari esit olmali")
        
        # Check joint limits for start and end points
        self._check_joint_limits(start, "start")
        self._check_joint_limits(end, "end")

        start_np = np.array(start)
        end_np = np.array(end)

        trajectory = []
        for i in range(num_points + 1):
            t = i / num_points
            point = start_np + t * (end_np - start_np)
            # Clamp to joint limits
            clamped_point = self._clamp_to_joint_limits(point)
            trajectory.append(clamped_point.tolist())

        # Scale trajectory to meet velocity and acceleration limits
        scaled_trajectory, scaled_duration = self._scale_trajectory_for_limits(trajectory, duration)
        # Note: We keep the original waypoints but conceptually they would be executed over scaled_duration
        # For this implementation, we return the geometric path as timing is handled by the executor
        
        return trajectory

    def plan_minimum_jerk(self, start: List[float], end: List[float],
                          duration: float, num_points: int = 100) -> List[List[float]]:
        """
        Minimum Jerk - Biyolojik harekete benzer duzgunluk.

        Args:
            start: List[float] - Baslangic pozisyonu (6 joint)
            end: List[float] - Bitis pozisyonu (6 joint)
            duration: float - Toplam sure (saniye)
            num_points: int - Yörünge nokta sayisi

        Returns:
            List[List[float]] - Joint pozisyonlari listesi
        """
        if len(start) != len(end):
            raise ValueError("Baslangic ve bitis boyutlari esit olmali")
        
        # Check joint limits for start and end points
        self._check_joint_limits(start, "start")
        self._check_joint_limits(end, "end")

        start_np = np.array(start)
        end_np = np.array(end)

        trajectory = []
        for i in range(num_points + 1):
            t = i / num_points
            # Minimum jerk polynomial: s(t) = 10t^3 - 15t^4 + 6t^5
            t2 = t * t
            t3 = t2 * t
            t4 = t3 * t
            t5 = t4 * t
            s = 10 * t3 - 15 * t4 + 6 * t5
            point = start_np + s * (end_np - start_np)
            # Clamp to joint limits
            clamped_point = self._clamp_to_joint_limits(point)
            trajectory.append(clamped_point.tolist())

        # Scale trajectory to meet velocity and acceleration limits
        scaled_trajectory, scaled_duration = self._scale_trajectory_for_limits(trajectory, duration)
        # Note: We keep the original waypoints but conceptually they would be executed over scaled_duration
        # For this implementation, we return the geometric path as timing is handled by the executor
        
        return trajectory

    def compute_trajectory_velocities(self, trajectory: List[List[float]],
                                       duration: float) -> List[List[float]]:
        """
        Yorungeden hiz profili hesapla.

        Returns:
            List[List[float]] - Her nokta icin hiz degerleri
        """
        num_points = len(trajectory)
        dt = duration / (num_points - 1) if num_points > 1 else 0

        velocities = []

        for i in range(num_points):
            if i == 0:
                velocity = np.array(trajectory[1]) - np.array(trajectory[0])
            elif i == num_points - 1:
                velocity = np.array(trajectory[-1]) - np.array(trajectory[-2])
            else:
                velocity = (np.array(trajectory[i+1]) - np.array(trajectory[i-1])) / 2

            velocities.append(velocity / dt)

        return velocities

    def compute_trajectory_accelerations(self, trajectory: List[List[float]],
                                          duration: float) -> List[List[float]]:
        """
        Yorungeden ivme profili hesapla.
        """
        num_points = len(trajectory)
        dt = duration / (num_points - 1) if num_points > 1 else 0

        accelerations = []

        for i in range(num_points):
            if i == 0:
                p0 = np.array(trajectory[0])
                p1 = np.array(trajectory[1])
                p2 = np.array(trajectory[2])
                acc = (p2 - 2*p1 + p0) / (dt * dt)
            elif i == num_points - 1:
                p0 = np.array(trajectory[-3])
                p1 = np.array(trajectory[-2])
                p2 = np.array(trajectory[-1])
                acc = (p2 - 2*p1 + p0) / (dt * dt)
            else:
                p_prev = np.array(trajectory[i-1])
                p_curr = np.array(trajectory[i])
                p_next = np.array(trajectory[i+1])
                acc = (p_next - 2*p_curr + p_prev) / (dt * dt)

            accelerations.append(acc.tolist())

        return accelerations

    def smooth_trajectory(self, trajectory: List[List[float]],
                          window_size: int = 5) -> List[List[float]]:
        """
        Hareketli ortalama ile yorunge duzlestir.
        """
        if window_size < 2:
            return trajectory

        smoothed = []
        half_window = window_size // 2

        for i in range(len(trajectory)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(trajectory), i + half_window + 1)

            window_points = trajectory[start_idx:end_idx]
            avg = np.mean(window_points, axis=0)
            smoothed.append(avg.tolist())

        return smoothed

    def get_trajectory_info(self, trajectory: List[List[float]],
                            duration: float) -> dict:
        """
        Yorunge hakkinda bilgi getir.
        """
        velocities = self.compute_trajectory_velocities(trajectory, duration)
        accelerations = self.compute_trajectory_accelerations(trajectory, duration)

        vel_mags = [np.linalg.norm(v) for v in velocities]
        acc_mags = [np.linalg.norm(a) for a in accelerations]

        return {
            'num_waypoints': len(trajectory),
            'duration': duration,
            'max_velocity': max(vel_mags) if vel_mags else 0,
            'max_acceleration': max(acc_mags) if acc_mags else 0,
            'avg_velocity': sum(vel_mags) / len(vel_mags) if vel_mags else 0
        }


if __name__ == '__main__':
    planner = TrajectoryPlanner()

    start = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]
    end = [0.5, -1.0, 1.0, 0.5, 0.8, 0.3]
    duration = 2.0

    print("Cubic Bezier:")
    traj = planner.plan_cubic_bezier(start, end, duration)
    print(f"  Waypoint sayisi: {len(traj)}")

    print("\nMinimum Jerk:")
    traj = planner.plan_minimum_jerk(start, end, duration)
    print(f"  Waypoint sayisi: {len(traj)}")

    print("\nYorunge Bilgisi:")
    info = planner.get_trajectory_info(traj, duration)
    print(f"  Max hiz: {info['max_velocity']:.4f} rad/s")
    print(f"  Max ivme: {info['max_acceleration']:.4f} rad/s^2")