"""
PID Controller
==============
Her joint icin PID kontrolor.

Position control'de hata duzeltme icin kullanilir.
Kinematic loop icinde iteratif olarak hata azaltir.

Usage:
    pid = PIDController()
    correction = pid.compute(joint_index, error, dt)
"""

import math
import numpy as np


class PIDController:
    def __init__(self, gains=None):
        """
        Args:
            gains: Dict[joint_name -> {kp, ki, kd}]
        """
        default_gains = {
            'Joint_1': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
            'Joint_2': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
            'Joint_3': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
            'Joint_4': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
            'Joint_5': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
            'Joint_6': {'kp': 1.0, 'ki': 0.0, 'kd': 0.1},
        }

        self._gains = gains if gains else default_gains
        self._integral = {j: 0.0 for j in self._gains.keys()}
        self._prev_error = {j: 0.0 for j in self._gains.keys()}

    def set_gains(self, joint_name, kp, ki, kd):
        """Belirli bir joint icin kazanc ayarla."""
        if joint_name in self._gains:
            self._gains[joint_name] = {'kp': kp, 'ki': ki, 'kd': kd}
            self._integral[joint_name] = 0.0
            self._prev_error[joint_name] = 0.0

    def compute(self, joint_name, error, dt):
        """
        PID ciktisi hesapla.

        Args:
            joint_name: str - Joint adi
            error: float - Pozisyon hatasi (radyan)
            dt: float - Orneklem zamani (saniye)

        Returns:
            float - Duzeltme sinyali
        """
        if joint_name not in self._gains:
            return 0.0

        kp = self._gains[joint_name]['kp']
        ki = self._gains[joint_name]['ki']
        kd = self._gains[joint_name]['kd']

        if dt <= 0:
            return 0.0

        self._integral[joint_name] += error * dt

        derivative = (error - self._prev_error[joint_name]) / dt

        output = kp * error + ki * self._integral[joint_name] + kd * derivative

        self._prev_error[joint_name] = error

        return output

    def compute_vector(self, joint_names, errors, dt):
        """
        Birden fazla joint icin vektorel PID hesaplama.

        Args:
            joint_names: List[str] - Joint isimleri
            errors: List[float] - Hata degerleri
            dt: float - Orneklem zamani

        Returns:
            List[float] - Duzeltme sinyalleri
        """
        return [self.compute(name, err, dt) for name, err in zip(joint_names, errors)]

    def reset(self, joint_name=None):
        """Integral ve oncedeki hatayi sifirla."""
        if joint_name:
            if joint_name in self._integral:
                self._integral[joint_name] = 0.0
                self._prev_error[joint_name] = 0.0
        else:
            for j in self._integral:
                self._integral[j] = 0.0
                self._prev_error[j] = 0.0

    def get_gains(self, joint_name):
        """Joint icin mevcut kazanclari getir."""
        return self._gains.get(joint_name, {})


class IterativePIDController:
    """
    Iteratif PID controller - trajectory boyunca konum hatasini azaltir.
    Her iterasyonda hedef pozisyona daha da yaklasir.
    """

    def __init__(self, max_iterations=5, convergence_threshold=0.001):
        self._pid = PIDController()
        self._max_iterations = max_iterations
        self._convergence_threshold = convergence_threshold
        self._iteration_count = 0

    def compute_corrected_trajectory(self, initial_trajectory, fk, target_pose):
        """
        Iteratif olarak hatayi azaltan duzeltilmis trajectory hesapla.

        Args:
            initial_trajectory: List[List[float]] - [waypoint][joint]
            fk: ForwardKinematics - Ileri kinematik hesaplayici
            target_pose: Pose - Hedef poze

        Returns:
            List[List[float]] - Duzeltilmis waypointler
        """
        corrected = [list(wp) for wp in initial_trajectory]

        for iteration in range(self._max_iterations):
            max_error = 0.0

            for i, waypoint in enumerate(corrected):
                current_pose = fk.compute_pose(waypoint)

                error_x = target_pose.position.x - current_pose.position.x
                error_y = target_pose.position.y - current_pose.position.y
                error_z = target_pose.position.z - current_pose.position.z
                error = math.sqrt(error_x**2 + error_y**2 + error_z**2)

                max_error = max(max_error, error)

                if error > self._convergence_threshold:
                    correction = self._pid.compute_vector(
                        ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6'],
                        [0.001 * error_x, 0.001 * error_y, 0.001 * error_z] * 2,
                        0.01
                    )
                    for j in range(min(len(correction), len(waypoint))):
                        corrected[i][j] += correction[j]

            self._iteration_count += 1
            # self.get_logger().info(f'Iterasyon {iteration+1}: max_hata={max_error:.4f}')

            if max_error < self._convergence_threshold:
                break

        return corrected


if __name__ == '__main__':
    pid = PIDController()

    errors = [0.1, -0.05, 0.02, 0.0, -0.01, 0.0]
    joints = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']

    corrections = pid.compute_vector(joints, errors, 0.01)

    print("PID Duzeltme Sinyalleri:")
    for j, e, c in zip(joints, errors, corrections):
        print(f"  {j}: hata={e:.4f} -> duzeltme={c:.4f}")