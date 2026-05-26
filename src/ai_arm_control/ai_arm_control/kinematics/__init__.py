"""
ai_arm_control.kinematics — Standalone (ROS bağımsız) FK/IK modülü.

Bu paket, sadece numpy kullanarak 6 eksenli kolun ileri ve ters
kinematik hesaplamalarını yapar. Mevcut ROS pipeline'ından bağımsızdır
ve eğitim / doğrulama / test amaçlıdır.

Kullanım:
    from ai_arm_control.kinematics.forward_kinematics import RobotKinematics
    rk = RobotKinematics()
    pos, rpy, T = rk.forward_kinematics([1.5708, 0, 0, 0, 0, 0])
"""

from .forward_kinematics import RobotKinematics  # noqa: F401
