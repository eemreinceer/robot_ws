"""
Forward Kinematics — ROS Adapter
=================================
6-DOF robot arm FK için ROS-uyumlu API katmanı.

Bu modül **drop-in adapter**'dır — public API'yi eski sürümle birebir
uyumlu tutar (geometry_msgs.Pose dönüşü dahil). Tüm matematik
'ai_arm_control.kinematics.RobotKinematics' motorunda yapılır.

Public API (unchanged):
  fk.compute_pose(joints)           -> geometry_msgs.msg.Pose
  fk.compute_all_transforms(joints) -> list[7] of 4×4 np.ndarray
                                       (Link_1..Link_6 + TCP frame)
  fk.JOINT_DATA                     -> class attribute (geriye-uyum)
"""
import numpy as np
from geometry_msgs.msg import Pose

from ai_arm_control.kinematics.forward_kinematics import (
    RobotKinematics,
    _JOINT_PARAMS,
)
from ai_arm_control.kinematics_utils import rotation_to_quaternion


# Geriye-uyumluluk için module-level sabit. Eski sürümde de aynıydı.
# Link_6 origin'inden TCP'ye yerel Z ekseni boyunca ofset.
_TCP_Z_OFFSET = 0.132


class ForwardKinematics:
    """ROS-uyumlu FK adapter — eski API'yi yeni motorla servis eder.

    Internal motor (RobotKinematics) saf numpy üzerinde çalışır;
    bu adapter sadece girdi/çıktıyı ROS mesaj formatına çevirir.
    """

    # Eski sürümde public class-attribute'tu; dış kullanım yok ama
    # geriye-uyum için korunuyor (örnek: introspection / debug).
    JOINT_DATA = [
        {
            "xyz":  list(jp["xyz"]),
            "rpy":  list(jp["rpy"]),
            "axis": list(jp["axis"]),
        }
        for jp in _JOINT_PARAMS
    ]

    def __init__(self):
        # Motor ucuz değil (6 sabit dönüşüm hesaplar) — bir kez yarat,
        # tüm çağrılarda yeniden kullan.
        self._engine = RobotKinematics()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def compute_pose(self, joint_positions) -> Pose:
        """6 eklem açısı ver → TCP pozunu ROS Pose mesajı olarak döndür.

        TCP, Link_6 origin'inin yerel +Z ekseninde 0.132 m ileride
        (URDF'deki fixed `Link_6_to_tcp` joint).
        """
        if len(joint_positions) != 6:
            raise ValueError(
                f"Expected 6 joint positions, got {len(joint_positions)}"
            )

        q = np.asarray(joint_positions, dtype=np.float64)
        position, _, T_tcp = self._engine.forward_kinematics(
            q, check_limits=False
        )

        pose = Pose()
        pose.position.x = float(position[0])
        pose.position.y = float(position[1])
        pose.position.z = float(position[2])

        # Quaternion eski sürümle birebir aynı yardımcıdan üretiliyor.
        q_quat = rotation_to_quaternion(T_tcp[:3, :3])
        pose.orientation.x = q_quat[0]
        pose.orientation.y = q_quat[1]
        pose.orientation.z = q_quat[2]
        pose.orientation.w = q_quat[3]
        return pose

    def compute_all_transforms(self, joint_positions) -> list:
        """7 ardışık 4×4 homojen dönüşüm döndürür.

        Indices 0-5 : world → Link_i frame (her eklem dönüşünden sonra)
        Index 6     : world → tcp frame  (Link_6 + 0.132 m yerel Z ofseti)
        """
        if len(joint_positions) != 6:
            raise ValueError(
                f"Expected 6 joint positions, got {len(joint_positions)}"
            )
        q = np.asarray(joint_positions, dtype=np.float64)
        return self._engine.get_link_transforms(q)
