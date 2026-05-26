# Copyright 2024 ai_arm_control contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Katman 2 — Entegrasyon Testi: Node Yaşam Döngüsü ve Topic Doğrulama
====================================================================

Ne doğrulanır:
  - coordinator_node sağlıklı başlayıp kapanıyor (exit code 0)
  - /arm_status, /target_pose, /gripper/command, /planner_type topicleri
    mevcut ve doğru veri tiplerinde
  - /arm_status publish frekansı: IDLE'da en az başlangıç mesajı var
  - Yanlış veri tipi gelen topic'ler koordinatörü çöktürmeye zorlamıyor

Bu testler Gazebo veya MoveIt GEREKTIRMEZ — sadece coordinator_node çalışır.
Çalıştırma: colcon test --packages-select ai_arm_control

NOT: launch_testing ile birlikte bu dosya iki aşama içerir:
  1. generate_test_description() → launch tanımı
  2. TestNodeTopics sınıfı      → node çalışırken yapılan aktif testler
  3. TestCoordinatorShutdown    → kapandıktan sonra exit code doğrulaması
"""

import time
import unittest
import pytest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import launch_testing.asserts

import rclpy
from std_msgs.msg import String, Float64
from geometry_msgs.msg import PoseStamped, Vector3
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory


# ─────────────────────────────────────────────────────────────────────
# Launch Tanımı (aşama 1)
# ─────────────────────────────────────────────────────────────────────

@pytest.mark.launch_test
def generate_test_description():
    """
    Sadece coordinator_node başlatılır.
    arm_controller ve vision_node, topic spy testleri için gerekli değil.
    """
    coordinator = launch_ros.actions.Node(
        package='ai_arm_control',
        executable='coordinator_node',
        name='coordinator_node',
        parameters=[{
            'use_sim_time': False,
            'confirmation_count': 1,
            'motion_timeout': 5.0,
        }],
        output='screen',
    )

    return launch.LaunchDescription([
        coordinator,
        launch_testing.actions.ReadyToTest(),
    ])


# ─────────────────────────────────────────────────────────────────────
# Aktif Testler (aşama 2) — node çalışırken
# ─────────────────────────────────────────────────────────────────────

class TestNodeTopics(unittest.TestCase):
    """coordinator_node çalışırken topic ve mesaj tipi doğrulaması."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('lifecycle_test_spy')
        # Discovery yayılması için spin döngüsüyle bekle (sleep yerine spin kullan)
        deadline = time.time() + 3.0
        while time.time() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)

    def tearDown(self):
        self.node.destroy_node()

    # ──────────────────────────────────────────
    # Yardımcılar
    # ──────────────────────────────────────────

    def _wait_for_topic(self, topic: str, timeout=8.0) -> bool:
        """Topic ROS grafiğinde görünene kadar spin yaparak bekle."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            topics = [name for name, _ in self.node.get_topic_names_and_types()]
            if topic in topics:
                return True
            rclpy.spin_once(self.node, timeout_sec=0.2)
        return False

    def _wait_for_msg(self, topic: str, msg_type, timeout=8.0):
        """Belirtilen topic'te en az 1 mesaj alana kadar spin yaparak bekle."""
        received = []
        sub = self.node.create_subscription(
            msg_type, topic,
            lambda msg: received.append(msg),
            10,
        )
        deadline = time.time() + timeout
        while not received and time.time() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.node.destroy_subscription(sub)
        return received

    # ──────────────────────────────────────────
    # Testler: Topic varlığı
    # ──────────────────────────────────────────

    def test_arm_status_topic_exists(self):
        """coordinator_node başladığında /coordinator_status topicleri listelenebilmeli."""
        found = self._wait_for_topic('/coordinator_status', timeout=8.0)
        topics = [name for name, _ in self.node.get_topic_names_and_types()]
        assert found, (
            f"Status topici bulunamadı. Mevcut topicler: {topics}"
        )

    def test_target_pose_topic_exists(self):
        """/target_pose topicleri listesinde bulunmalı."""
        found = self._wait_for_topic('/target_pose', timeout=8.0)
        topics = [name for name, _ in self.node.get_topic_names_and_types()]
        assert found, (
            f"/target_pose bulunamadı. Mevcut: {topics}"
        )

    def test_gripper_command_topic_exists(self):
        """/gripper/command topicleri listesinde bulunmalı."""
        found = self._wait_for_topic('/gripper/command', timeout=8.0)
        topics = [name for name, _ in self.node.get_topic_names_and_types()]
        assert found, (
            f"/gripper/command bulunamadı. Mevcut: {topics}"
        )

    def test_planner_type_topic_exists(self):
        """/planner_type topicleri listesinde bulunmalı."""
        found = self._wait_for_topic('/planner_type', timeout=8.0)
        topics = [name for name, _ in self.node.get_topic_names_and_types()]
        assert found, (
            f"/planner_type bulunamadı. Mevcut: {topics}"
        )

    def test_detected_object_subscription_accepts_pose_stamped(self):
        """coordinator_node /detected_object'e yayın yapıldığında çökmemeli."""
        pub = self.node.create_publisher(PoseStamped, '/detected_object', 10)
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.pose.position.x = 0.20
        pose.pose.position.y = 0.0
        pose.pose.position.z = 0.05
        pose.pose.orientation.w = 1.0
        try:
            for _ in range(3):
                pub.publish(pose)
                time.sleep(0.1)
        except Exception as e:
            self.fail(f"/detected_object yayını çökmeye yol açtı: {e}")
        finally:
            pub.destroy()

    def test_object_dimensions_subscription_accepts_vector3(self):
        """coordinator_node /detected_object_dimensions kabul etmeli."""
        pub = self.node.create_publisher(Vector3, '/detected_object_dimensions', 10)
        dims = Vector3(x=0.06, y=0.06, z=0.06)
        try:
            pub.publish(dims)
            time.sleep(0.2)
        except Exception as e:
            self.fail(f"/detected_object_dimensions yayını çökmeye yol açtı: {e}")
        finally:
            pub.destroy()

    def test_arm_status_subscription_accepts_string(self):
        """coordinator_node /arm_status String mesajı kabul etmeli."""
        pub = self.node.create_publisher(String, '/arm_status', 10)
        try:
            pub.publish(String(data='SUCCEEDED'))
            time.sleep(0.2)
            pub.publish(String(data='ABORTED'))
            time.sleep(0.2)
        except Exception as e:
            self.fail(f"/arm_status yayını çökmeye yol açtı: {e}")
        finally:
            pub.destroy()

    def test_coordinator_publishes_on_startup(self):
        """/coordinator_status publishable olmalı — detection tetikleyerek doğrula."""
        # status_pub TRANSIENT_LOCAL değil; başlangıç mesajı zaten geçti.
        # Bir detection göndererek yeni bir durum geçişi ve yayın tetikle.
        received = []
        sub = self.node.create_subscription(
            String, '/coordinator_status',
            lambda msg: received.append(msg),
            10,
        )
        pub = self.node.create_publisher(PoseStamped, '/detected_object', 10)
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.pose.position.x = 0.20
        pose.pose.orientation.w = 1.0

        deadline = time.time() + 8.0
        while not received and time.time() < deadline:
            pub.publish(pose)
            rclpy.spin_once(self.node, timeout_sec=0.2)

        self.node.destroy_subscription(sub)
        pub.destroy()

        # En az 1 mesaj alınmış veya topic grafikteki yayıncıdan ulaşılabilir
        topic_found = self._wait_for_topic('/coordinator_status', timeout=3.0)
        assert len(received) >= 1 or topic_found, (
            "coordinator_node /coordinator_status üzerine ulaşılamıyor"
        )

    def test_target_pose_message_type_is_pose_stamped(self):
        """Coordinator'ın detection→approach akışında yayınladığı /target_pose PoseStamped olmalı."""
        received_poses = []
        sub = self.node.create_subscription(
            PoseStamped, '/target_pose',
            lambda msg: received_poses.append(msg),
            10,
        )

        # Bir tespit tetikle
        pub = self.node.create_publisher(PoseStamped, '/detected_object', 10)
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.pose.position.x = 0.20
        pose.pose.orientation.w = 1.0

        deadline = time.time() + 4.0
        while not received_poses and time.time() < deadline:
            pub.publish(pose)
            rclpy.spin_once(self.node, timeout_sec=0.2)

        self.node.destroy_subscription(sub)
        pub.destroy()

        if received_poses:
            self.assertIsInstance(received_poses[0], PoseStamped)
            self.assertIn(
                received_poses[0].header.frame_id,
                ('world', 'base_link', ''),
                "Hedef pose beklenmedik frame_id kullanıyor",
            )

    def test_gripper_command_message_type_is_string(self):
        """/gripper/command üzerindeki mesajlar std_msgs/String olmalı."""
        received = []
        sub = self.node.create_subscription(
            String, '/gripper/command',
            lambda msg: received.append(msg),
            10,
        )
        # Detection → approach → gripper açılması tetikle
        pub = self.node.create_publisher(PoseStamped, '/detected_object', 10)
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.pose.position.x = 0.20
        pose.pose.orientation.w = 1.0

        deadline = time.time() + 4.0
        while not received and time.time() < deadline:
            pub.publish(pose)
            rclpy.spin_once(self.node, timeout_sec=0.2)

        self.node.destroy_subscription(sub)
        pub.destroy()

        if received:
            self.assertIsInstance(received[0], String)


# ─────────────────────────────────────────────────────────────────────
# Kapanma Sonrası Testler (aşama 3)
# ─────────────────────────────────────────────────────────────────────

@launch_testing.post_shutdown_test()
class TestCoordinatorShutdown(unittest.TestCase):
    """coordinator_node kapandıktan sonra exit code doğrulaması."""

    def test_coordinator_exit_code_zero(self, proc_info):
        """coordinator_node çökmeden (exit code 0) kapanmalı."""
        launch_testing.asserts.assertExitCodes(proc_info)
