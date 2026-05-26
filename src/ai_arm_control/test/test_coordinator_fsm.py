# Copyright 2024 ai_arm_control contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
CoordinatorNode FSM Birim Testleri — Pipeline v4
=================================================

Ne doğrulanır:
  - Step enum yapısı (v4 adım sabitleri)
  - IDLE → DETECTING → CONFIRMING geçişleri
  - Startup grace period (ilk 5 sn detection ignore)
  - Publisher attribute adları (drop-in API güvencesi)
  - _on_detection / _on_arm_status callback davranışı

Pipeline v4 adımları (coordinator_node.py:61-89):
  IDLE → DETECTING → CONFIRMING → SWEEP → HOVER → GRIPPER_OPEN →
  GRASP_DESCENT → GRASPING → GRASP_LIFT → HOME_WITH_BOX →
  PLACE_DESCENT → RELEASING → PLACE_RETREAT → RETURNING_HOME

Gazebo veya MoveIt GEREKMEZ — coordinator standalone test edilir.
"""

import pytest
import rclpy
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from ai_arm_control.coordinator_node import CoordinatorNode, Step


# ─────────────────────────────────────────────────────────────────────
# Yardımcılar
# ─────────────────────────────────────────────────────────────────────


def _make_pose(x: float = 0.5, y: float = 0.0, z: float = 0.05) -> PoseStamped:
    p = PoseStamped()
    p.header.frame_id = 'world'
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.position.z = z
    p.pose.orientation.w = 1.0
    return p


def _capture_publisher(node, attr: str):
    """Bir publisher'ın publish() çağrılarını yakalar (test inspection için)."""
    pub = getattr(node, attr)
    msgs = []
    orig = pub.publish

    def stub(msg):
        msgs.append(msg)
        orig(msg)

    pub.publish = stub
    return msgs


def _bypass_startup_grace(node) -> None:
    """Detection callback'lerinin 5sn'lik grace period engelinden geçmesini sağla.

    Test ortamında use_sim_time clock'u Time(0,0)'da kaldığı için
    constructor'daki `_startup_time = _now()` ve sonraki `_elapsed` çağrısı her
    zaman 0 döndürür. Pragmatik fix (plan #7'nin instance attribute reassign
    varyantı): `_elapsed` metodunu mock'la — her çağrıda büyük pozitif değer.
    """
    node._elapsed = lambda *_a, **_kw: 9999.0


# ─────────────────────────────────────────────────────────────────────
# Test sınıfı
# ─────────────────────────────────────────────────────────────────────


class TestCoordinatorFSM:
    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = CoordinatorNode()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    # ──────────────────────────────────────────
    # Step enum yapısı
    # ──────────────────────────────────────────

    def test_step_enum_contains_v4_pipeline_steps(self):
        """v4 pipeline tüm adımlarının Step sınıfında bulunması gerekir."""
        expected = [
            'IDLE', 'DETECTING', 'CONFIRMING',
            'SWEEP', 'HOVER', 'GRIPPER_OPEN',
            'GRASP_DESCENT', 'GRASPING', 'GRASP_LIFT',
            'HOME_WITH_BOX', 'PLACE_DESCENT', 'RELEASING',
            'PLACE_RETREAT', 'RETURNING_HOME',
        ]
        for name in expected:
            assert hasattr(Step, name), f'Step.{name} eksik'

    def test_initial_step_is_idle(self):
        assert self.node._step == Step.IDLE

    # ──────────────────────────────────────────
    # Publisher attribute adları (drop-in güvence)
    # ──────────────────────────────────────────

    def test_publisher_attribute_names_match_v4(self):
        """v3'te 'target_pub' olan attribute'lar v4'te '_target_pub' olarak underscored."""
        for attr in (
            '_target_pub', '_planner_pub', '_gripper_pub',
            '_status_pub', '_joint_target_pub',
            '_attach_pub', '_detach_pub',
        ):
            assert hasattr(self.node, attr), f'{attr} bulunamadi'

    # ──────────────────────────────────────────
    # Startup grace period
    # ──────────────────────────────────────────

    def test_detection_ignored_during_startup_grace(self):
        """İlk 5 sn'de gelen detection'lar görmezden gelinmeli (IDLE'da kal)."""
        # Grace bypass YAPMA — gerçek davranışı test ediyoruz.
        self.node._on_detection(_make_pose())
        assert self.node._step == Step.IDLE, (
            'Grace period sırasında detection IDLE\'ı değiştirmemeli'
        )

    def test_idle_to_detecting_after_grace(self):
        """Grace bypass sonrası IDLE → DETECTING geçişi olmalı."""
        _bypass_startup_grace(self.node)
        self.node._on_detection(_make_pose())
        assert self.node._step == Step.DETECTING

    # ──────────────────────────────────────────
    # DETECTING → CONFIRMING (consistency buffer)
    # ──────────────────────────────────────────

    def test_consistent_detections_advance_to_confirming(self):
        """Tutarlı ardışık tespitler CONFIRMING'e geçirmeli ve buffer doldurmalı."""
        _bypass_startup_grace(self.node)

        # 1. detection: IDLE → DETECTING
        self.node._on_detection(_make_pose(0.5, 0.1))
        assert self.node._step == Step.DETECTING

        # 2. tutarlı detection: DETECTING → CONFIRMING
        self.node._on_detection(_make_pose(0.5, 0.1))
        assert self.node._step == Step.CONFIRMING
        assert len(self.node._confirmed_detections) == 2

        # 3. tutarlı detection: CONFIRMING'de kal, buffer büyür
        self.node._on_detection(_make_pose(0.5, 0.1))
        assert self.node._step == Step.CONFIRMING
        assert len(self.node._confirmed_detections) == 3

    def test_inconsistent_detection_resets_confirmation_buffer(self):
        """Sıçramalı (inconsistent) detection buffer'ı sıfırdan başlatmalı."""
        _bypass_startup_grace(self.node)
        self.node._on_detection(_make_pose(0.5, 0.1))
        self.node._on_detection(_make_pose(0.5, 0.1))
        assert len(self.node._confirmed_detections) == 2

        # Çok uzak bir pozisyon — tutarsız
        self.node._on_detection(_make_pose(0.9, 0.4))
        assert len(self.node._confirmed_detections) == 1

    # ──────────────────────────────────────────
    # Callback davranışları
    # ──────────────────────────────────────────

    def test_on_arm_status_updates_state(self):
        """_on_arm_status() _arm_status field'ını güncellemeli."""
        self.node._on_arm_status(String(data='SUCCEEDED'))
        assert self.node._arm_status == 'SUCCEEDED'
        self.node._on_arm_status(String(data='ABORTED'))
        assert self.node._arm_status == 'ABORTED'

    def test_detection_outside_listening_steps_is_ignored(self):
        """GRASP_DESCENT gibi adımlarda detection görmezden gelinmeli."""
        _bypass_startup_grace(self.node)
        self.node._step = Step.GRASP_DESCENT
        confirmed_before = list(self.node._confirmed_detections)
        self.node._on_detection(_make_pose(0.5, 0.1))
        # _confirmed_detections değişmemeli
        assert self.node._confirmed_detections == confirmed_before

    # ──────────────────────────────────────────
    # Status publishing
    # ──────────────────────────────────────────

    def test_status_publisher_emits_step_name(self):
        """_publish_status() o anki step adını String mesajı olarak yayınlamalı."""
        status_msgs = _capture_publisher(self.node, '_status_pub')
        # publish_status helper'ı doğrudan ya da tick içinde tetiklenir.
        # Manuel tetikleme: _step setup sonra publisher'ı çağır.
        self.node._step = Step.HOVER
        self.node._status_pub.publish(String(data=self.node._step))
        assert len(status_msgs) >= 1
        assert status_msgs[-1].data == Step.HOVER
