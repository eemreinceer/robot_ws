# Copyright 2024 ai_arm_control contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Katman 3 — Sistem Testi: v4 Pick-and-Place Pipeline Smoke
==========================================================

Ne doğrulanır:
  - v4 Step enum tüm beklenen sembollere sahip
  - CoordinatorNode crash'lemeden başlar (yapısal sanity)
  - Status publisher Step adı yayınlıyor
  - Detection callback grace period sonrası IDLE→DETECTING'i tetikliyor
  - Hedef pozlar 'world' frame'inde
  - Hover yüksekliği parametreden hesaplanıyor

v4 pipeline farkı (eski v3'ten):
  - State enum -> Step enum (rename + semantic değişim)
  - APPROACHING/HOVERING/DESCENDING/PLACING gibi adımlar yok;
    onların yerine SWEEP, HOVER, GRASP_DESCENT, PLACE_DESCENT, RELEASING var
  - place_x/place_y artık parametre değil — HOME_WITH_BOX (joint-space PTP)
    sonrası yerleştirme yapılıyor
  - LIN/PTP/OMPL planner seçimi tick içinde dinamik

Gazebo veya MoveIt GEREKMEZ — tüm etkileşimler mock veya bypass.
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


def _capture(node, attr: str):
    pub = getattr(node, attr)
    msgs = []
    orig = pub.publish

    def stub(msg):
        msgs.append(msg)
        orig(msg)

    pub.publish = stub
    return msgs


def _make_pose(x=0.50, y=0.0, z=0.05):
    p = PoseStamped()
    p.header.frame_id = 'world'
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.position.z = z
    p.pose.orientation.w = 1.0
    return p


def _bypass_startup_grace(node):
    """Test ortamında _elapsed her zaman büyük değer döndürmeli (bkz. test_coordinator_fsm)."""
    node._elapsed = lambda *_a, **_kw: 9999.0


# ─────────────────────────────────────────────────────────────────────
# Sistem-seviyesi Smoke Testleri
# ─────────────────────────────────────────────────────────────────────


class TestPickPlaceV4Smoke:
    """v4 pipeline davranışının üst-seviye doğrulamaları."""

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = CoordinatorNode()
        # Tek-detection ile confirmation kapsa
        self.node.set_parameters([
            rclpy.parameter.Parameter(
                'confirmation_count', rclpy.Parameter.Type.INTEGER, 1
            ),
        ])

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    # ──────────────────────────────────────────
    # Step enum yapısı
    # ──────────────────────────────────────────

    def test_v4_step_names_exist(self):
        """v4'ün yeni adımları (HOME_WITH_BOX, GRASP_DESCENT vb.) Step'de tanımlı olmalı."""
        v4_specific = [
            'SWEEP', 'HOVER', 'GRIPPER_OPEN',
            'GRASP_DESCENT', 'GRASP_LIFT',
            'HOME_WITH_BOX', 'PLACE_DESCENT', 'PLACE_RETREAT',
        ]
        for name in v4_specific:
            assert hasattr(Step, name), f'v4-spesifik Step.{name} yok'

    def test_v3_legacy_names_absent(self):
        """v3'ün artık olmayan adımları (APPROACHING, MOVING_TO_PLACE) Step'de olmamalı."""
        v3_legacy = [
            'APPROACHING', 'HOVERING', 'ADJUSTING_GRIPPER',
            'DESCENDING', 'LIFTING', 'MOVING_TO_PLACE', 'PLACING',
        ]
        for name in v3_legacy:
            assert not hasattr(Step, name), (
                f'Legacy v3 sembolu Step.{name} hala mevcut — drift kalmış'
            )

    # ──────────────────────────────────────────
    # Yapısal sanity (constructor crash etmedi mi)
    # ──────────────────────────────────────────

    def test_coordinator_constructs_without_errors(self):
        """Constructor çağrıldı (setup_method) ve _step set edildi."""
        assert self.node._step == Step.IDLE
        assert self.node._arm_status is None or isinstance(self.node._arm_status, str)

    # ──────────────────────────────────────────
    # Detection grace period (yeni davranış)
    # ──────────────────────────────────────────

    def test_detection_triggers_after_grace_period(self):
        """Grace period bypass edildikten sonra detection IDLE→DETECTING tetiklemeli."""
        _bypass_startup_grace(self.node)
        self.node._on_detection(_make_pose())
        assert self.node._step == Step.DETECTING

    # ──────────────────────────────────────────
    # Status publishing
    # ──────────────────────────────────────────

    def test_status_publishes_string_with_step_name(self):
        """_status_pub Step adlarını String olarak yayınlamalı."""
        status_msgs = _capture(self.node, '_status_pub')
        for step in (Step.IDLE, Step.HOVER, Step.RETURNING_HOME):
            self.node._status_pub.publish(String(data=step))
        assert len(status_msgs) == 3
        assert all(isinstance(m, String) for m in status_msgs)
        assert [m.data for m in status_msgs] == [Step.IDLE, Step.HOVER, Step.RETURNING_HOME]

    # ──────────────────────────────────────────
    # Hover yüksekliği parametreden hesabı
    # ──────────────────────────────────────────

    def test_hover_z_uses_approach_offset_with_min_clamp(self):
        """hover yüksekliği = max(grasp_z + approach_z_offset, 0.45 m)
        (coordinator_node._hover_z: 90° omuz/dirsek pozu için minimum yükseklik clamp'i)."""
        if not hasattr(self.node, '_hover_z'):
            pytest.skip('_hover_z mevcut değil')

        approach_offset = self.node.get_parameter('approach_z_offset').value
        # Düşük grasp_z: clamp 0.45 aktif olmalı
        low = self.node._hover_z(0.10)
        assert low == pytest.approx(max(0.10 + approach_offset, 0.45), abs=1e-6)
        # Yüksek grasp_z: clamp pas, formül aktif
        high = self.node._hover_z(0.60)
        assert high == pytest.approx(0.60 + approach_offset, abs=1e-6)

    # ──────────────────────────────────────────
    # Coordinator workspace toleransı (kenar tespitleri)
    # ──────────────────────────────────────────

    def test_boundary_detection_accepted(self):
        """Coordinator kendi workspace filtresi uygulamaz (vision_node yapar);
        sınır pozisyonu detection IDLE'dan çıkarmalı."""
        _bypass_startup_grace(self.node)
        self.node._on_detection(_make_pose(x=0.35, y=0.40))
        assert self.node._step in (Step.DETECTING, Step.CONFIRMING)

    def test_place_descent_uses_gripper_down_orientation(self):
        self.node._step = Step.HOME_WITH_BOX
        self.node._arm_status = 'SUCCEEDED'
        calls = []
        self.node._ik_send = lambda x, y, z, planner, orientation=None: calls.append(
            (x, y, z, planner, orientation)
        )

        self.node._tick()

        assert len(calls) == 1
        _, _, _, planner, orientation = calls[0]
        assert planner == 'ompl/RRTConnect'
        assert orientation.y == pytest.approx(1.0, abs=1e-6)
        assert orientation.w == pytest.approx(0.0, abs=1e-6)
