# Copyright 2024 ai_arm_control contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Katman 2 — Donanım Arızası & Güvenli Mod Testleri
==================================================

Ne doğrulanır:
  1. MoveIt error_code = -31 (CONTROL_FAILED / NO_IK_SOLUTION):
     - arm_controller çökmemeli
     - ABORTED yayınlamalı
  2. IK hizmetinin exception fırlatması:
     - Durum ABORTED olmalı, exception yayılmamalı
  3. Eklem limiti ihlali:
     - Yeniden deneme (retry) tetiklenmeli, crash yok
  4. /joint_states kesilmesi (joint_state = None):
     - Trajectory safety check atlıyor (True döner), sistemler devam ediyor
  5. Coordinator: ABORTED arm feedback → RETURNING_HOME
  6. Coordinator: Birden fazla ardışık ABORTED → güvenli durumda kalma

Çalıştırma: colcon test --packages-select ai_arm_control
"""

import pytest
from unittest.mock import MagicMock, patch

import rclpy
from rclpy.time import Time
from rclpy.clock import ClockType

from moveit_msgs.msg import MoveItErrorCodes
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

from ai_arm_control.arm_controller import ArmController, ArmState
from ai_arm_control.coordinator_node import CoordinatorNode, Step


# ─────────────────────────────────────────────────────────────────────
# Yardımcı
# ─────────────────────────────────────────────────────────────────────

def _capture(node, attr: str):
    """Bir publisher'ın publish() çağrılarını yakalar."""
    pub = getattr(node, attr)
    msgs = []
    orig = pub.publish

    def stub(msg):
        msgs.append(msg)
        orig(msg)

    pub.publish = stub
    return msgs


def _make_ik_future(joint_positions, error_val):
    future = MagicMock()
    resp = MagicMock()
    resp.error_code.val = error_val
    resp.solution.joint_state.name = [
        'Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6'
    ]
    resp.solution.joint_state.position = joint_positions
    future.result.return_value = resp
    return future


# ─────────────────────────────────────────────────────────────────────
# ArmController: MoveIt -31 (CONTROL_FAILED) ve benzeri hatalar
# ─────────────────────────────────────────────────────────────────────

class TestControlFailedError:
    """
    error_code = -31: MoveIt CONTROL_FAILED.
    Pilz LIN planlamasında bağlantı sorunuyla tetiklenen bu hata,
    geçmişteki çökmelerin birincil kaynağıydı.
    """

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()
        self.node._ik_target_pose = MagicMock()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_minus31_sets_aborted_not_crash(self):
        """error_code=-31 → durum ABORTED olmalı, exception yayılmamalı."""
        status = _capture(self.node, '_status_pub')
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = self.node._ik_max_retries  # yeniden deneme yok

        future = _make_ik_future([0.0] * 6, error_val=-31)
        self.node._on_ik_result(future)  # exception olmamalı

        assert self.node._state == ArmState.ABORTED
        assert any(m.data == ArmState.ABORTED for m in status), (
            f"ABORTED yayınlanmadı. Yayınlanan: {[m.data for m in status]}"
        )

    def test_ik_service_exception_sets_aborted(self):
        """IK servisi RuntimeError fırlatırsa durum ABORTED olmalı."""
        status = _capture(self.node, '_status_pub')
        self.node._state = ArmState.PLANNING

        future = MagicMock()
        future.result.side_effect = RuntimeError("Bağlantı hatası: errno -31")

        self.node._on_ik_result(future)  # exception yayılmamalı

        assert self.node._state == ArmState.ABORTED
        assert any(m.data == ArmState.ABORTED for m in status)

    def test_ik_exhausted_retries_publishes_aborted(self):
        """Tüm yeniden denemeler bittikten sonra IK başarısızlığı ABORTED yayınlamalı."""
        status = _capture(self.node, '_status_pub')
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = self.node._ik_max_retries

        future = _make_ik_future([0.0] * 6, error_val=99999)
        self.node._on_ik_result(future)

        assert self.node._state == ArmState.ABORTED
        assert any(m.data == ArmState.ABORTED for m in status)

    def test_joint_limit_violation_triggers_retry_not_crash(self):
        """Eklem açısı > ±3.14 rad → _try_ik() tetiklenmeli, çökme değil."""
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = 0

        # Joint_6 = 4.0 rad > 3.14 limit
        bad_positions = [0.0, 0.0, 0.0, 0.0, 0.0, 4.0]
        future = _make_ik_future(bad_positions, error_val=MoveItErrorCodes.SUCCESS)

        with patch.object(self.node, '_try_ik') as mock_retry:
            self.node._on_ik_result(future)
            mock_retry.assert_called_once(), "Sınır ihlali yeniden deneme tetiklemedi"

    def test_aborted_status_is_std_msgs_string(self):
        """arm_status std_msgs/String olarak yayınlanmalı."""
        status = _capture(self.node, '_status_pub')
        self.node._state = ArmState.PLANNING
        self.node._ik_retry_count = self.node._ik_max_retries

        future = _make_ik_future([0.0] * 6, error_val=-31)
        self.node._on_ik_result(future)

        assert len(status) >= 1
        assert isinstance(status[-1], String)


# ─────────────────────────────────────────────────────────────────────
# ArmController: /joint_states bağlantı kaybı
# ─────────────────────────────────────────────────────────────────────

class TestJointStateConnectionLoss:
    """
    /joint_states topicinin kesilmesini simüle eder.
    Bu, tipik olarak ros2_control veya Gazebo köprüsünün kapanmasıyla oluşur.
    """

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_none_joint_state_trajectory_check_returns_safe(self):
        """joint_state=None iken trajectory güvenlik kontrolü True döndürmeli (atla, güvenli)."""
        self.node._current_joint_state = None
        result = self.node._check_trajectory_safety([0.0] * 6)
        assert result is True, "joint_state yokken güvenlik kontrolü False döndürdü"

    def test_joint_state_callback_stores_message(self):
        """_js_callback() gelen mesajı _current_joint_state'e kaydetmeli."""
        js = JointState()
        js.name = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']
        js.position = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        self.node._js_callback(js)
        assert self.node._current_joint_state is not None
        assert list(self.node._current_joint_state.position) == pytest.approx(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        )

    def test_watchdog_idle_no_raise(self):
        """Watchdog IDLE durumunda veya move_start_time=None'da exception üretmemeli."""
        self.node._state = ArmState.IDLE
        self.node._move_start_time = None
        try:
            self.node._watchdog_tick()
        except Exception as e:
            pytest.fail(f"Watchdog IDLE'da exception fırlattı: {e}")

    def test_watchdog_timeout_publishes_aborted(self):
        """60 saniye aşılırsa watchdog ABORTED yayınlamalı."""
        status = _capture(self.node, '_status_pub')
        self.node._state = ArmState.EXECUTING
        # Başlangıç zamanı olarak çok eski bir an (70 saniye önce)
        self.node._move_start_time = self.node.get_clock().now().nanoseconds / 1e9 - 70.0

        self.node._watchdog_tick()

        assert self.node._state == ArmState.ABORTED
        assert any(m.data == ArmState.ABORTED for m in status)

    def test_publish_status_produces_string_message(self):
        """_publish_status() std_msgs/String üretmeli."""
        status = _capture(self.node, '_status_pub')
        self.node._publish_status(ArmState.ERROR)
        assert len(status) == 1
        assert isinstance(status[0], String)
        assert status[0].data == ArmState.ERROR


# ─────────────────────────────────────────────────────────────────────
# CoordinatorNode: ABORTED sinyali alındığında güvenli moda geçiş
# ─────────────────────────────────────────────────────────────────────

class TestCoordinatorSafeMode:
    """
    Coordinator, kol arızası (ABORTED) durumunda hareket adımlarında
    askıda kalmamalı; sonunda RETURNING_HOME veya IDLE'a varmalı.

    v4 pipeline'da hareket adımları:
      SWEEP, HOVER, GRASP_DESCENT, GRASP_LIFT, HOME_WITH_BOX,
      PLACE_DESCENT, PLACE_RETREAT
    """

    def _bypass_grace(self):
        """Detection grace period'unu test için bypass et (clock-type uyumlu Time(0))."""
        clock_type = self.node.get_clock().clock_type
        self.node._startup_time = Time(seconds=0, nanoseconds=0, clock_type=clock_type)

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = CoordinatorNode()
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
    # ABORTED davranışı her motion adımında: RETURNING_HOME'a yönelmeli
    # ──────────────────────────────────────────

    def test_sweep_aborted_transitions_to_returning_home(self):
        """SWEEP sırasında ABORTED → RETURNING_HOME."""
        self.node._step = Step.SWEEP
        self.node._t_step = self.node._now()
        self.node._on_arm_status(String(data='ABORTED'))
        self.node._tick()
        assert self.node._step == Step.RETURNING_HOME, (
            f'SWEEP ABORTED sonrası RETURNING_HOME beklendi, alınan {self.node._step}'
        )

    def test_hover_aborted_transitions_to_returning_home(self):
        """HOVER sırasında ABORTED → RETURNING_HOME."""
        self.node._step = Step.HOVER
        self.node._t_step = self.node._now()
        self.node._on_arm_status(String(data='ABORTED'))
        self.node._tick()
        assert self.node._step == Step.RETURNING_HOME

    def test_grasp_descent_double_rejected_transitions_to_returning_home(self):
        """GRASP_DESCENT'de ilk ABORTED PTP retry'a düşer; ikinci ABORTED → RETURNING_HOME.

        Bkz. coordinator_node.py:615-627 — _descent_retry counter mantığı.
        """
        self.node._step = Step.GRASP_DESCENT
        self.node._t_step = self.node._now()
        # 1. ABORTED: PTP retry tetiklenir, step GRASP_DESCENT'te kalır.
        self.node._on_arm_status(String(data='REJECTED'))
        self.node._tick()
        # 2. ABORTED: _go_home_recovery → RETURNING_HOME
        self.node._on_arm_status(String(data='REJECTED'))
        self.node._tick()
        assert self.node._step == Step.RETURNING_HOME

    def test_grasp_lift_aborted_eventually_returns_home(self):
        """GRASP_LIFT ABORTED → eninde sonunda RETURNING_HOME'a varmalı
        (kutu düşme riski; sistem askıda kalmamalı)."""
        self.node._step = Step.GRASP_LIFT
        self.node._t_step = self.node._now()
        # 3 retry'a kadar tolere et — sistem her halükarda safe state'e gitmeli.
        for _ in range(3):
            self.node._on_arm_status(String(data='ABORTED'))
            self.node._tick()
        unsafe_steps = {
            Step.SWEEP, Step.HOVER, Step.GRASP_DESCENT, Step.GRASP_LIFT,
            Step.HOME_WITH_BOX, Step.PLACE_DESCENT, Step.PLACE_RETREAT,
        }
        assert self.node._step not in unsafe_steps, (
            f'GRASP_LIFT ABORTED sonrası askıda kaldı: {self.node._step}'
        )

    # ──────────────────────────────────────────
    # RETURNING_HOME sonrası eninde sonunda IDLE'a yönelmeli
    # ──────────────────────────────────────────

    def test_returning_home_succeeded_returns_to_idle_eventually(self):
        """RETURNING_HOME + SUCCEEDED → ya IDLE'a düşer, ya da RETURNING_HOME'da kalır
        (asla diğer motion adımlarına geri dönmemeli)."""
        self.node._step = Step.RETURNING_HOME
        self.node._t_step = self.node._now()
        self.node._on_arm_status(String(data='SUCCEEDED'))
        self.node._tick()
        # En azından unsafe bir motion step'ine geri dönmemeli
        assert self.node._step in (Step.IDLE, Step.RETURNING_HOME), (
            f'Beklenmedik step: {self.node._step}'
        )

    def test_multiple_aborts_do_not_stick_in_motion_step(self):
        """3 ardışık ABORTED sweep aşamasında askıda kalmamalı."""
        self.node._step = Step.SWEEP
        self.node._t_step = self.node._now()
        for _ in range(3):
            self.node._on_arm_status(String(data='ABORTED'))
            self.node._tick()
        motion_steps = {
            Step.SWEEP, Step.HOVER, Step.GRASP_DESCENT,
            Step.GRASP_LIFT, Step.HOME_WITH_BOX,
            Step.PLACE_DESCENT, Step.PLACE_RETREAT,
        }
        assert self.node._step not in motion_steps, (
            f'Sistem motion step\'inde askıda kaldı: {self.node._step}'
        )
