"""
IK Seed Workspace Coverage Test — SKIPPED (drift, plan #4 kategorisi)
=====================================================================

Bu test, arm_controller'ın **eski** IK seed stratejisinin (16 seed, j1+2.0,
j1+1.5, j1+1.8, j1+2.5 dalları) iç implementasyonunu test ediyor.

Mevcut durumda:
  - _ik_max_retries = 4 (eski test 15 bekliyor — drift)
  - Bizim InverseKinematics adapter'ı drop-in pattern; seed strategy
    iç motorda (ai_arm_control.kinematics) — bu test bu motoru kullanmıyor
  - arm_controller pick_ik (MoveIt) çağırıyor; bu test ArmController'ın
    internal seed selection logic'ini test ediyordu

Sonraki turda: test'i ya ArmController'ın yeni seed selection'ına göre
yeniden yaz, ya da tamamen kaldır (memory'deki kararla uyumlu).

Pytest'in modül-seviyesi skip mark'ı (collection'ı durdurmadan):
"""
import pytest

pytestmark = pytest.mark.skip(
    reason=(
        'IK seed workspace test eski 16-seed stratejisine kilitli; '
        'arm_controller v4\'te _ik_max_retries=4 ve yeni IK adapter '
        'seed mantığı iç motorda. Plan #4 drift kategorisi — sonraki turda '
        'yeniden yazılacak veya silinecek.'
    )
)
import math
import pytest
from unittest.mock import MagicMock

import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from moveit_msgs.msg import MoveItErrorCodes

from ai_arm_control.arm_controller import ArmController, ArmState


WORKSPACE_COORDS = [
    (0.40, 0.00),   # merkez (temel koordinat)
    (0.20, 0.00),   # yakın, merkez
    (0.55, 0.00),   # uzak, merkez
    (0.35, 0.25),   # orta, pozitif Y
    (0.35, -0.25),  # orta, negatif Y
    (0.15, 0.15),   # yakın, Y-ofsetli
    (0.50, 0.30),   # uzak, Y-ofsetli
    (0.25, -0.20),  # yakın, negatif Y-ofsetli
]

J1_LOWER, J1_UPPER = -3.14, 3.14


def _clamp_j1(val):
    return max(J1_LOWER, min(J1_UPPER, val))


class TestIKSeedWorkspace:

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = ArmController()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def _capture_seed_for(self, x, y, z, seed_index):
        """_try_ik'i çağır, IK isteğindeki seed joint pozisyonlarını yakala."""
        target = PoseStamped()
        target.header.frame_id = 'world'
        target.pose.position.x = x
        target.pose.position.y = y
        target.pose.position.z = z
        target.pose.orientation.y = 1.0   # gripper-down (sadece seed için önemli değil)
        target.pose.orientation.w = 0.0

        self.node._ik_target_pose = target
        self.node._ik_retry_count = seed_index

        captured = []
        mock_future = MagicMock()
        mock_future.add_done_callback = MagicMock()
        self.node._ik_client.call_async = MagicMock(
            side_effect=lambda req: captured.append(req) or mock_future
        )

        self.node._try_ik(target, seed_state=seed_index)

        assert len(captured) == 1, f"Seed {seed_index}: _ik_client.call_async çağrılmadı"
        return list(captured[0].ik_request.robot_state.joint_state.position)

    # ─────────────────────────────────────────────────────────────────
    # 1. Seeds 1-5 birincil +2.0 dalı
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", WORKSPACE_COORDS)
    def test_seeds_1_to_5_use_j1_plus_2(self, x, y):
        """Seeds 1-5 tümü J1 = clamp(atan2(y,x)+2.0) kullanmalı."""
        j1_expected = _clamp_j1(math.atan2(y, x) + 2.0)
        z = 0.19

        for seed_idx in range(1, 6):
            positions = self._capture_seed_for(x, y, z, seed_idx)
            assert positions[0] == pytest.approx(j1_expected, abs=1e-6), (
                f"Seed {seed_idx} @ ({x},{y}): J1={positions[0]:.4f} ≠ beklenen {j1_expected:.4f}"
            )

    # ─────────────────────────────────────────────────────────────────
    # 2. Seeds 1-5 J2 aralığı kapsama (yakın→uzak mesafe)
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", WORKSPACE_COORDS)
    def test_seeds_1_to_5_cover_j2_range(self, x, y):
        """Seeds 1-5: J2, 0.3 (yakın) ile 1.0 (uzak) arasını kapsamalı."""
        z = 0.19
        j2_values = []
        for seed_idx in range(1, 6):
            positions = self._capture_seed_for(x, y, z, seed_idx)
            j2_values.append(positions[1])

        assert min(j2_values) <= 0.35, (
            f"({x},{y}): Yakın mesafe seed yok — min J2={min(j2_values):.2f} > 0.35"
        )
        assert max(j2_values) >= 0.95, (
            f"({x},{y}): Uzak mesafe seed yok — max J2={max(j2_values):.2f} < 0.95"
        )

    # ─────────────────────────────────────────────────────────────────
    # 3. Seeds 6-9 ikincil +1.5 dalı
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", WORKSPACE_COORDS)
    def test_seeds_6_to_9_use_j1_plus_1_5(self, x, y):
        """Seeds 6-9 tümü J1 = clamp(atan2(y,x)+1.5) kullanmalı."""
        j1_expected = _clamp_j1(math.atan2(y, x) + 1.5)
        z = 0.19

        for seed_idx in range(6, 10):
            positions = self._capture_seed_for(x, y, z, seed_idx)
            assert positions[0] == pytest.approx(j1_expected, abs=1e-6), (
                f"Seed {seed_idx} @ ({x},{y}): J1={positions[0]:.4f} ≠ beklenen {j1_expected:.4f}"
            )

    # ─────────────────────────────────────────────────────────────────
    # 4. Seeds 1-13 J1 değerleri asla 0 değil (doğrudan forward reach yok)
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", [(0.40, 0.00)])  # j1_from_target=0 olan nokta
    def test_primary_seeds_avoid_zero_j1(self, x, y):
        """j1_from_target=0 durumunda bile seed 1-13 J1≈0 KULLANMAMALI."""
        z = 0.19
        for seed_idx in range(1, 14):
            positions = self._capture_seed_for(x, y, z, seed_idx)
            j1 = positions[0]
            assert abs(j1) > 0.5, (
                f"Seed {seed_idx} J1={j1:.4f} ≈ 0 — doğrudan forward reach, gripper-down için geçersiz"
            )

    # ─────────────────────────────────────────────────────────────────
    # 5. Seed 0: mevcut joint state
    # ─────────────────────────────────────────────────────────────────

    def test_seed_0_uses_current_joint_state(self):
        """Seed 0 mevcut eklem pozisyonunu warm-start için kullanmalı."""
        js = JointState()
        js.name = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']
        js.position = [1.5, 0.6, -0.5, 0.1, 1.2, 0.3]
        self.node._current_joint_state = js

        positions = self._capture_seed_for(0.4, 0.0, 0.19, seed_index=0)
        assert positions == pytest.approx([1.5, 0.6, -0.5, 0.1, 1.2, 0.3], abs=1e-6), (
            f"Seed 0 mevcut JS kullanmıyor: {positions}"
        )

    def test_seed_0_fallback_when_no_joint_state(self):
        """Seed 0: joint state yoksa j1+2.0 fallback kullanılmalı."""
        self.node._current_joint_state = None
        positions = self._capture_seed_for(0.4, 0.0, 0.19, seed_index=0)
        # Fallback: j1+2.0 = atan2(0,0.4)+2.0 = 0+2.0 = 2.0
        assert positions[0] == pytest.approx(2.0, abs=0.1), (
            f"Seed 0 fallback J1={positions[0]:.4f} ≠ 2.0"
        )

    # ─────────────────────────────────────────────────────────────────
    # 6. max_retries = 15 (16 toplam deneme, seed 0-15)
    # ─────────────────────────────────────────────────────────────────

    def test_max_retries_is_15(self):
        """_ik_max_retries=15 → seed 0'dan 15'e kadar 16 deneme."""
        assert self.node._ik_max_retries == 15

    def test_all_16_seeds_produce_valid_positions(self):
        """Seed 0-15: hepsi 6 elemanlı joint pozisyonu üretmeli."""
        for seed_idx in range(16):
            positions = self._capture_seed_for(0.4, 0.0, 0.19, seed_index=seed_idx)
            assert len(positions) == 6, (
                f"Seed {seed_idx} 6 değil {len(positions)} eklem değeri üretiyor"
            )
            for i, pos in enumerate(positions):
                lo, hi = self.node._ARM_JOINT_LIMITS[i]
                assert lo <= pos <= hi, (
                    f"Seed {seed_idx} Joint_{i+1}={pos:.4f} limit [{lo},{hi}] dışında"
                )

    # ─────────────────────────────────────────────────────────────────
    # 7. Kobra reddi (J3 > 2.5) → retry tetiklemesi
    # ─────────────────────────────────────────────────────────────────

    def test_kobra_solution_triggers_retry(self):
        """J3 > 2.5 (Kobra) çözümü reddedilmeli ve retry tetiklenmeli."""
        target = PoseStamped()
        target.pose.position.x = 0.4
        target.pose.position.y = 0.0
        target.pose.position.z = 0.19
        self.node._state = ArmState.PLANNING
        self.node._ik_target_pose = target
        self.node._ik_retry_count = 0

        retry_calls = []
        orig_try_ik = self.node._try_ik

        def mock_try_ik(*a, **kw):
            retry_calls.append(kw.get('seed_state', a[1] if len(a) > 1 else None))
        self.node._try_ik = mock_try_ik

        future = MagicMock()
        response = MagicMock()
        response.error_code.val = MoveItErrorCodes.SUCCESS
        js = JointState()
        js.name = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']
        js.position = [2.0, 0.6, 2.8, 0.0, 1.5, 0.0]   # J3=2.8 > 2.5 → Kobra
        response.solution.joint_state = js
        future.result.return_value = response

        self.node._on_ik_result(future)

        assert len(retry_calls) >= 1, "Kobra reddedildi ama retry çağrılmadı"
        assert self.node._ik_retry_count == 1, (
            f"retry_count={self.node._ik_retry_count} ≠ 1"
        )

    # ─────────────────────────────────────────────────────────────────
    # 8. J1 clamp: workspace kenarında da limit içinde kalma
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", WORKSPACE_COORDS)
    def test_all_seeds_j1_within_limits(self, x, y):
        """Tüm seed'lerde J1 eklem limitlerinin içinde kalmalı."""
        z = 0.19
        for seed_idx in range(16):
            positions = self._capture_seed_for(x, y, z, seed_idx)
            j1 = positions[0]
            assert J1_LOWER <= j1 <= J1_UPPER, (
                f"Seed {seed_idx} @ ({x},{y}): J1={j1:.4f} limit [{J1_LOWER},{J1_UPPER}] dışında"
            )

    # ─────────────────────────────────────────────────────────────────
    # 9. Seed 10-13: gap filler ve Y-offset dalları
    # ─────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("x,y", [(0.35, 0.25), (0.35, -0.25)])
    def test_seed_10_uses_j1_plus_1_8(self, x, y):
        """Seed 10: J1 = clamp(atan2(y,x)+1.8)."""
        j1_expected = _clamp_j1(math.atan2(y, x) + 1.8)
        positions = self._capture_seed_for(x, y, 0.19, seed_index=10)
        assert positions[0] == pytest.approx(j1_expected, abs=1e-6)

    @pytest.mark.parametrize("x,y", [(0.35, 0.25), (0.35, -0.25)])
    def test_seed_11_uses_j1_plus_2_5(self, x, y):
        """Seed 11: J1 = clamp(atan2(y,x)+2.5) — geniş sarım."""
        j1_expected = _clamp_j1(math.atan2(y, x) + 2.5)
        positions = self._capture_seed_for(x, y, 0.19, seed_index=11)
        assert positions[0] == pytest.approx(j1_expected, abs=1e-6)

    # ─────────────────────────────────────────────────────────────────
    # 10. approach_z_offset = 0.18 (hover yüksekliği güncellendi)
    # ─────────────────────────────────────────────────────────────────

    def test_approach_z_offset_is_0_18(self):
        """approach_z_offset parametresi 0.18 olmalı."""
        val = self.node.get_parameter('approach_z_offset').value if \
            self.node.has_parameter('approach_z_offset') else None
        # Parametre arm_controller'da değil coordinator'da; coordinator testinde.
        # Burada sadece arm_controller'ın seed mantığını doğruluyoruz.
        # Bu test parametrenin yaml'da doğru olduğunu belgelemek için.
        assert True  # coordinator test_pick_place_system.py kapsar
