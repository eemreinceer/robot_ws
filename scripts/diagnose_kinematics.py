#!/usr/bin/env python3
"""
Kinematik Teşhis Aracı
======================
Üç katmanı karşılaştırır:
  1. Bizim Python FK'mız
  2. MoveIt'in /compute_fk servisi (altın standart)
  3. IK roundtrip (FK→IK→FK)

Kullanım (simülasyon çalışırken):
    source install/setup.bash
    python3 scripts/diagnose_kinematics.py
"""

import math
import sys
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetPositionFK, GetPositionIK
from moveit_msgs.msg import RobotState, PositionIKRequest
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.inverse_kinematics import InverseKinematics

ARM_JOINTS = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']

# ── Renk kodları ─────────────────────────────────────────────────────────────
OK   = '\033[92m✓\033[0m'
WARN = '\033[93m⚠\033[0m'
ERR  = '\033[91m✗\033[0m'
BOLD = '\033[1m'
RST  = '\033[0m'


def _fmt_mm(m: float) -> str:
    mm = m * 1000
    tag = OK if mm < 5 else WARN if mm < 20 else ERR
    return f'{tag} {mm:.2f} mm'


def _fmt_deg(r: float) -> str:
    d = math.degrees(r)
    tag = OK if d < 5 else WARN if d < 15 else ERR
    return f'{tag} {d:.2f}°'


def _pos_error(p1, p2) -> float:
    return math.sqrt(
        (p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2
    )


def _ori_error(o1, o2) -> float:
    """Quaternion arasındaki açı farkı (rad)."""
    dot = abs(o1.x*o2.x + o1.y*o2.y + o1.z*o2.z + o1.w*o2.w)
    dot = min(1.0, dot)
    return 2 * math.acos(dot)


# ─────────────────────────────────────────────────────────────────────────────

class KinematicsDiag(Node):
    def __init__(self):
        super().__init__('kinematics_diag')
        self._fk  = ForwardKinematics()
        self._ik  = InverseKinematics()
        self._js  = None

        self._fk_cli  = self.create_client(GetPositionFK, '/compute_fk')
        self._ik_cli  = self.create_client(GetPositionIK, '/compute_ik')
        self._js_sub  = self.create_subscription(
            JointState, '/joint_states', self._js_cb, 10)

    def _js_cb(self, msg: JointState):
        self._js = msg

    # ── helpers ──────────────────────────────────────────────────────────────

    def _wait_joint_state(self, timeout=10.0) -> dict:
        t0 = time.time()
        while self._js is None and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._js is None:
            raise RuntimeError('No /joint_states received')
        return dict(zip(self._js.name, self._js.position))

    def _moveit_fk(self, joints: list) -> Pose:
        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names   = ['Link_6']
        rs = RobotState()
        rs.joint_state.name     = ARM_JOINTS
        rs.joint_state.position = joints
        req.robot_state = rs

        fut = self._fk_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        if not fut.done() or fut.result() is None:
            raise RuntimeError('compute_fk call failed')
        return fut.result().pose_stamped[0].pose

    def _moveit_ik(self, pose: Pose, seed: list) -> list:
        req = GetPositionIK.Request()
        r = PositionIKRequest()
        r.group_name            = 'arm'
        r.avoid_collisions      = True
        r.ik_link_name          = 'Link_6'
        from geometry_msgs.msg import PoseStamped
        ps = PoseStamped()
        ps.header.frame_id = 'base_link'
        ps.pose = pose
        r.pose_stamped = ps
        js = JointState()
        js.name     = ARM_JOINTS
        js.position = seed
        rs = RobotState()
        rs.joint_state = js
        r.robot_state = rs
        req.ik_request = r

        fut = self._ik_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        if not fut.done() or fut.result() is None:
            raise RuntimeError('compute_ik call failed')
        res = fut.result()
        by_name = dict(zip(
            res.solution.joint_state.name,
            res.solution.joint_state.position
        ))
        return [by_name.get(j, 0.0) for j in ARM_JOINTS]

    # ── test blocks ──────────────────────────────────────────────────────────

    def test_fk_vs_moveit(self, joints: list, label: str):
        """Kendi FK'mız ile MoveIt FK'yı karşılaştır."""
        print(f'\n{BOLD}[FK karşılaştırma] {label}{RST}')
        print(f'  Joints: {[round(j, 3) for j in joints]}')

        our  = self._fk.compute_pose(joints)
        mvit = self._moveit_fk(joints)

        print(f'  {"":20s}  {"x":>8}  {"y":>8}  {"z":>8}')
        print(f'  {"Python FK":20s}  {our.position.x:>8.4f}  '
              f'{our.position.y:>8.4f}  {our.position.z:>8.4f}')
        print(f'  {"MoveIt FK":20s}  {mvit.position.x:>8.4f}  '
              f'{mvit.position.y:>8.4f}  {mvit.position.z:>8.4f}')

        pos_err = _pos_error(our.position, mvit.position)
        ori_err = _ori_error(our.orientation, mvit.orientation)
        print(f'  Pozisyon farkı : {_fmt_mm(pos_err)}')
        print(f'  Oryantasyon    : {_fmt_deg(ori_err)}')
        return pos_err, ori_err

    def test_ik_roundtrip(self, joints: list, label: str):
        """FK → Python IK → FK roundtrip hatası."""
        print(f'\n{BOLD}[IK roundtrip] {label}{RST}')
        target    = self._fk.compute_pose(joints)
        solution  = self._ik.solve_jacobian(target, seed=joints, max_iterations=300)
        recovered = self._fk.compute_pose(solution)

        pos_err = _pos_error(recovered.position, target.position)
        ori_err = _ori_error(recovered.orientation, target.orientation)
        print(f'  Orijinal joints : {[round(j, 3) for j in joints]}')
        print(f'  IK çözümü       : {[round(j, 3) for j in solution]}')
        print(f'  Pozisyon hatası : {_fmt_mm(pos_err)}')
        print(f'  Oryantasyon     : {_fmt_deg(ori_err)}')
        return pos_err, ori_err

    def test_moveit_ik(self, joints: list, label: str):
        """MoveIt pick_ik çözümünü FK ile doğrula."""
        print(f'\n{BOLD}[pick_ik doğrulama] {label}{RST}')
        target = self._moveit_fk(joints)

        try:
            sol_joints = self._moveit_ik(target, seed=joints)
        except RuntimeError as e:
            print(f'  {ERR} pick_ik çağrısı başarısız: {e}')
            return None, None

        recovered = self._moveit_fk(sol_joints)

        pos_err = _pos_error(recovered.position, target.position)
        ori_err = _ori_error(recovered.orientation, target.orientation)
        print(f'  Hedef    : x={target.position.x:.4f} y={target.position.y:.4f} '
              f'z={target.position.z:.4f}')
        print(f'  IK joints: {[round(j, 3) for j in sol_joints]}')
        print(f'  FK(IK)   : x={recovered.position.x:.4f} y={recovered.position.y:.4f} '
              f'z={recovered.position.z:.4f}')
        print(f'  Pozisyon hatası : {_fmt_mm(pos_err)}')
        print(f'  Oryantasyon     : {_fmt_deg(ori_err)}')

        # Python FK ile MoveIt FK farkı (IK çözümü için)
        our_fk = self._fk.compute_pose(sol_joints)
        fk_diff = _pos_error(our_fk.position, recovered.position)
        print(f'  Python FK vs MoveIt FK (IK joints): {_fmt_mm(fk_diff)}')
        return pos_err, ori_err

    def test_hover_pose(self, x: float, y: float, z: float):
        """Belirli bir hover koordinatı için IK çözümünü test et."""
        print(f'\n{BOLD}[Hover IK testi] x={x:.3f} y={y:.3f} z={z:.3f}{RST}')

        target = Pose()
        target.position.x = x
        target.position.y = y
        target.position.z = z
        # Gripper aşağı bakış: 180° Y ekseni
        target.orientation.x = 0.0
        target.orientation.y = 1.0
        target.orientation.z = 0.0
        target.orientation.w = 0.0

        j1_dir = math.atan2(y, x)
        seed   = [j1_dir, 0.5, -0.5, 0.0, 1.0, 0.0]

        sol    = self._ik.solve_jacobian(target, seed=seed, max_iterations=300)
        result = self._fk.compute_pose(sol)

        pos_err = _pos_error(result.position, target.position)
        ori_err = _ori_error(result.orientation, target.orientation)

        print(f'  Python IK çözümü : {[round(j, 3) for j in sol]}')
        print(f'  FK(IK)           : x={result.position.x:.4f} '
              f'y={result.position.y:.4f} z={result.position.z:.4f}')
        print(f'  Pozisyon hatası  : {_fmt_mm(pos_err)}')
        print(f'  Oryantasyon      : {_fmt_deg(ori_err)}')
        print(f'  Joint_3 (cobra?) : {math.degrees(sol[2]):.1f}°'
              f'  {"(cobra riski!)" if abs(sol[2]) > 2.5 else ""}')

    # ── ana çalıştırma ────────────────────────────────────────────────────────

    def run(self):
        # Servisler hazır olana kadar bekle
        for svc, name in [(self._fk_cli, '/compute_fk'),
                          (self._ik_cli, '/compute_ik')]:
            print(f'  {name} bekleniyor...', end='', flush=True)
            if not svc.wait_for_service(timeout_sec=10.0):
                print(f' {ERR} bulunamadı! (MoveIt çalışıyor mu?)')
                return
            print(f' {OK}')

        # Mevcut joint state al
        print('\nMevcut joint state alınıyor...')
        js_dict  = self._wait_joint_state()
        cur_joints = [js_dict.get(j, 0.0) for j in ARM_JOINTS]
        print(f'  Mevcut joints: {[round(j, 3) for j in cur_joints]}')

        print(f'\n{"="*60}')
        print(f'{BOLD}1. FK DOĞRULAMA — Python FK vs MoveIt FK{RST}')
        print(f'{"="*60}')

        # SRDF home: [π/2, 0, 0, 0, 0, 0]
        home_joints = [1.5708, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.test_fk_vs_moveit(home_joints, 'SRDF home [π/2, 0, 0, 0, 0, 0]')

        # Tipik hover konfigürasyonu
        hover_joints = [1.0, 0.5, -0.5, 0.0, 1.0, 0.0]
        self.test_fk_vs_moveit(hover_joints, 'hover benzeri konfig')

        # Mevcut pozisyon
        self.test_fk_vs_moveit(cur_joints, 'mevcut robot pozisyonu')

        print(f'\n{"="*60}')
        print(f'{BOLD}2. PYTHON IK ROUNDTRIP{RST}')
        print(f'{"="*60}')

        self.test_ik_roundtrip(home_joints,  'SRDF home')
        self.test_ik_roundtrip(hover_joints, 'hover benzeri konfig')

        print(f'\n{"="*60}')
        print(f'{BOLD}3. pick_ik (MoveIt) DOĞRULAMA{RST}')
        print(f'{"="*60}')

        self.test_moveit_ik(home_joints,  'SRDF home → MoveIt IK → FK')
        self.test_moveit_ik(hover_joints, 'hover konfig → MoveIt IK → FK')

        print(f'\n{"="*60}')
        print(f'{BOLD}4. HOVER POZİSYON IK TESTİ{RST}')
        print(f'{"="*60}')

        # Tipik hover pozisyonları
        for (x, y, z) in [(0.20, 0.10, 0.32), (0.25, 0.00, 0.30),
                           (0.15, -0.10, 0.32), (0.30, 0.15, 0.28)]:
            self.test_hover_pose(x, y, z)

        print(f'\n{"="*60}')
        print(f'{BOLD}SONUÇ YORUMLAMA:{RST}')
        print(f'{"="*60}')
        print(f'  {OK}  < 5mm   → sorun yok')
        print(f'  {WARN}  5-20mm  → FK/IK uyumsuzluğu (seed/tuning sorunu)')
        print(f'  {ERR}  > 20mm  → FK zinciri hatalı (URDF transform sorunu)')
        print()


def main():
    rclpy.init()
    node = KinematicsDiag()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'\n{ERR} Hata: {e}')
        import traceback; traceback.print_exc()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
