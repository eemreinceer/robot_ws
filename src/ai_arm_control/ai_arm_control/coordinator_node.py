"""
AI Arm Coordinator — Pick-and-Place Pipeline v4
================================================
Her adım kendi bağımsız IK çözümüyle sırayla uygulanır.

Pipeline sırası:
  ADIM 1  DETECTING / CONFIRMING   — Kameradan kutu koordinatları
  ADIM 2  HOVER                    — 15 cm yukarı, position-only IK (PTP)
  ADIM 3  GRIPPER_OPEN             — Kutu genişliğine göre kavrama senaryosu
  ADIM 4a GRASP_DESCENT            — tcp → grasp noktası, full-6DOF IK (LIN)
  ADIM 4b GRASPING                 — Adımlı gripper kapanışı + attach
  ADIM 4c GRASP_LIFT               — tcp → hover yüksekliği, IK (LIN)
  ADIM 5  HOME_WITH_BOX            — Joint-space PTP → home (düşük hız)
  ADIM 6a PLACE_DESCENT            — tcp → yere indirme IK (OMPL/LIN)
  ADIM 6b RELEASING                — Gripper aç + detach
  ADIM 6c PLACE_RETREAT            — tcp → güvenli yükseklik IK (OMPL)
  SON     RETURNING_HOME           — Joint-space PTP → home
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Vector3, Pose, Quaternion
from sensor_msgs.msg import JointState
from std_msgs.msg import String, Float64
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from ai_arm_control.gripper_calculator import compute_gripper_steps, span_to_joint_angle
from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.gripper_fk import DEFAULT_LINK6_TIP_OFFSET_Z

_STATUS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# Sabit: gripper-down quaternion (180° Y dönüşü)
_GRIPPER_DOWN = Quaternion(x=0.0, y=1.0, z=0.0, w=0.0)

# Joint_2 URDF Z-yaw offset: arm_controller ile aynı değer
_J2_YAW_OFFSET = 1.2093

# Sweep pozu: J1 hedefe dönük, J2-J6 sabit yatay geçiş konfig
# Arm yere paralel (~0.32m), IK analiz sonucu. TCP z≈0.32m.
_SWEEP_J2 = -1.20   # omuz ileri (daha az eğik → collision margin)
_SWEEP_J3 =  0.50   # dirsek orta bükük
_SWEEP_J4 =  0.0
_SWEEP_J5 = -1.87   # bilek: J2+J3+J5 ≈ -2.57 ≈ -π*0.82 → gripper neredeyse aşağı
_SWEEP_J6 =  0.0

_ARM_JOINTS = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']


class Step:
    """Pipeline adım sabitleri — her adım bağımsız IK çözümü üretir."""
    # Adım 1: Kamera
    IDLE              = 'IDLE'
    DETECTING         = 'DETECTING'          # 1. İlk tespit
    CONFIRMING        = 'CONFIRMING'         # 1. Tutarlılık doğrulama

    # Adım 2: Dönüş + Hover
    SWEEP             = 'SWEEP'             # 2a. position-only PTP — kol yatay, J1 döner
    HOVER             = 'HOVER'             # 2b. gripper-down PTP — hover yüksekliğine çık

    # Adım 3: Gripper senaryosu
    GRIPPER_OPEN      = 'GRIPPER_OPEN'       # 3. Açılma bekleniyor

    # Adım 4: Kavrama + yükseltme
    GRASP_DESCENT     = 'GRASP_DESCENT'      # 4a. LIN iniş — bağımsız IK
    GRASPING          = 'GRASPING'           # 4b. Gripper kapanışı
    GRASP_LIFT        = 'GRASP_LIFT'         # 4c. LIN yükseliş — bağımsız IK

    # Adım 5: Home (kutuyla)
    HOME_WITH_BOX     = 'HOME_WITH_BOX'      # 5. Joint-space PTP

    # Adım 6: Bırakma
    PLACE_DESCENT     = 'PLACE_DESCENT'      # 6a. Yere inme — bağımsız IK
    RELEASING         = 'RELEASING'          # 6b. Gripper aç + detach
    PLACE_RETREAT     = 'PLACE_RETREAT'      # 6c. Güvenli çekilme — bağımsız IK

    # Kurtarma
    RETURNING_HOME    = 'RETURNING_HOME'


class CoordinatorNode(Node):

    def __init__(self):
        super().__init__('coordinator_node')
        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        # --- Parametreler ---
        self.declare_parameter('confirmation_count',       3)
        self.declare_parameter('confirmation_tolerance',   0.15)
        self.declare_parameter('detection_timeout',        15.0)
        self.declare_parameter('motion_timeout',           30.0)
        self.declare_parameter('hover_wait_seconds',       3.0)
        self.declare_parameter('gripper_adjust_seconds',   2.0)
        self.declare_parameter('gripper_grasp_seconds',    6.0)
        self.declare_parameter('grab_wait_seconds',        0.5)
        self.declare_parameter('min_grasp_z',              0.07)   # J3 zemin çarpışması için min TCP yüksekliği
        self.declare_parameter('approach_z_offset',        0.15)   # hover offset (tcp)
        self.declare_parameter('retreat_z_offset',         0.12)
        self.declare_parameter('drop_lower_z_offset',      0.03)
        self.declare_parameter('drop_retreat_z',           0.15)
        self.declare_parameter('grasp_height_fraction',    0.30)
        self.declare_parameter('ground_plane_z',           0.025)
        self.declare_parameter('gripper_tip_offset',       DEFAULT_LINK6_TIP_OFFSET_Z)  # artık 0.0
        self.declare_parameter('default_grasp_z_offset',   0.08)
        self.declare_parameter('safety_margin_m',          0.020)
        self.declare_parameter('grip_compression_ratio',   0.25)
        self.declare_parameter('gripper_grasp_span_m',     -1.0)
        self.declare_parameter('gripper_close_steps',      5)
        self.declare_parameter('gripper_step_delay_sec',   0.3)
        self.declare_parameter('home_with_box_velocity_scale', 0.15)
        self.declare_parameter('max_pick_attempts',        3)
        self.declare_parameter('descent_velocity_scale',   0.1)
        # (eski parametreler — geriye uyumluluk)
        self.declare_parameter('auto_restart',             True)
        self.declare_parameter('stop_after_lift',          False)
        self.declare_parameter('return_home_with_box',     True)
        self.declare_parameter('cooldown_seconds',         3.0)

        self._fk = ForwardKinematics()

        # Home EE pose (FK: J1=π/2, geri kalanı 0)
        _home_ee = self._fk.compute_pose([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0])
        self._home_ee_x = float(_home_ee.position.x)
        self._home_ee_y = float(_home_ee.position.y)
        self._home_ee_orient = _home_ee.orientation

        # --- Callback grupları ---
        self._vision_cg  = MutuallyExclusiveCallbackGroup()
        self._status_cg  = MutuallyExclusiveCallbackGroup()
        self._timer_cg   = MutuallyExclusiveCallbackGroup()
        self._dim_cg     = MutuallyExclusiveCallbackGroup()

        # --- Subscriber'lar ---
        self.create_subscription(PoseStamped, '/detected_object',
                                 self._on_detection, 10,
                                 callback_group=self._vision_cg)
        self.create_subscription(Vector3, '/detected_object_dimensions',
                                 self._on_dimensions, 10,
                                 callback_group=self._dim_cg)
        self.create_subscription(String, '/arm_status',
                                 self._on_arm_status, _STATUS_QOS,
                                 callback_group=self._status_cg)

        # --- Publisher'lar ---
        self._target_pub      = self.create_publisher(PoseStamped, '/target_pose', 10)
        self._planner_pub     = self.create_publisher(String, '/planner_type', 10)
        self._named_pub       = self.create_publisher(String, '/named_target', 10)
        self._joint_target_pub = self.create_publisher(JointState, '/joint_target', 10)
        self._gripper_pub     = self.create_publisher(String, '/gripper/command', 10)
        self._gripper_span_pub = self.create_publisher(Float64, '/gripper/target_span', 10)
        self._status_pub      = self.create_publisher(String, '/coordinator_status', 10)
        self._path_constraint_pub = self.create_publisher(String, '/path_constraint_mode', 10)
        self._attach_pub      = self.create_publisher(
            AttachedCollisionObject, '/planning_scene/attach_object', 10)
        self._detach_pub      = self.create_publisher(
            String, '/planning_scene/detach_object', 10)

        # --- Durum ---
        self._step                   = Step.IDLE
        self._arm_status             = 'UNKNOWN'
        self._confirmed_detections   = []
        self._last_detection         = None
        self._object_dimensions      = None
        self._hover_dim_samples      = 0
        self._pick_attempts          = 0
        self._descent_retry          = 0
        self._retreat_retry          = 0
        self._grasp_phase            = None   # 'OPEN' | 'CLOSING'
        self._t_step                 = None   # adım başlangıç zamanı
        self._t_detection            = None

        # Adım 4c ve 6 için kutu konumunu sakla
        self._grasp_x = 0.0
        self._grasp_y = 0.0

        self._startup_time = self._now()
        self.create_timer(0.5, self._tick, callback_group=self._timer_cg)
        self.get_logger().info('Pick-and-Place Pipeline v4 hazır.')
        self._pub_status()

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------

    def _now(self) -> Time:
        return self.get_clock().now()

    def _elapsed(self, since: Time) -> float:
        if since is None:
            return 0.0
        return (self._now() - since).nanoseconds / 1e9

    def _pub_status(self):
        self._status_pub.publish(String(data=self._step))

    def _wait_arm(self) -> str:
        """Mevcut arm_status döndür."""
        return self._arm_status

    # ------------------------------------------------------------------
    # Adım 1 — Koordinat hesaplama yardımcıları
    # ------------------------------------------------------------------

    def _avg_pose(self) -> PoseStamped:
        """Onaylı tespitlerden ortalama kutu pozu."""
        ps = PoseStamped()
        ps.header.frame_id = 'world'
        ps.header.stamp = self._now().to_msg()
        n = len(self._confirmed_detections)
        ps.pose.position.x = sum(d.pose.position.x for d in self._confirmed_detections) / n
        ps.pose.position.y = sum(d.pose.position.y for d in self._confirmed_detections) / n
        ps.pose.position.z = self._confirmed_detections[-1].pose.position.z
        ps.pose.orientation = _GRIPPER_DOWN
        return ps

    def _is_consistent(self, msg: PoseStamped) -> bool:
        if not self._confirmed_detections:
            return True
        last = self._confirmed_detections[-1]
        tol = self.get_parameter('confirmation_tolerance').value
        dx = msg.pose.position.x - last.pose.position.x
        dy = msg.pose.position.y - last.pose.position.y
        return math.hypot(dx, dy) < tol

    # ------------------------------------------------------------------
    # Adım 2 — Hover z hesabı (tcp)
    # ------------------------------------------------------------------

    def _hover_z(self, grasp_z: float) -> float:
        raw = grasp_z + self.get_parameter('approach_z_offset').value
        # Minimum hover z — 90 derecelik omuz/dirsek açısı için yüksekliği 0.45'e çıkarıyoruz
        return max(raw, 0.45)

    # ------------------------------------------------------------------
    # Adım 3 — Gripper senaryosu
    # ------------------------------------------------------------------

    def _box_width(self) -> float:
        if self._object_dimensions is not None:
            return float(max(self._object_dimensions.x, self._object_dimensions.y))
        return 0.05

    def _open_span(self) -> float:
        return self._box_width() + self.get_parameter('safety_margin_m').value

    def _grasp_span(self) -> float:
        fixed = self.get_parameter('gripper_grasp_span_m').value
        if fixed > 0.0:
            return fixed
        ratio = self.get_parameter('grip_compression_ratio').value
        return max(0.0, self._box_width() * (1.0 - ratio))

    # ------------------------------------------------------------------
    # Adım 2/4a/4c/6a/6c — IK çözümü üretme (hedef pose gönder)
    # ------------------------------------------------------------------

    def _compute_grasp_z(self) -> float:
        """
        ADIM 4a için tcp hedef z.
        tcp = kavrama noktası (parmak uçları arası merkez).
        tcp_z = ground_z + box_height * fraction
        min_grasp_z ile sınırlanır → J3 zemini geçmez.
        """
        min_z = self.get_parameter('min_grasp_z').value
        if self._object_dimensions is not None:
            z = (self.get_parameter('ground_plane_z').value
                 + self._object_dimensions.z
                 * self.get_parameter('grasp_height_fraction').value)
            return max(z, min_z)
        return max(self.get_parameter('default_grasp_z_offset').value, min_z)

    def _compute_drop_z(self) -> float:
        """
        ADIM 6a için tcp hedef z (yere bırakma).
        tcp_z = ground_z + box_half_height + drop_offset
        """
        ground_z    = self.get_parameter('ground_plane_z').value
        drop_offset = self.get_parameter('drop_lower_z_offset').value
        half_h      = (float(self._object_dimensions.z) / 2.0
                       if self._object_dimensions else 0.025)
        return ground_z + half_h + drop_offset

    def _ik_send(self, x, y, z, planner: str, orientation: Quaternion = None):
        """
        Bağımsız IK çözümü üret ve hareketi başlat.
        orientation=None → position-only (elbow konfigürasyonu serbest).
        orientation verilmişse → full-6DOF gripper-down IK.
        """
        self._arm_status = 'UNKNOWN'
        pose = PoseStamped()
        ori_mode = 'explicit' if orientation is not None else 'none'
        pose.header.frame_id = f'world|planner={planner}|orientation={ori_mode}'
        pose.header.stamp = self._now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        pose.pose.orientation = (orientation if orientation is not None
                                 else Quaternion(x=0.0, y=0.0, z=0.0, w=1.0))
        # Planner'ı önce gönder (race condition önlemi)
        self._planner_pub.publish(String(data=planner))
        self._target_pub.publish(pose)
        self.get_logger().info(
            f'[IK] {self._step} → planner={planner} '
            f'pos=({x:.3f},{y:.3f},{z:.3f}) '
            f'ori={"gripper-down" if orientation else "free"}'
        )

    def _send_sweep(self, tx: float, ty: float):
        """Direkt joint-space PTP: J1 hedefe dönük, kol yatay geçiş pozunda.

        IK yok — arm_controller /joint_target'i doğrudan _send_joint_goal'a verir.
        J1 = atan2(ty, tx) - J2_YAW_OFFSET  →  nesneye dönük
        J2-J6 = sabit yatay konfig           →  kol yere paralel, takla yok.
        """
        import math as _m
        j1 = _m.atan2(ty, tx) - _J2_YAW_OFFSET
        j1 = max(-3.14, min(3.14, j1))
        positions = [j1, _SWEEP_J2, _SWEEP_J3, _SWEEP_J4, _SWEEP_J5, _SWEEP_J6]

        js = JointState()
        js.header.stamp = self._now().to_msg()
        js.name     = _ARM_JOINTS
        js.position = positions

        self._arm_status = 'UNKNOWN'
        self._joint_target_pub.publish(js)
        self.get_logger().info(
            f'[SWEEP] joint_target gonderildi: '
            f'J1={j1:.3f}r  J2={_SWEEP_J2}  J3={_SWEEP_J3}  '
            f'J5={_SWEEP_J5}  (tx={tx:.3f}, ty={ty:.3f})')

    def _send_home(self, with_box: bool = False):
        target = 'home_with_box' if with_box else 'home'
        self._named_pub.publish(String(data=target))
        self._arm_status = 'UNKNOWN'
        self._t_step = self._now()
        self.get_logger().info(f'[IK] {self._step} → named_target={target}')

    def _send_gripper(self, command: str, span: float = None):
        msg = String()
        if span is not None:
            msg.data = f'{command}:{float(span):.6f}'
            self._gripper_span_pub.publish(Float64(data=float(span)))
        else:
            msg.data = command
        self._gripper_pub.publish(msg)

    # ------------------------------------------------------------------
    # Collision object
    # ------------------------------------------------------------------

    def _attach_box(self):
        aco = AttachedCollisionObject()
        aco.link_name = 'tcp'
        aco.touch_links = ['tcp', 'Link_6', 'Gripper_link1', 'Gripper_link2']
        aco.object.id = 'grasped_box'
        aco.object.header.frame_id = 'tcp'
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        dims = ([float(self._object_dimensions.x),
                 float(self._object_dimensions.y),
                 float(self._object_dimensions.z)]
                if self._object_dimensions else [0.04, 0.04, 0.04])
        box.dimensions = dims
        p = Pose()
        p.position.z = 0.0   # tcp zaten temas noktasında
        p.orientation.w = 1.0
        aco.object.primitives.append(box)
        aco.object.primitive_poses.append(p)
        aco.object.operation = CollisionObject.ADD
        self._attach_pub.publish(aco)
        self.get_logger().info('Kutu tcp\'ye eklendi (AttachedCollisionObject).')

    def _detach_box(self):
        self._detach_pub.publish(String(data='grasped_box'))
        self.get_logger().info('Kutu ayrıldı (DetachCollisionObject).')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_detection(self, msg: PoseStamped):
        if self._step not in (Step.IDLE, Step.DETECTING, Step.CONFIRMING,
                              Step.HOVER, Step.GRIPPER_OPEN):
            return
        # Startup grace period: ignore detections for first 5s
        if self._elapsed(self._startup_time) < 5.0:
            return
        self._last_detection = msg
        if self._step == Step.IDLE:
            self._step = Step.DETECTING
            self._confirmed_detections = [msg]
            self._t_detection = self._now()
            self.get_logger().info('ADIM 1: Nesne tespiti başladı.')
        elif self._step in (Step.DETECTING, Step.CONFIRMING):
            self._step = Step.CONFIRMING
            if self._is_consistent(msg):
                self._confirmed_detections.append(msg)
            else:
                self._confirmed_detections = [msg]
        elif self._step == Step.HOVER:
            if self._is_consistent(msg):
                self._confirmed_detections.append(msg)
            else:
                self._confirmed_detections = [msg]

    def _on_dimensions(self, msg: Vector3):
        self._object_dimensions = msg
        if self._step in (Step.HOVER, Step.GRIPPER_OPEN,
                          Step.GRASP_DESCENT, Step.GRASPING):
            self._hover_dim_samples += 1
            self.get_logger().info(
                f'Boyut: {msg.x:.3f}×{msg.y:.3f}×{msg.z:.3f} m')

    def _on_arm_status(self, msg: String):
        self._arm_status = msg.data

    # ------------------------------------------------------------------
    # Pipeline tick (0.5 Hz)
    # ------------------------------------------------------------------

    def _tick(self):
        # ──────────────────────────────────────────────────────────────
        # ADIM 1 — Kamera koordinatları
        # ──────────────────────────────────────────────────────────────
        if self._step == Step.DETECTING:
            if self._elapsed(self._t_detection) > self.get_parameter('detection_timeout').value:
                self.get_logger().warning('Tespit zaman aşımı → IDLE')
                self._step = Step.IDLE

        elif self._step == Step.CONFIRMING:
            n_req = self.get_parameter('confirmation_count').value
            if len(self._confirmed_detections) >= n_req:
                pose = self._avg_pose()
                self.get_logger().info(
                    f'ADIM 1 ✓ Kutu konumu: '
                    f'({pose.pose.position.x:.3f}, '
                    f'{pose.pose.position.y:.3f}, '
                    f'{pose.pose.position.z:.3f})')
                # Gripper'ı erken aç (hover sırasında yerleşir)
                span = self._open_span()
                self._send_gripper('open_span', span=span)
                self.get_logger().info(f'Gripper açılıyor: {span:.3f} m')

                # ──────────────────────────────────────────────────────
                # ADIM 2a — SWEEP: direkt joint-space PTP, IK yok
                # J1 nesneye döner, J2-J6 sabit yatay konfig.
                # Kol yere paralel döner, takla atmaz.
                # ──────────────────────────────────────────────────────
                self.get_logger().info(
                    f'ADIM 2a: Sweep joint-goal → '
                    f'nesne=({pose.pose.position.x:.3f},{pose.pose.position.y:.3f})')
                self._send_sweep(pose.pose.position.x, pose.pose.position.y)
                self._step = Step.SWEEP
                self._t_step = self._now()
                self._hover_dim_samples = 0

        # ──────────────────────────────────────────────────────────────
        # ADIM 2a — SWEEP yürütme
        # Kol yatay pozisyona gelince gripper-down ile hover'a çık.
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.SWEEP:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 2a ✓ Sweep pozu: kol yatay, J1 hedef yönünde.')
                if not self._confirmed_detections and self._last_detection:
                    self._confirmed_detections = [self._last_detection]
                pose = self._avg_pose()
                grasp_z = self._compute_grasp_z()
                h_z = self._hover_z(grasp_z)
                self.get_logger().info(
                    f'ADIM 2b: Hover IK üretiliyor → tcp=({pose.pose.position.x:.3f},'
                    f'{pose.pose.position.y:.3f},{h_z:.3f}) [gripper-down PTP]')
                self._path_constraint_pub.publish(String(data='gripper_down'))
                self._ik_send(
                    pose.pose.position.x,
                    pose.pose.position.y,
                    h_z,
                    planner='PTP',
                    orientation=_GRIPPER_DOWN,
                )
                self._step = Step.HOVER
                self._t_step = self._now()
                self._hover_dim_samples = 0

            elif status in ('ABORTED', 'REJECTED'):
                self._pick_attempts += 1
                max_att = self.get_parameter('max_pick_attempts').value
                if self._pick_attempts < max_att and self._confirmed_detections:
                    self.get_logger().warning(
                        f'Sweep basarisiz ({self._pick_attempts}/{max_att}), '
                        f'tekrar deneniyor...')
                    pose = self._avg_pose()
                    self._send_sweep(pose.pose.position.x, pose.pose.position.y)
                    self._t_step = self._now()
                else:
                    self.get_logger().error('Sweep basarisiz → HOME')
                    self._go_home_recovery()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('Sweep zaman asimi → HOME')
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # ADIM 2b — Hover bekleme (hover'dayken boyutu ve pozu güncelle)
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.HOVER:
            status = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 2 ✓ Hover pozisyonuna ulaşıldı.')
                # Hover'da bekleme başlat — boyut örnekleri topla
                self._t_step = self._now()
                self._confirmed_detections = []
                self._step = Step.GRIPPER_OPEN

            elif status in ('ABORTED', 'REJECTED'):
                self._pick_attempts += 1
                max_att = self.get_parameter('max_pick_attempts').value
                if self._pick_attempts < max_att and self._confirmed_detections:
                    self.get_logger().warning(
                        f'Hover başarısız ({self._pick_attempts}/{max_att}), '
                        f'OMPL ile tekrar deneniyor…')
                    pose = self._avg_pose()
                    grasp_z = self._compute_grasp_z()
                    self._ik_send(
                        pose.pose.position.x, pose.pose.position.y,
                        self._hover_z(grasp_z),
                        planner='ompl/RRTConnect', orientation=_GRIPPER_DOWN)
                    self._t_step = self._now()
                else:
                    self.get_logger().error('Hover başarısız → HOME')
                    self._go_home_recovery()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('Hover zaman aşımı → HOME')
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # ADIM 3 — Gripper kavrama senaryosu
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.GRIPPER_OPEN:
            hover_wait = self.get_parameter('hover_wait_seconds').value
            adj_wait   = self.get_parameter('gripper_adjust_seconds').value
            elapsed    = self._elapsed(self._t_step)

            # Hover boyunca boyut örneği beklenir; zaman aşımında son bilinene geç
            have_dims = self._hover_dim_samples > 0
            if not have_dims and elapsed < hover_wait:
                return

            if elapsed < adj_wait:
                return  # gripper açılma süresi

            open_sp  = self._open_span()
            grasp_sp = self._grasp_span()
            grasp_z  = self._compute_grasp_z()
            self.get_logger().info(
                f'ADIM 3 ✓ Kavrama senaryosu: '
                f'genişlik={self._box_width():.3f} m, '
                f'open={open_sp:.3f} m, grasp={grasp_sp:.3f} m, '
                f'grasp_z={grasp_z:.3f} m')

            # Güncel pose al
            if not self._confirmed_detections and self._last_detection:
                self._confirmed_detections = [self._last_detection]
            pose = self._avg_pose()
            self._grasp_x = pose.pose.position.x
            self._grasp_y = pose.pose.position.y

            # ──────────────────────────────────────────────────────────
            # ADIM 4a — İniş (Cartesian Path: düz-çizgi, gripper-down)
            # ──────────────────────────────────────────────────────────
            self.get_logger().info(
                f'ADIM 4a: İniş Cartesian path → tcp=({self._grasp_x:.3f},'
                f'{self._grasp_y:.3f},{grasp_z:.3f}) [gripper-down CARTESIAN]')
            self._path_constraint_pub.publish(String(data='gripper_down'))
            self._ik_send(
                self._grasp_x, self._grasp_y, grasp_z,
                planner='CARTESIAN',
                orientation=_GRIPPER_DOWN,
            )
            self._step  = Step.GRASP_DESCENT
            self._t_step = self._now()
            self._descent_retry = 0

        # ──────────────────────────────────────────────────────────────
        # ADIM 4a — İniş yürütme
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.GRASP_DESCENT:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 4a ✓ Kavrama yüksekliğine ulaşıldı.')
                # Önce bir kez daha aç (tam pozisyon hizalaması)
                self._send_gripper('open_span', span=self._open_span())
                self._grasp_phase = 'OPEN'
                self._step  = Step.GRASPING
                self._t_step = self._now()

            elif status in ('ABORTED', 'REJECTED'):
                if self._descent_retry == 0:
                    self.get_logger().warning('LIN iniş başarısız, PTP ile tekrar deneniyor…')
                    grasp_z = self._compute_grasp_z()
                    self._ik_send(
                        self._grasp_x, self._grasp_y, grasp_z,
                        planner='ompl/RRTConnect',
                        orientation=_GRIPPER_DOWN)
                    self._descent_retry = 1
                    self._t_step = self._now()
                else:
                    self.get_logger().error('İniş başarısız → HOME')
                    self._go_home_recovery()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('İniş zaman aşımı → HOME')
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # ADIM 4b — Kavrama işlemi (adımlı gripper kapanışı + attach)
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.GRASPING:
            adj_wait   = self.get_parameter('gripper_adjust_seconds').value
            grasp_wait = self.get_parameter('gripper_grasp_seconds').value

            if self._grasp_phase == 'OPEN':
                if self._elapsed(self._t_step) >= adj_wait:
                    grasp_sp = self._grasp_span()
                    self.get_logger().info(
                        f'ADIM 4b: Gripper kapanıyor → {grasp_sp:.3f} m '
                        f'({self.get_parameter("gripper_close_steps").value} adım)')
                    self._send_gripper('close_steps', span=grasp_sp)
                    self._grasp_phase = 'CLOSING'
                    self._t_step = self._now()

            elif self._grasp_phase == 'CLOSING':
                if self._elapsed(self._t_step) >= grasp_wait:
                    self.get_logger().info('ADIM 4b ✓ Gripper kapalı. Kutu eklendi.')
                    self._attach_box()

                    # ──────────────────────────────────────────────────
                    # ADIM 4c — Yükseliş (Cartesian Path: düz-çizgi, gripper-down)
                    # ──────────────────────────────────────────────────
                    grasp_z = self._compute_grasp_z()
                    lift_z  = self._hover_z(grasp_z)
                    self.get_logger().info(
                        f'ADIM 4c: Yükseliş Cartesian path → tcp=({self._grasp_x:.3f},'
                        f'{self._grasp_y:.3f},{lift_z:.3f}) [gripper-down CARTESIAN]')
                    self._path_constraint_pub.publish(String(data='gripper_down'))
                    self._ik_send(
                        self._grasp_x, self._grasp_y, lift_z,
                        planner='CARTESIAN',
                        orientation=_GRIPPER_DOWN,
                    )
                    self._step  = Step.GRASP_LIFT
                    self._t_step = self._now()
                    self._retreat_retry = 0

        # ──────────────────────────────────────────────────────────────
        # ADIM 4c — Yükseliş yürütme
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.GRASP_LIFT:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 4c ✓ Hover\'a geri döndü (kutuyla).')

                # ──────────────────────────────────────────────────────
                # ADIM 5 — Home IK çözümü (joint-space PTP, düşük hız)
                # ──────────────────────────────────────────────────────
                self._path_constraint_pub.publish(String(data='none'))
                self.get_logger().info(
                    'ADIM 5: Home IK üretiliyor → joint-space PTP (home_with_box)')
                self._step = Step.HOME_WITH_BOX
                self._send_home(with_box=True)

            elif status in ('ABORTED', 'REJECTED'):
                self._retreat_retry += 1
                if self._retreat_retry < 3:
                    self.get_logger().warning(
                        f'Yükseliş başarısız ({self._retreat_retry}/3), tekrar…')
                    grasp_z = self._compute_grasp_z()
                    self._ik_send(
                        self._grasp_x, self._grasp_y,
                        self._hover_z(grasp_z),
                        planner='ompl/RRTConnect',
                        orientation=_GRIPPER_DOWN)
                    self._t_step = self._now()
                else:
                    self.get_logger().error('Yükseliş başarısız → detach + HOME')
                    self._detach_box()
                    self._go_home_recovery()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('Yükseliş zaman aşımı → detach + HOME')
                self._detach_box()
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # ADIM 5 — Home yürütme (kutuyla)
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.HOME_WITH_BOX:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 5 ✓ Home pozisyonuna ulaşıldı (kutuyla).')

                # ──────────────────────────────────────────────────────
                # ADIM 6a — Bırakma IK çözümü (tcp → yere inme)
                # ──────────────────────────────────────────────────────
                drop_z = self._compute_drop_z()
                self.get_logger().info(
                    f'ADIM 6a: Yere bırakma IK üretiliyor → tcp=({self._home_ee_x:.3f},'
                    f'{self._home_ee_y:.3f},{drop_z:.3f}) [OMPL + gripper-down constraint]')
                self._path_constraint_pub.publish(String(data='gripper_down'))
                self._ik_send(
                    self._home_ee_x, self._home_ee_y, drop_z,
                    planner='ompl/RRTConnect',
                    orientation=self._home_ee_orient,
                )
                self._step  = Step.PLACE_DESCENT
                self._t_step = self._now()

            elif status in ('ABORTED', 'REJECTED'):
                self.get_logger().error('Home hareketi başarısız → detach + HOME')
                self._detach_box()
                self._send_gripper('open')
                self._go_home_recovery()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('Home hareketi zaman aşımı → detach + HOME')
                self._detach_box()
                self._send_gripper('open')
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # ADIM 6a — Bırakma yürütme
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.PLACE_DESCENT:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 6a ✓ Bırakma yüksekliğine ulaşıldı.')
                self._path_constraint_pub.publish(String(data='none'))

                # ──────────────────────────────────────────────────────
                # ADIM 6b — Gripper aç + detach
                # ──────────────────────────────────────────────────────
                self.get_logger().info('ADIM 6b: Gripper açılıyor, kutu bırakılıyor.')
                self._detach_box()
                self._send_gripper('open')
                self._step  = Step.RELEASING
                self._t_step = self._now()

            elif status in ('ABORTED', 'REJECTED'):
                self.get_logger().warning('Bırakma yürütme başarısız — yerinde bırakılıyor.')
                self._path_constraint_pub.publish(String(data='none'))
                self._detach_box()
                self._send_gripper('open')
                self._step  = Step.RELEASING
                self._t_step = self._now()

            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('Bırakma zaman aşımı — yerinde bırakılıyor.')
                self._path_constraint_pub.publish(String(data='none'))
                self._detach_box()
                self._send_gripper('open')
                self._step  = Step.RELEASING
                self._t_step = self._now()

        # ──────────────────────────────────────────────────────────────
        # ADIM 6b — Bırakma bekleme
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.RELEASING:
            if self._elapsed(self._t_step) >= self.get_parameter('grab_wait_seconds').value:
                self.get_logger().info('ADIM 6b ✓ Kutu bırakıldı.')

                # ──────────────────────────────────────────────────────
                # ADIM 6c — Çekilme IK çözümü (tcp → güvenli yükseklik)
                # ──────────────────────────────────────────────────────
                retreat_z = (self.get_parameter('ground_plane_z').value
                             + self.get_parameter('drop_retreat_z').value)
                self.get_logger().info(
                    f'ADIM 6c: Çekilme IK üretiliyor → tcp=({self._home_ee_x:.3f},'
                    f'{self._home_ee_y:.3f},{retreat_z:.3f}) [OMPL]')
                self._ik_send(
                    self._home_ee_x, self._home_ee_y, retreat_z,
                    planner='ompl/RRTConnect',
                    orientation=_GRIPPER_DOWN,
                )
                self._step  = Step.PLACE_RETREAT
                self._t_step = self._now()

        # ──────────────────────────────────────────────────────────────
        # ADIM 6c — Çekilme yürütme
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.PLACE_RETREAT:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('ADIM 6c ✓ Çekilme tamamlandı.')
                self._finish()
            elif status in ('ABORTED', 'REJECTED') or self._elapsed(self._t_step) > timeout:
                self.get_logger().warning('Çekilme başarısız/zaman aşımı → HOME')
                self._go_home_recovery()

        # ──────────────────────────────────────────────────────────────
        # Kurtarma — HOME'a dön
        # ──────────────────────────────────────────────────────────────
        elif self._step == Step.RETURNING_HOME:
            status  = self._arm_status
            timeout = self.get_parameter('motion_timeout').value
            if status == 'SUCCEEDED':
                self.get_logger().info('HOME ✓ Görev tamamlandı → IDLE')
                self._step = Step.IDLE
                self._reset_state()
            elif status in ('ABORTED', 'REJECTED'):
                # Retry only if at least 3s elapsed (avoid flooding move_group)
                if self._elapsed(self._t_step) > 3.0:
                    self.get_logger().warning('HOME hareketi başarısız, yeniden deneniyor…')
                    self._send_home(with_box=False)
            elif self._elapsed(self._t_step) > timeout:
                self.get_logger().error('HOME zaman aşımı → IDLE (zorla)')
                self._step = Step.IDLE
                self._reset_state()

        self._pub_status()

    # ------------------------------------------------------------------
    # Kurtarma / Reset
    # ------------------------------------------------------------------

    def _go_home_recovery(self):
        self._path_constraint_pub.publish(String(data='none'))
        self._step = Step.RETURNING_HOME
        self._send_home(with_box=False)

    def _finish(self):
        """Başarılı görev sonu: home'a dön ve IDLE'a geç."""
        self.get_logger().info('Pipeline tamamlandı — HOME\'a dönülüyor.')
        self._step = Step.RETURNING_HOME
        self._send_home(with_box=False)

    def _reset_state(self):
        self._confirmed_detections = []
        self._last_detection       = None
        self._object_dimensions    = None
        self._hover_dim_samples    = 0
        self._pick_attempts        = 0
        self._descent_retry        = 0
        self._retreat_retry        = 0
        self._grasp_phase          = None
        self._grasp_x              = 0.0
        self._grasp_y              = 0.0


def main(args=None):
    rclpy.init(args=args)
    node = CoordinatorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
