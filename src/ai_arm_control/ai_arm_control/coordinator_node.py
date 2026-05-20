"""
AI Arm Coordinator Node v2
============================
Vision ve Arm Controller arasinda kordinasyon saglayan durum makinesi.

Yeni Ozellikler:
  - APPROACHING: Nesne uzerinden 20cm yukari hover
  - DESCENDING: Cartesian LIN ile guvenli iniş
  - GRASPING: Adaptif gripper (nesne boyutuna gore)
  - PLACING: Bırakma pozisyonu
  - Dinamik nesne boyutu okuma (/detected_object_dimensions)

Durum Akisi:
  IDLE -> DETECTING -> CONFIRMING -> APPROACHING -> DESCENDING ->
  GRASPING -> RETREATING -> MOVING_TO_PLACE -> PLACING -> RELEASING -> IDLE
"""

import math

import rclpy
from rclpy.time import Time, Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Vector3, Pose
from rclpy.node import Node
from std_msgs.msg import String, Float64
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from ai_arm_control.gripper_calculator import (
    compute_gripper_steps,
    span_to_joint_angle,
)
from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.trajectory_planner import TrajectoryPlanner
from ai_arm_control.collision_checker import CollisionChecker, BoundingBox

_STATUS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)


class State:
    """Coordinator durum sabitleri v2."""
    IDLE = 'IDLE'
    DETECTING = 'DETECTING'
    CONFIRMING = 'CONFIRMING'
    PRE_OPEN = 'PRE_OPEN'
    APPROACHING = 'APPROACHING'
    HOVERING = 'HOVERING'
    ADJUSTING_GRIPPER = 'ADJUSTING_GRIPPER'
    DESCENDING = 'DESCENDING'
    GRASPING = 'GRASPING'
    RETREATING = 'RETREATING'
    RETURNING_HOME_WITH_BOX = 'RETURNING_HOME_WITH_BOX'
    DROPPING_AT_HOME = 'DROPPING_AT_HOME'
    MOVING_TO_PLACE = 'MOVING_TO_PLACE'
    PLACING = 'PLACING'
    RELEASING = 'RELEASING'
    RETURNING_HOME = 'RETURNING_HOME'
    COMPLETED = 'COMPLETED'


class CoordinatorNode(Node):
    """Vision ve Arm Controller arasinda koordinasyon saglayan dugum."""

    def __init__(self):
        super().__init__('coordinator_node')

        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        # --- Parametreler ---
        self.declare_parameter('confirmation_count', 3)
        self.declare_parameter('confirmation_tolerance', 0.15)
        self.declare_parameter('cooldown_seconds', 3.0)
        self.declare_parameter('auto_restart', True)
        self.declare_parameter('stop_after_lift', False)
        self.declare_parameter('return_home_with_box', False)
        self.declare_parameter('detection_timeout', 15.0)
        self.declare_parameter('grab_wait_seconds', 0.5)  # legacy; use gripper_grasp_seconds
        self.declare_parameter('hover_wait_seconds', 3.0)
        self.declare_parameter('gripper_adjust_seconds', 2.0)
        self.declare_parameter('gripper_grasp_seconds', 6.0)
        self.declare_parameter('default_grasp_z_offset', 0.08)
        self.declare_parameter('grasp_height_fraction', 0.30)
        self.declare_parameter('ground_plane_z', 0.025)
        self.declare_parameter('gripper_tip_offset', 0.132)
        self.declare_parameter('approach_z_offset', 0.20)
        self.declare_parameter('descent_velocity_scale', 0.1)
        self.declare_parameter('place_x', 0.60)
        self.declare_parameter('place_y', -0.20)
        self.declare_parameter('place_z', 0.25)
        # place_drop_z: the final descent height for releasing the object (lower than place_z)
        self.declare_parameter('place_drop_z', 0.08)
        self.declare_parameter('motion_timeout', 20.0)
        self.declare_parameter('safety_margin_m', 0.020)
        self.declare_parameter('grip_compression_ratio', 0.25)
        self.declare_parameter('gripper_grasp_span_m', -1.0)  # >0 ise sabit span, -1 ise oransal
        self.declare_parameter('gripper_close_steps', 5)
        self.declare_parameter('gripper_step_delay_sec', 0.3)
        self.declare_parameter('retreat_z_offset', 0.12)

        # --- Kinematics & Trajectory Modules ---
        self._fk = ForwardKinematics()
        self._trajectory_planner = TrajectoryPlanner()
        self._collision_checker = CollisionChecker()

        # --- Callback Groups ---
        self._vision_cb_group = MutuallyExclusiveCallbackGroup()
        self._status_cb_group = MutuallyExclusiveCallbackGroup()
        self._timer_cb_group = MutuallyExclusiveCallbackGroup()
        self._dim_cb_group = MutuallyExclusiveCallbackGroup()

        # --- Subscribers ---
        self.detection_sub = self.create_subscription(
            PoseStamped, '/detected_object',
            self._detection_callback, 10,
            callback_group=self._vision_cb_group)

        self.dim_sub = self.create_subscription(
            Vector3, '/detected_object_dimensions',
            self._dimensions_callback, 10,
            callback_group=self._dim_cb_group)

        self.arm_status_sub = self.create_subscription(
            String, '/arm_status',
            self._arm_status_callback, _STATUS_QOS,
            callback_group=self._status_cb_group)

        # --- Publishers ---
        self.target_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.status_pub = self.create_publisher(String, '/coordinator_status', 10)
        self.gripper_pub = self.create_publisher(String, '/gripper/command', 10)
        # Adaptif gripper acikligi (hedef span, metre)
        self.gripper_span_pub = self.create_publisher(Float64, '/gripper/target_span', 10)
        # Planner tipi (PTP, LIN)
        self.planner_pub = self.create_publisher(String, '/planner_type', 10)
        # Isimli hedef (home vb.)
        self.named_target_pub = self.create_publisher(String, '/named_target', 10)

        self.attach_pub = self.create_publisher(
            AttachedCollisionObject, '/planning_scene/attach_object', 10)
        self.detach_pub = self.create_publisher(
            String, '/planning_scene/detach_object', 10)

        # --- Durum makinesi ---
        self._state = State.IDLE
        self._confirmed_detections = []
        self._last_detection = None
        self._object_dimensions = None  # Vector3 (width, depth, height)
        self._arm_status = 'UNKNOWN'

        self._completion_time = None
        self._grab_start_time = None
        self._detection_start_time = None
        self._motion_start_time = None
        self._descent_retry_count = 0
        self._hover_dimension_samples = 0
        self._grasp_phase = None

        # --- Timer ---
        self.create_timer(0.5, self._state_machine_tick,
                          callback_group=self._timer_cb_group)

        self.get_logger().info('Coordinator Node v2 baslatildi!')
        self._publish_status()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _now(self) -> Time:
        return self.get_clock().now()

    def _elapsed_seconds(self, since: Time) -> float:
        if since is None:
            return 0.0
        duration = self._now() - since
        return duration.nanoseconds / 1e9

    def _publish_status(self):
        msg = String()
        msg.data = self._state
        self.status_pub.publish(msg)

    def _send_target(self, x, y, z, planner_type='PTP', orientation=None):
        """Hedef pose yayinla. Eski status'u temizle ki state machine beklesin."""
        self._arm_status = 'UNKNOWN'
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.header.stamp = self._now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        if orientation:
            pose.pose.orientation = orientation
        else:
            # Nötr orientation - singular durumdan kaçınmak için
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = 0.0
            pose.pose.orientation.w = 1.0
        # Planner tipini hedeften ONCE gonder (race condition onlemek icin)
        planner_msg = String()
        planner_msg.data = planner_type
        self.planner_pub.publish(planner_msg)
        self.target_pub.publish(pose)

    def _send_home(self):
        """Robotu home pozisyonuna gonder."""
        msg = String()
        msg.data = 'home'
        self.named_target_pub.publish(msg)
        self._arm_status = 'UNKNOWN'
        self._state = State.RETURNING_HOME
        self._motion_start_time = self._now()
        self.get_logger().info('Returning to HOME...')

    def _send_gripper_command(self, command: str, target_span: float = None):
        """Gripper komutu yayinla.

        Span gerektiren komutlarda span'i ayni mesajda gonder (race onleme):
        ornek: close_steps:0.048000
        """
        msg = String()
        if target_span is not None:
            msg.data = f'{command}:{float(target_span):.6f}'
            self.gripper_span_pub.publish(Float64(data=float(target_span)))
        else:
            msg.data = command
        self.gripper_pub.publish(msg)

    def _attach_object_to_gripper(self, object_id: str = "grasped_box"):
        aco = AttachedCollisionObject()
        aco.link_name = "Link_6"
        aco.touch_links = ["Link_6", "Gripper_link1", "Gripper_link2"]
        aco.object.id = object_id
        aco.object.header.frame_id = "Link_6"
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        if self._object_dimensions is not None:
            box.dimensions = [
                float(self._object_dimensions.x),
                float(self._object_dimensions.y),
                float(self._object_dimensions.z),
            ]
        else:
            box.dimensions = [0.04, 0.04, 0.04]
        pose = Pose()
        pose.position.z = self.get_parameter('gripper_tip_offset').value
        pose.orientation.w = 1.0
        aco.object.primitives.append(box)
        aco.object.primitive_poses.append(pose)
        aco.object.operation = CollisionObject.ADD
        self.attach_pub.publish(aco)
        self.get_logger().info(f"Attach published: '{object_id}'")

    def _detach_object_from_gripper(self, object_id: str = "grasped_box"):
        self.detach_pub.publish(String(data=object_id))
        self.get_logger().info(f"Detach published: '{object_id}'")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _detection_callback(self, msg: PoseStamped):
        if self._state not in [State.IDLE, State.DETECTING, State.CONFIRMING, State.PRE_OPEN, State.HOVERING, State.ADJUSTING_GRIPPER]:
            return

        self._last_detection = msg

        if self._state == State.IDLE:
            self._state = State.DETECTING
            self._confirmed_detections = [msg]
            self._detection_start_time = self._now()
            self.get_logger().info('Nesne tespiti basladi...')
        elif self._state in [State.DETECTING, State.CONFIRMING]:
            self._state = State.CONFIRMING
            if self._is_consistent(msg):
                self._confirmed_detections.append(msg)
            else:
                self._confirmed_detections = [msg]
        elif self._state == State.HOVERING:
            if self._is_consistent(msg):
                self._confirmed_detections.append(msg)
            else:
                self._confirmed_detections = [msg]

    def _dimensions_callback(self, msg: Vector3):
        """Vision'dan gelen nesne boyutlarini kaydet."""
        self._object_dimensions = msg
        if self._state in [State.HOVERING, State.ADJUSTING_GRIPPER, State.DESCENDING, State.GRASPING]:
            self._hover_dimension_samples += 1
            self.get_logger().info(
                f'Nesne boyutu (hover/kavrama): {msg.x:.3f} x {msg.y:.3f} x {msg.z:.3f} m'
            )
        else:
            self.get_logger().debug(
                f'Nesne boyutlari: {msg.x:.3f} x {msg.y:.3f} x {msg.z:.3f}'
            )

    def _log_gripper_plan(self, stage: str):
        width = self._get_object_width()
        open_span = self._get_gripper_open_span()
        grasp_span = self._get_gripper_grasp_span()
        grasp_z = self._compute_grasp_z()
        self.get_logger().info(
            f'{stage}: width={width:.3f}m, open_span={open_span:.3f}m, '
            f'grasp_span={grasp_span:.3f}m, grasp_z={grasp_z:.3f}m'
        )

    def _arm_status_callback(self, msg: String):
        self._arm_status = msg.data

    def _is_consistent(self, new_pose: PoseStamped) -> bool:
        if not self._confirmed_detections:
            return True
        last = self._confirmed_detections[-1]
        tolerance = self.get_parameter('confirmation_tolerance').value
        dx = abs(new_pose.pose.position.x - last.pose.position.x)
        dy = abs(new_pose.pose.position.y - last.pose.position.y)
        return math.sqrt(dx * dx + dy * dy) < tolerance

    def _compute_average_pose(self) -> PoseStamped:
        avg = PoseStamped()
        avg.header.frame_id = 'world'
        avg.header.stamp = self._now().to_msg()
        n = len(self._confirmed_detections)
        sum_x = sum(d.pose.position.x for d in self._confirmed_detections)
        sum_y = sum(d.pose.position.y for d in self._confirmed_detections)
        avg.pose.position.x = sum_x / n
        avg.pose.position.y = sum_y / n
        # Dinamik z: nesne merkez z'si (vision'dan geldi)
        avg.pose.position.z = self._confirmed_detections[-1].pose.position.z
        # Vertical grasp orientation used by the validated hover branch.
        avg.pose.orientation.x = 0.0
        avg.pose.orientation.y = 1.0
        avg.pose.orientation.z = 0.0
        avg.pose.orientation.w = 0.0
        return avg

    def _compute_approach_pose(self, grasp_pose: PoseStamped) -> PoseStamped:
        """Grasp pozisyonunun uzerinden approach pozisyonu olustur."""
        approach = PoseStamped()
        approach.header = grasp_pose.header
        approach.pose.position.x = grasp_pose.pose.position.x
        approach.pose.position.y = grasp_pose.pose.position.y
        approach.pose.position.z = (
            grasp_pose.pose.position.z
            + self.get_parameter('approach_z_offset').value
        )
        approach.pose.orientation = grasp_pose.pose.orientation
        return approach

    def _compute_grasp_z(self) -> float:
        """Nesne boyutlarina gore kavrama z'si hesapla (Link_6 hedef z'si).

        Parmak temas z = ground_z + height * grasp_height_fraction
          fraction=0.50 → merkez, fraction=0.30 → merkezin %20 altı
        Link_6 z = temas_z + gripper_tip_offset
        """
        if self._object_dimensions is not None:
            height = self._object_dimensions.z
            ground_z = self.get_parameter('ground_plane_z').value
            tip_offset = self.get_parameter('gripper_tip_offset').value
            fraction = self.get_parameter('grasp_height_fraction').value
            contact_z = ground_z + height * fraction
            return contact_z + tip_offset
        return self.get_parameter('default_grasp_z_offset').value

    def _get_object_width(self) -> float:
        """Return the largest measured object width in the grasp plane."""
        if self._object_dimensions is not None:
            return float(max(self._object_dimensions.x, self._object_dimensions.y))
        return 0.05  # default red-box width

    def _get_gripper_open_span(self) -> float:
        """Opening span: kutu genisligi + safety_margin_m (varsayilan 20mm) hover boslugu."""
        safety = self.get_parameter('safety_margin_m').value
        return self._get_object_width() + safety

    def _get_gripper_grasp_span(self) -> float:
        """Closing span: sabit gripper_grasp_span_m varsa onu, yoksa oransal hesap."""
        fixed = self.get_parameter('gripper_grasp_span_m').value
        if fixed > 0.0:
            return fixed
        ratio = self.get_parameter('grip_compression_ratio').value
        width = self._get_object_width()
        return max(0.0, width * (1.0 - ratio))

    # ------------------------------------------------------------------
    # State Machine Tick
    # ------------------------------------------------------------------

    def _state_machine_tick(self):
        # --- DETECTING ---
        if self._state == State.DETECTING:
            if self._elapsed_seconds(self._detection_start_time) > self.get_parameter('detection_timeout').value:
                self.get_logger().warning('Detection timeout, returning IDLE')
                self._state = State.IDLE

        # --- CONFIRMING ---
        elif self._state == State.CONFIRMING:
            if len(self._confirmed_detections) >= self.get_parameter('confirmation_count').value:
                span = self._get_gripper_open_span()
                angle = span_to_joint_angle(span)
                self._send_gripper_command('open_span', target_span=span)
                self.get_logger().info(
                    f'Gripper aciliyor: span={span:.3f}m (angle={angle:.3f}rad) — '
                    f'kol hareketi bekleniyor...'
                )
                self._state = State.PRE_OPEN
                self._motion_start_time = self._now()

        # --- PRE_OPEN: gripper tam acilana kadar bekle, sonra kolu hover'a gonder ---
        elif self._state == State.PRE_OPEN:
            if self._elapsed_seconds(self._motion_start_time) >= self.get_parameter('gripper_adjust_seconds').value:
                avg_pose = self._compute_average_pose()
                avg_pose.pose.position.z = self._compute_grasp_z()
                approach = self._compute_approach_pose(avg_pose)
                self.get_logger().info(
                    f'Gripper acik. Hover pozisyonuna gidiliyor: z={approach.pose.position.z:.3f}'
                )
                self._send_target(
                    approach.pose.position.x,
                    approach.pose.position.y,
                    approach.pose.position.z,
                    planner_type='PTP',
                    orientation=approach.pose.orientation,
                )
                self._state = State.APPROACHING
                self._motion_start_time = self._now()

        # --- APPROACHING ---
        elif self._state == State.APPROACHING:
            if self._arm_status == 'SUCCEEDED':
                self.get_logger().info(
                    'Approach successful. Hovering: remeasuring box pose and dimensions...'
                )
                self._state = State.HOVERING
                self._confirmed_detections = []
                self._object_dimensions = None
                self._hover_dimension_samples = 0
                self._motion_start_time = self._now()
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('Approach failed! Returning HOME...')
                self._send_home()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Approach timeout, returning HOME...')
                self._send_home()

        # --- HOVERING ---
        elif self._state == State.HOVERING:
            need_detections = self.get_parameter('confirmation_count').value
            have_pose = len(self._confirmed_detections) >= need_detections
            have_dims = self._hover_dimension_samples > 0
            hover_timeout = (
                self._elapsed_seconds(self._motion_start_time)
                >= self.get_parameter('hover_wait_seconds').value
            )

            if not (have_pose and have_dims) and not hover_timeout:
                return

            if not self._confirmed_detections:
                self.get_logger().warning(
                    'Hover timed out without fresh pose samples; using last known pose.'
                )
                if self._last_detection:
                    self._confirmed_detections = [self._last_detection]
                else:
                    self.get_logger().error('No detection data! Returning HOME...')
                    self._send_home()
                    return

            if not have_dims:
                self.get_logger().warning(
                    'Hover timed out without dimension update; using last/default box size.'
                )

            self._log_gripper_plan('Hover remeasure')
            open_span = self._get_gripper_open_span()
            self._send_gripper_command('open_span', target_span=open_span)
            self.get_logger().info(
                f'Hover complete. Opening gripper to {open_span:.3f}m before descent...'
            )

            self._state = State.ADJUSTING_GRIPPER
            self._motion_start_time = self._now()

        # --- ADJUSTING_GRIPPER ---
        elif self._state == State.ADJUSTING_GRIPPER:
            if self._elapsed_seconds(self._motion_start_time) > self.get_parameter('gripper_adjust_seconds').value:
                self.get_logger().info('Gripper open complete. Descending to grasp height...')
                
                # YENI IK HESABI (Recalculate)
                grasp_pose = self._compute_average_pose()
                grasp_pose.pose.position.z = self._compute_grasp_z()
                
                self.get_logger().info(
                    f'Descending LIN to z={grasp_pose.pose.position.z:.3f}'
                )
                self._send_target(
                    grasp_pose.pose.position.x,
                    grasp_pose.pose.position.y,
                    grasp_pose.pose.position.z,
                    planner_type='LIN',
                    orientation=grasp_pose.pose.orientation,
                )
                self._state = State.DESCENDING
                self._motion_start_time = self._now()
                self._descent_retry_count = 0

        # --- DESCENDING ---
        elif self._state == State.DESCENDING:
            if self._arm_status == 'SUCCEEDED':
                self._log_gripper_plan('At box — pre-grasp')
                self._state = State.GRASPING
                self._grasp_phase = 'OPEN'
                self._grab_start_time = self._now()
                open_span = self._get_gripper_open_span()
                self._send_gripper_command('open_span', target_span=open_span)
                self.get_logger().info(
                    f'At grasp height. Opening fingers to {open_span:.3f}m, then closing...'
                )
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                if self._descent_retry_count == 0:
                    # LIN basarisiz — PTP ile tekrar dene
                    self.get_logger().warning(
                        'LIN descent failed. Retrying with PTP planner...'
                    )
                    grasp_pose = self._compute_average_pose()
                    grasp_pose.pose.position.z = self._compute_grasp_z()
                    self._send_target(
                        grasp_pose.pose.position.x,
                        grasp_pose.pose.position.y,
                        grasp_pose.pose.position.z,
                        planner_type='PTP',
                        orientation=grasp_pose.pose.orientation,
                    )
                    self._descent_retry_count = 1
                    self._motion_start_time = self._now()
                else:
                    self.get_logger().error('Descent failed (LIN + PTP). Returning HOME...')
                    self._send_home()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Descent timeout, returning HOME...')
                self._send_home()

        # --- GRASPING ---
        elif self._state == State.GRASPING:
            if self._grasp_phase == 'OPEN':
                if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('gripper_adjust_seconds').value:
                    grasp_span = self._get_gripper_grasp_span()
                    target_angle = span_to_joint_angle(grasp_span)
                    steps = compute_gripper_steps(
                        current_theta=span_to_joint_angle(self._get_gripper_open_span()),
                        target_theta=target_angle,
                        num_steps=self.get_parameter('gripper_close_steps').value,
                    )
                    self.get_logger().info(
                        f'Closing on box: span={grasp_span:.3f}m, '
                        f'angle={target_angle:.3f}rad, steps={len(steps)}'
                    )
                    self._send_gripper_command('close_steps', target_span=grasp_span)
                    self._grasp_phase = 'CLOSING'
                    self._grab_start_time = self._now()
            elif self._grasp_phase == 'CLOSING':
                if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('gripper_grasp_seconds').value:
                    self.get_logger().info('Gripper close finished. Attaching object and retreating...')
                    self._attach_object_to_gripper("grasped_box")
                    avg = self._compute_average_pose()
                    grasp_z = self._compute_grasp_z()
                    retreat_z = grasp_z + self.get_parameter('retreat_z_offset').value
                    self.get_logger().info(f'Retreating LIN to z={retreat_z:.3f}')
                    self._send_target(
                        avg.pose.position.x,
                        avg.pose.position.y,
                        retreat_z,
                        planner_type='LIN',
                        orientation=avg.pose.orientation,
                    )
                    self._state = State.RETREATING
                    self._grasp_phase = None
                    self._motion_start_time = self._now()

        # --- RETREATING ---
        elif self._state == State.RETREATING:
            if self._arm_status == 'SUCCEEDED':
                place_x = self.get_parameter('place_x').value
                place_y = self.get_parameter('place_y').value
                place_z = self.get_parameter('place_z').value + self.get_parameter('approach_z_offset').value
                self.get_logger().info(
                    f'Retreat OK. Moving PTP to place hover ({place_x:.2f},{place_y:.2f},{place_z:.2f})'
                )
                self._send_target(place_x, place_y, place_z, planner_type='PTP')
                self._state = State.MOVING_TO_PLACE
                self._motion_start_time = self._now()
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().warning('LIN retreat failed, falling back to PTP retreat')
                avg = self._compute_average_pose()
                retreat_z = self._compute_grasp_z() + self.get_parameter('retreat_z_offset').value
                self._send_target(
                    avg.pose.position.x, avg.pose.position.y, retreat_z,
                    planner_type='PTP', orientation=avg.pose.orientation)
                self._motion_start_time = self._now()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Retreat timeout, detach + HOME')
                self._detach_object_from_gripper("grasped_box")
                self._send_home()

        # --- RETURNING_HOME_WITH_BOX ---
        elif self._state == State.RETURNING_HOME_WITH_BOX:
            if self._arm_status == 'SUCCEEDED':
                self.get_logger().info('Home pozisyonuna ulaşıldı. Kutu bırakılıyor...')
                self._send_gripper_command('open')
                self._state = State.DROPPING_AT_HOME
                self._grab_start_time = self._now()
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('Home hareketi başarısız. Gripper açılıyor...')
                self._send_gripper_command('open')
                self._state = State.DROPPING_AT_HOME
                self._grab_start_time = self._now()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Home hareketi zaman aşımı. Gripper açılıyor...')
                self._send_gripper_command('open')
                self._state = State.DROPPING_AT_HOME
                self._grab_start_time = self._now()

        # --- DROPPING_AT_HOME ---
        elif self._state == State.DROPPING_AT_HOME:
            if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('grab_wait_seconds').value:
                self.get_logger().info('Kutu bırakıldı. IDLE.')
                self._state = State.IDLE
                self._confirmed_detections = []
                self._object_dimensions = None

        # --- MOVING_TO_PLACE ---
        elif self._state == State.MOVING_TO_PLACE:
            if self._arm_status == 'SUCCEEDED':
                # Descend to place_drop_z with LIN (place_z was the hover height above the target)
                place_drop_z = self.get_parameter('place_drop_z').value
                place_x = self.get_parameter('place_x').value
                place_y = self.get_parameter('place_y').value
                self.get_logger().info(f'Placing: descending to z={place_drop_z:.3f}')
                self._send_target(
                    place_x, place_y, place_drop_z,
                    planner_type='LIN',
                )
                self._state = State.PLACING
                self._motion_start_time = self._now()
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('Move to place failed, returning HOME...')
                self._send_home()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Move to place timeout, returning HOME...')
                self._send_home()

        # --- PLACING ---
        elif self._state == State.PLACING:
            if self._arm_status == 'SUCCEEDED':
                self._state = State.RELEASING
                self._grab_start_time = self._now()
                self._detach_object_from_gripper("grasped_box")
                self._send_gripper_command('open')
                self.get_logger().info('Releasing object...')
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Place timeout, returning HOME...')
                self._send_home()

        # --- RELEASING ---
        elif self._state == State.RELEASING:
            if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('grab_wait_seconds').value:
                self.get_logger().info('Operation COMPLETED!')
                self._state = State.IDLE
                self._completion_time = self._now()
                # Nesne ve detection verilerini sifirla
                self._confirmed_detections = []
                self._object_dimensions = None

        # --- RETURNING_HOME ---
        elif self._state == State.RETURNING_HOME:
            if self._arm_status == 'SUCCEEDED':
                self.get_logger().info('Back at HOME.')
                self._state = State.IDLE
                self._confirmed_detections = []
                self._object_dimensions = None
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Return home timeout, forcing IDLE')
                self._state = State.IDLE

        self._publish_status()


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
