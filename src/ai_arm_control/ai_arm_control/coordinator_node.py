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
  GRASPING -> LIFTING -> MOVING_TO_PLACE -> PLACING -> RELEASING -> IDLE
"""

import math

import rclpy
from rclpy.time import Time, Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Vector3
from rclpy.node import Node
from std_msgs.msg import String, Float64

from ai_arm_control.gripper_calculator import (
    object_width_to_gripper_angle,
    compute_gripper_steps,
)
from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.inverse_kinematics import InverseKinematics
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
    APPROACHING = 'APPROACHING'
    HOVERING = 'HOVERING'
    ADJUSTING_GRIPPER = 'ADJUSTING_GRIPPER'
    DESCENDING = 'DESCENDING'
    GRASPING = 'GRASPING'
    LIFTING = 'LIFTING'
    MOVING_TO_PLACE = 'MOVING_TO_PLACE'
    PLACING = 'PLACING'
    RELEASING = 'RELEASING'
    RETURNING_HOME = 'RETURNING_HOME'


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
        self.declare_parameter('detection_timeout', 15.0)
        self.declare_parameter('grab_wait_seconds', 0.5)
        self.declare_parameter('default_grasp_z_offset', 0.08)
        self.declare_parameter('ground_plane_z', 0.025)
        self.declare_parameter('gripper_tip_offset', 0.030)
        self.declare_parameter('approach_z_offset', 0.20)
        self.declare_parameter('descent_velocity_scale', 0.1)
        self.declare_parameter('place_x', 0.60)
        self.declare_parameter('place_y', -0.20)
        self.declare_parameter('place_z', 0.25)
        self.declare_parameter('motion_timeout', 20.0)
        self.declare_parameter('safety_margin_m', 0.005)
        self.declare_parameter('gripper_close_steps', 5)
        self.declare_parameter('gripper_step_delay_sec', 0.3)

        # --- Kinematics & Trajectory Modules ---
        self._fk = ForwardKinematics()
        self._ik = InverseKinematics()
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
        """Hedef pose yayinla."""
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
        self._state = State.RETURNING_HOME
        self._motion_start_time = self._now()
        self.get_logger().info('Returning to HOME...')

    def _send_gripper_command(self, command: str, target_span: float = None):
        """Gripper komutu yayinla."""
        self.gripper_pub.publish(String(data=command))
        if target_span is not None:
            self.gripper_span_pub.publish(Float64(data=float(target_span)))

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _detection_callback(self, msg: PoseStamped):
        if self._state not in [State.IDLE, State.DETECTING, State.CONFIRMING, State.HOVERING, State.ADJUSTING_GRIPPER]:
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

    def _dimensions_callback(self, msg: Vector3):
        """Vision'dan gelen nesne boyutlarini kaydet."""
        self._object_dimensions = msg
        self.get_logger().debug(
            f'Nesne boyutlari: {msg.x:.3f} x {msg.y:.3f} x {msg.z:.3f}'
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
        # Mükemmel dikey tutuş (Y ekseninde tam 180 derece)
        # Bu, bilek eklemlerindeki (Joint 4,5,6) matematiksel kilitlenmeleri (singularity) azaltır.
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
        """Nesne boyutlarina gore kavrama z'si hesapla (Link_6 hedef z'si)."""
        if self._object_dimensions is not None:
            height = self._object_dimensions.z
            # Link_6 z = zemin_z + nesne_yuksekligi/2 + gripper_uzantisi
            # gripper_tip_offset: Link_6'dan parmak ucu merkezine mesafe (~0.03m)
            ground_z = self.get_parameter('ground_plane_z').value
            tip_offset = self.get_parameter('gripper_tip_offset').value
            return ground_z + height / 2.0 + tip_offset
        return self.get_parameter('default_grasp_z_offset').value

    def _get_gripper_span(self) -> float:
        """Nesne genisligine gore hedef gripper acikligi."""
        if self._object_dimensions is not None:
            width = max(self._object_dimensions.x, self._object_dimensions.y)
            safety = self.get_parameter('safety_margin_m').value
            return float(width + safety)
        return 0.06  # default 6cm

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
                avg_pose = self._compute_average_pose()
                # Nesne boyutu varsa z'yi guncelle
                avg_pose.pose.position.z = self._compute_grasp_z()
                # Approach pozisyonu
                approach = self._compute_approach_pose(avg_pose)
                # Gripper'i nesne boyutuna gore ac
                span = self._get_gripper_span()
                angle = object_width_to_gripper_angle(span)
                self._send_gripper_command('open_span', target_span=span)
                self.get_logger().info(
                    f'Approach -> hover at z={approach.pose.position.z:.3f}, '
                    f'gripper span={span:.3f}m (angle={angle:.3f}rad)'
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
                self.get_logger().info('Approach successful. Hovering for fresh IK...')
                self._state = State.HOVERING
                self._confirmed_detections = []  # Taze veri icin temizle
                self._motion_start_time = self._now()
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('Approach failed! Returning HOME...')
                self._send_home()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Approach timeout, returning HOME...')
                self._send_home()

        # --- HOVERING ---
        elif self._state == State.HOVERING:
            # En az 3 yeni tespit veya 2 saniye bekle
            if len(self._confirmed_detections) >= self.get_parameter('confirmation_count').value or \
               self._elapsed_seconds(self._motion_start_time) > 2.0:
                
                if not self._confirmed_detections:
                    self.get_logger().warning('Hovering timed out with no detections. Retrying with last known.')
                    if self._last_detection:
                        self._confirmed_detections = [self._last_detection]
                    else:
                        self.get_logger().error('No detection data! Returning HOME...')
                        self._send_home()
                        return

                # Gripper'i nesne boyutuna gore ayarla
                span = self._get_gripper_span()
                self._send_gripper_command('open_span', target_span=span)
                self.get_logger().info(f'Hover finished. Adjusting gripper to {span:.3f}m...')
                
                self._state = State.ADJUSTING_GRIPPER
                self._motion_start_time = self._now()

        # --- ADJUSTING_GRIPPER ---
        elif self._state == State.ADJUSTING_GRIPPER:
            # Gripper'in hareket etmesi icin 1.5 saniye bekle
            if self._elapsed_seconds(self._motion_start_time) > 1.5:
                self.get_logger().info('Gripper adjusted. Recalculating IK for descent...')
                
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
                self._state = State.GRASPING
                self._grab_start_time = self._now()
                # Adimli kapatma baslat
                span = self._get_gripper_span()
                target_angle = object_width_to_gripper_angle(span)
                steps = compute_gripper_steps(
                    current_theta=-0.6981,  # tam acik
                    target_theta=target_angle,
                    num_steps=self.get_parameter('gripper_close_steps').value,
                )
                self.get_logger().info(
                    f'Grasping object with {len(steps)} steps, '
                    f'target angle={target_angle:.3f}rad'
                )
                # Basit adimli kapatma (tek seferde tum adimlar)
                # Ileride bir timer ile adim adim yapilabilir
                self._send_gripper_command('close_steps', target_span=span)
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('Descent failed! Returning HOME...')
                self._send_home()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Descent timeout, returning HOME...')
                self._send_home()

        # --- GRASPING ---
        elif self._state == State.GRASPING:
            if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('grab_wait_seconds').value:
                # Lift: LIN ile yukari kalk
                lift_z = self._compute_grasp_z() + self.get_parameter('approach_z_offset').value
                avg = self._compute_average_pose()
                self.get_logger().info(f'Lifting to z={lift_z:.3f}')
                self._send_target(
                    avg.pose.position.x,
                    avg.pose.position.y,
                    lift_z,
                    planner_type='LIN',
                    orientation=avg.pose.orientation,
                )
                self._state = State.LIFTING
                self._motion_start_time = self._now()

        # --- LIFTING ---
        elif self._state == State.LIFTING:
            if self._arm_status == 'SUCCEEDED':
                # Place pozisyonuna git
                place_x = self.get_parameter('place_x').value
                place_y = self.get_parameter('place_y').value
                place_z = self.get_parameter('place_z').value
                self.get_logger().info(
                    f'Moving to place ({place_x}, {place_y}, {place_z})'
                )
                self._send_target(
                    place_x, place_y, place_z,
                    planner_type='PTP',
                )
                self._state = State.MOVING_TO_PLACE
                self._motion_start_time = self._now()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('Lift timeout, returning HOME...')
                self._send_home()

        # --- MOVING_TO_PLACE ---
        elif self._state == State.MOVING_TO_PLACE:
            if self._arm_status == 'SUCCEEDED':
                # Place z'sine in (LIN)
                place_z = self.get_parameter('place_z').value
                place_x = self.get_parameter('place_x').value
                place_y = self.get_parameter('place_y').value
                self.get_logger().info(f'Placing at z={place_z:.3f}')
                self._send_target(
                    place_x, place_y, place_z,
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
