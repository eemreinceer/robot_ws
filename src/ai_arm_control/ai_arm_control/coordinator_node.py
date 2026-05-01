"""
AI Arm Coordinator Node
========================
Vision ve Arm Controller arasında köprü görevi gören durum makinesi.

Durum Akışı:
  IDLE → DETECTING → CONFIRMING → MOVING → GRABBING → LIFTING → COMPLETED → IDLE

- /detected_object'i dinler (vision node'dan)
- Tespit doğrulaması yapar (aynı nesne N kez görülünce onaylar)
- /target_pose'a hedef gönderir (arm controller'a)
- /arm_status'u dinleyerek hareketin tamamlanmasını bekler

Zaman Yönetimi: rclpy.time.Time nesneleri kullanılır, nanosecond aritmetiği tutarlıdır.
"""

import math

import rclpy
from rclpy.time import Time, Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

_STATUS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)


class State:
    """Coordinator durum sabitleri."""
    IDLE = 'IDLE'
    DETECTING = 'DETECTING'
    CONFIRMING = 'CONFIRMING'
    MOVING = 'MOVING'
    GRABBING = 'GRABBING'
    LIFTING = 'LIFTING'
    COMPLETED = 'COMPLETED'


class CoordinatorNode(Node):
    """Vision ve Arm Controller arasında koordinasyon sağlayan düğüm."""

    def __init__(self):
        super().__init__('coordinator_node')

        # Simülasyon zamanı
        self.set_parameters([
            rclpy.parameter.Parameter(
                'use_sim_time',
                rclpy.Parameter.Type.BOOL,
                True
            )
        ])

        # Parametreler
        self.declare_parameter('confirmation_count', 5)
        self.declare_parameter('confirmation_tolerance', 0.10)
        self.declare_parameter('cooldown_seconds', 3.0)
        self.declare_parameter('auto_restart', True)
        self.declare_parameter('detection_timeout', 10.0)
        self.declare_parameter('grab_wait_seconds', 3.5)
        self.declare_parameter('grasp_z_offset', 0.05)  # 5cm kutu: merkez z=0.025, parmak uçları kutu ortasında
        self.declare_parameter('lift_x', 0.3)
        self.declare_parameter('lift_y', 0.0)
        self.declare_parameter('lift_z', 0.35)
        self.declare_parameter('motion_timeout', 60.0)

        self._vision_cb_group = MutuallyExclusiveCallbackGroup()
        self._status_cb_group = MutuallyExclusiveCallbackGroup()
        self._timer_cb_group = MutuallyExclusiveCallbackGroup()

        # Subscriber — Vision'dan gelen nesne tespiti
        self.detection_sub = self.create_subscription(
            PoseStamped,
            '/detected_object',
            self._detection_callback,
            10,
            callback_group=self._vision_cb_group)

        # Subscriber — Arm controller durum
        self.arm_status_sub = self.create_subscription(
            String,
            '/arm_status',
            self._arm_status_callback,
            _STATUS_QOS,
            callback_group=self._status_cb_group)

        # Publisher — Arm controller'a hedef gönder
        self.target_pub = self.create_publisher(
            PoseStamped,
            '/target_pose',
            10)

        # Publisher — Coordinator durum
        self.status_pub = self.create_publisher(
            String,
            '/coordinator_status',
            10)

        # Publisher — Gripper komutu
        self.gripper_pub = self.create_publisher(
            String,
            '/gripper/command',
            10)

        # Durum makinesi
        self._state = State.IDLE
        self._confirmed_detections = []
        self._last_detection = None
        self._arm_status = 'UNKNOWN'

        self._completion_time: Time = None
        self._grab_start_time: Time = None
        self._detection_start_time: Time = None
        self._motion_start_time: Time = None

        # Timer — durum makinesi döngüsü
        self.create_timer(0.5, self._state_machine_tick,
                          callback_group=self._timer_cb_group)

        self.get_logger().info('🧠 Coordinator Node başlatıldı!')
        self._publish_status()

    def _now(self) -> Time:
        return self.get_clock().now()

    def _elapsed_seconds(self, since: Time) -> float:
        if since is None:
            return 0.0
        duration: Duration = self._now() - since
        return duration.nanoseconds / 1e9

    def _send_home_pose(self) -> None:
        home = PoseStamped()
        home.header.frame_id = 'base_link'
        home.header.stamp = self._now().to_msg()
        home.pose.position.x = self.get_parameter('lift_x').value
        home.pose.position.y = self.get_parameter('lift_y').value
        home.pose.position.z = self.get_parameter('lift_z').value
        home.pose.orientation.w = 1.0
        self.target_pub.publish(home)

    def _publish_status(self):
        msg = String()
        msg.data = self._state
        self.status_pub.publish(msg)

    def _detection_callback(self, msg: PoseStamped):
        if self._state not in [State.IDLE, State.DETECTING, State.CONFIRMING]:
            return 

        self._last_detection = msg

        if self._state == State.IDLE:
            self._state = State.DETECTING
            self._confirmed_detections = [msg]
            self._detection_start_time = self._now()
            # Başlangıçta gripper'ı aç
            self.gripper_pub.publish(String(data='open'))
            self.get_logger().info('🔍 Nesne tespiti başladı, gripper açıldı...')
        elif self._state in [State.DETECTING, State.CONFIRMING]:
            self._state = State.CONFIRMING
            if self._is_consistent(msg):
                self._confirmed_detections.append(msg)
            else:
                self._confirmed_detections = [msg]

    def _arm_status_callback(self, msg: String):
        self._arm_status = msg.data

    def _is_consistent(self, new_pose: PoseStamped) -> bool:
        if not self._confirmed_detections:
            return True
        last = self._confirmed_detections[-1]
        tolerance = self.get_parameter('confirmation_tolerance').value
        dx = abs(new_pose.pose.position.x - last.pose.position.x)
        dy = abs(new_pose.pose.position.y - last.pose.position.y)
        return math.sqrt(dx*dx + dy*dy) < tolerance

    def _compute_average_pose(self) -> PoseStamped:
        avg_pose = PoseStamped()
        avg_pose.header.frame_id = 'base_link'
        avg_pose.header.stamp = self._now().to_msg()
        n = len(self._confirmed_detections)
        sum_x = sum(d.pose.position.x for d in self._confirmed_detections)
        sum_y = sum(d.pose.position.y for d in self._confirmed_detections)
        avg_pose.pose.position.x = sum_x / n
        avg_pose.pose.position.y = sum_y / n
        avg_pose.pose.position.z = self.get_parameter('grasp_z_offset').value
        avg_pose.pose.orientation.w = 1.0
        return avg_pose

    def _state_machine_tick(self):
        if self._state == State.DETECTING:
            if self._elapsed_seconds(self._detection_start_time) > self.get_parameter('detection_timeout').value:
                self._state = State.IDLE

        elif self._state == State.CONFIRMING:
            if len(self._confirmed_detections) >= self.get_parameter('confirmation_count').value:
                avg_pose = self._compute_average_pose()
                self.target_pub.publish(avg_pose)
                self._state = State.MOVING
                self._motion_start_time = self._now()
                self.get_logger().info('🤖 Kutunun üzerine hareket ediliyor...')

        elif self._state == State.MOVING:
            if self._arm_status == 'SUCCEEDED':
                self._state = State.GRABBING
                self._grab_start_time = self._now()
                self.gripper_pub.publish(String(data='close'))
                self.get_logger().info('✊ Kutu kavranıyor...')
            elif self._arm_status in ['ABORTED', 'REJECTED']:
                self.get_logger().error('❌ Hareket başarısız, IDLE durumuna dönülüyor.')
                self._state = State.IDLE
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('⏱️ Hareket timeout, IDLE durumuna dönülüyor.')
                self._state = State.IDLE

        elif self._state == State.GRABBING:
            if self._elapsed_seconds(self._grab_start_time) > self.get_parameter('grab_wait_seconds').value:
                self._send_home_pose()
                self._state = State.LIFTING
                self._motion_start_time = self._now()
                self.get_logger().info('⬆️ Kutu kaldırılıyor...')

        elif self._state == State.LIFTING:
            if self._arm_status == 'SUCCEEDED':
                self.get_logger().info('🎉 Görev TAMAMLANDI!')
                self._state = State.COMPLETED
                self._completion_time = self._now()
            elif self._elapsed_seconds(self._motion_start_time) > self.get_parameter('motion_timeout').value:
                self.get_logger().error('⏱️ Kaldırma hareketi timeout, IDLE durumuna dönülüyor.')
                self._state = State.IDLE

        elif self._state == State.COMPLETED:
            if self._elapsed_seconds(self._completion_time) > self.get_parameter('cooldown_seconds').value:
                self._state = State.IDLE
                self.gripper_pub.publish(String(data='open'))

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
