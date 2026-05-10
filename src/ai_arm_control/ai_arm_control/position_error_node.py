"""
Position Error Node
===================
Hedeften mevcut end-effector pozisyonu arasindaki hatayi hesaplar.

Publisher:
  - /position_error (geometry_msgs/Vector3): x, y, z hata degerleri
  - /position_error magnitude (std_msgs/Float64): Toplam hata buyuklugu

Subscriber:
  - /target_pose (geometry_msgs/PoseStamped): Hedef pozisyon
  - /joint_states (sensor_msgs/JointState): Mevcut joint degerleri
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Vector3
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from ai_arm_control.forward_kinematics import ForwardKinematics


_STATUS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)


class PositionErrorNode(Node):
    def __init__(self):
        super().__init__('position_error_node')

        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('end_effector_frame', 'Link_6')
        self.declare_parameter('arm_joints', ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6'])
        self.declare_parameter('error_threshold', 0.01)

        self._fk = ForwardKinematics()
        self._target_pose = None
        self._current_joint_state = None
        self._last_error_magnitude = 0.0

        self._target_sub = self.create_subscription(
            PoseStamped, '/target_pose', self._target_callback, 10)
        self._joint_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_callback, 10)

        self._error_pub = self.create_publisher(Vector3, '/position_error', 10)
        self._magnitude_pub = self.create_publisher(Float64, '/position_error_magnitude', 10)

        self.create_timer(0.05, self._compute_error)

        self.get_logger().info('Position Error Node baslatildi!')

    def _target_callback(self, msg: PoseStamped):
        self._target_pose = msg

    def _joint_callback(self, msg: JointState):
        self._current_joint_state = msg

    def _compute_error(self):
        if self._target_pose is None or self._current_joint_state is None:
            return

        joint_names = self.get_parameter('arm_joints').value

        current_positions = []
        for name in joint_names:
            try:
                idx = self._current_joint_state.name.index(name)
                current_positions.append(self._current_joint_state.position[idx])
            except ValueError:
                return

        current_pose = self._fk.compute_pose(current_positions)

        error = Vector3()
        error.x = self._target_pose.pose.position.x - current_pose.position.x
        error.y = self._target_pose.pose.position.y - current_pose.position.y
        error.z = self._target_pose.pose.position.z - current_pose.position.z

        self._error_pub.publish(error)

        magnitude = math.sqrt(error.x**2 + error.y**2 + error.z**2)
        self._last_error_magnitude = magnitude

        mag_msg = Float64()
        mag_msg.data = magnitude
        self._magnitude_pub.publish(mag_msg)

        if magnitude > self.get_parameter('error_threshold').value:
            self.get_logger().debug(f'Pozisyon hatasi: {magnitude:.4f}m')


def main(args=None):
    rclpy.init(args=args)
    node = PositionErrorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()