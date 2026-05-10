"""
AI Arm Vision Node
==================
Nesne tespiti ve boyut hesaplama.

Simulasyon modu (gz_model):
  - Gazebo CLI ile model pozisyonunu ve bounding box'ini okur.
  - Boyutlari SDF'den veya gz CLI'dan alir.

Gercek kamera modu (opencv_contour) -- ileride:
  - /overhead_camera/image_raw'tan OpenCV ile kontur bulur.
  - vision_utils.pixel_to_ground ile piksel->metre donusumu.

Cikis:
  /detected_object  (geometry_msgs/PoseStamped)
  /detected_object_dimensions  (geometry_msgs/Vector3)  # width, depth, height
"""

import re
import subprocess
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Vector3


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')

        self.declare_parameter('camera_topic', '/overhead_camera/image_raw')
        self.declare_parameter('ground_plane_z', 0.025)
        self.declare_parameter('model_name', 'true_red_box')
        self.declare_parameter('world_name', 'empty')
        self.declare_parameter('poll_rate_hz', 1.0)
        self.declare_parameter('gz_call_timeout_sec', 3.0)
        self.declare_parameter('falling_z_threshold', 0.15)
        self.declare_parameter('workspace_x_min', 0.1)
        self.declare_parameter('workspace_x_max', 1.4)
        self.declare_parameter('workspace_y_abs_max', 0.6)
        self.declare_parameter('object_detection_method', 'gz_model')

        self._model_name = self.get_parameter('model_name').value
        self._gz_timeout = self.get_parameter('gz_call_timeout_sec').value
        self._detection_method = self.get_parameter('object_detection_method').value

        self.pose_pub = self.create_publisher(PoseStamped, '/detected_object', 10)
        self.dim_pub = self.create_publisher(Vector3, '/detected_object_dimensions', 10)

        self._poll_lock = threading.Lock()
        self._poll_in_progress = False

        poll_rate = self.get_parameter('poll_rate_hz').value
        self.create_timer(1.0 / poll_rate, self._schedule_poll)

        self.get_logger().info(
            f'Vision Node started. Method: {self._detection_method}, '
            f'Polling model: {self._model_name} at {poll_rate}Hz'
        )

    def _schedule_poll(self):
        with self._poll_lock:
            if self._poll_in_progress:
                return
            self._poll_in_progress = True
        threading.Thread(target=self._poll_gz_model, daemon=True).start()

    def _parse_gz_pose(self, output: str):
        match = re.search(
            r'Pose\s*\[.*?\].*?:\s*\[([^\]]+)\]',
            output, re.DOTALL,
        )
        if not match:
            return None
        try:
            coords = [float(v) for v in match.group(1).split()]
            return coords[0], coords[1], coords[2]
        except (ValueError, IndexError):
            return None

    def _parse_gz_box_size(self, output: str):
        """Gazebo model info outputundan box size parse et."""
        # Gazebo Harmonic'de 'gz model -i' farkli output verebilir
        # Bu ornek SDF'deki <box><size>0.05 0.05 0.05</size></box>'u okur
        match = re.search(r'<box>.*?<size>([^<]+)</size>.*?</box>', output, re.DOTALL)
        if match:
            try:
                dims = [float(v) for v in match.group(1).split()]
                return dims[0], dims[1], dims[2]
            except (ValueError, IndexError):
                pass
        # Alternatif: SDF dosyasini dogrudan oku
        return self._read_sdf_dimensions()

    def _read_sdf_dimensions(self):
        """SDF'den hardcoded model boyutlarini oku (fallback)."""
        # Simdilik true_red_box icin bilinen degerler
        # Ileride dinamik olabilir
        if self._model_name in ('true_red_box', 'red_box'):
            return 0.05, 0.05, 0.05
        return 0.05, 0.05, 0.05  # default

    def _poll_gz_model(self):
        try:
            try:
                # Pozisyon al
                result = subprocess.run(
                    ['gz', 'model', '-m', self._model_name, '-p'],
                    capture_output=True, text=True, timeout=self._gz_timeout,
                )
                output = result.stdout
            except subprocess.TimeoutExpired:
                return
            except Exception as e:
                self.get_logger().debug(f'gz model call error: {e}')
                return

            coords = self._parse_gz_pose(output)
            if coords is None:
                self.get_logger().debug(
                    f'Could not parse gz model output: {repr(output[:100])}'
                )
                return

            x, y, z = coords

            falling_z = self.get_parameter('falling_z_threshold').value
            if z > falling_z:
                self.get_logger().debug(f'Box at z={z:.3f}, still falling, skip')
                return

            x_min = self.get_parameter('workspace_x_min').value
            x_max = self.get_parameter('workspace_x_max').value
            y_abs = self.get_parameter('workspace_y_abs_max').value
            if x < x_min or x > x_max or abs(y) > y_abs:
                self.get_logger().debug(
                    f'Box at ({x:.3f},{y:.3f}) outside workspace, skip'
                )
                return

            ground_z = self.get_parameter('ground_plane_z').value

            # Boyutlari belirle
            dims = self._read_sdf_dimensions()
            dim_msg = Vector3()
            dim_msg.x = float(dims[0])  # width
            dim_msg.y = float(dims[1])  # depth
            dim_msg.z = float(dims[2])  # height

            # Nesne yuksekligine gore kavrama z'si
            # Nesne zemin uzerinde, merkezi z = ground_z + height/2
            object_center_z = ground_z + dim_msg.z / 2.0

            pose = PoseStamped()
            pose.header.frame_id = 'world'
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = object_center_z
            pose.pose.orientation.w = 1.0

            self.pose_pub.publish(pose)
            self.dim_pub.publish(dim_msg)
            self.get_logger().info(
                f'Box at ({x:.3f}, {y:.3f}, {object_center_z:.3f}) '
                f'size({dim_msg.x:.3f}x{dim_msg.y:.3f}x{dim_msg.z:.3f})'
            )
        finally:
            with self._poll_lock:
                self._poll_in_progress = False


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
