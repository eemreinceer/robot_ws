"""
AI Arm Vision Node
==================
Nesne tespiti ve boyut hesaplama.

Mod A — opencv_contour (varsayılan, kamera tabanlı):
  - /overhead_camera/image_raw'tan HSV filtresi + kontur ile kırmızı kutu tespiti.
  - Piksel koordinatı → dünya koordinatı: tepeden bakan kamera projeksiyon modeli.
  - Kamera pozisyonu ve FOV parametrik olarak tanımlanır.

Mod B — gz_model (simülasyon yedek):
  - Gazebo `/world/<world>/scene/info` servisinden model pozu ve
    collision box boyutlarını okur.
  - scene/info başarısız olursa `gz model -p` ile pozisyon, boyut için fallback.

Çıkış:
  /detected_object             (geometry_msgs/PoseStamped)
  /detected_object_dimensions  (geometry_msgs/Vector3)  # width, depth, height
"""

import math
import re
import subprocess
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from geometry_msgs.msg import PoseStamped, Vector3

from ai_arm_control.gz_scene_parser import parse_model_dimensions, parse_model_pose


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')

        # --- Genel parametreler ---
        self.declare_parameter('camera_topic', '/overhead_camera/image_raw')
        self.declare_parameter('ground_plane_z', 0.0)
        self.declare_parameter('model_name', 'true_red_box')
        self.declare_parameter('model_link_name', 'link')
        self.declare_parameter('world_name', 'empty')
        self.declare_parameter('poll_rate_hz', 1.0)
        self.declare_parameter('gz_call_timeout_sec', 3.0)
        self.declare_parameter('falling_z_threshold', 0.15)
        self.declare_parameter('workspace_x_min', 0.10)
        self.declare_parameter('workspace_x_max', 0.60)
        self.declare_parameter('workspace_y_abs_max', 0.40)
        self.declare_parameter('object_detection_method', 'opencv_contour')

        # --- HSV filtre parametreleri (kırmızı) ---
        self.declare_parameter('hsv_lower_h',  0)
        self.declare_parameter('hsv_lower_s', 120)
        self.declare_parameter('hsv_lower_v',  80)
        self.declare_parameter('hsv_upper_h',  10)
        self.declare_parameter('hsv_upper_s', 255)
        self.declare_parameter('hsv_upper_v', 255)
        self.declare_parameter('hsv_lower2_h', 170)
        self.declare_parameter('hsv_upper2_h', 180)
        self.declare_parameter('min_contour_area', 300)

        # --- Kamera model parametreleri (opencv_contour için) ---
        # Kamera dünya çerçevesindeki pozisyonu (ai_camera.sdf ile eşleşmeli)
        self.declare_parameter('camera_x_world',  0.8)
        self.declare_parameter('camera_y_world',  0.0)
        self.declare_parameter('camera_z_world',  1.0)
        # Görüntü boyutu
        self.declare_parameter('camera_width',   640)
        self.declare_parameter('camera_height',  480)
        # Yatay FOV (rad) — ai_camera.sdf: horizontal_fov=1.047 (60°)
        self.declare_parameter('camera_fov_h',   1.047)

        self._detection_method = self.get_parameter('object_detection_method').value
        self._model_name       = self.get_parameter('model_name').value
        self._model_link_name  = self.get_parameter('model_link_name').value
        self._world_name       = self.get_parameter('world_name').value
        self._gz_timeout       = self.get_parameter('gz_call_timeout_sec').value

        self.pose_pub = self.create_publisher(PoseStamped, '/detected_object', 10)
        self.dim_pub  = self.create_publisher(Vector3, '/detected_object_dimensions', 10)

        self._last_reported_dims = None
        self._cached_dims        = None   # boyut cache'i (opencv_contour'da boyut sabit)
        # Mod-bağımsız initialize: opencv mode'da çalışırken `_poll_gz_model`
        # fallback olarak çağrılırsa AttributeError olmasın. Lock her durumda
        # güvenli (gz mode bu satırı override etmez).
        import threading
        self._poll_lock = threading.Lock()

        if self._detection_method == 'opencv_contour':
            self._init_opencv_mode()
        else:
            self._init_gz_mode()

        self.get_logger().info(
            f'Vision Node başladı. Mod: {self._detection_method}'
        )

    # ------------------------------------------------------------------
    # opencv_contour modu — kamera tabanlı tespit
    # ------------------------------------------------------------------

    def _init_opencv_mode(self):
        """Overhead kamera görüntüsünden HSV + kontur ile tespit."""
        try:
            import cv2
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image as SensorImage
            self._cv2    = cv2
            self._bridge = CvBridge()
        except ImportError as e:
            self.get_logger().error(
                f'opencv_contour modu için cv2/cv_bridge gerekli: {e}\n'
                'gz_model moduna geçiliyor.')
            self._detection_method = 'gz_model'
            self._init_gz_mode()
            return

        # Kamera projeksiyon katsayıları
        w   = self.get_parameter('camera_width').value
        h   = self.get_parameter('camera_height').value
        fov = self.get_parameter('camera_fov_h').value
        self._cx = w / 2.0
        self._cy = h / 2.0
        self._fx = (w / 2.0) / math.tan(fov / 2.0)
        self._fy = self._fx   # kare piksel varsayımı

        self.get_logger().info(
            f'Kamera: cx={self._cx:.1f} cy={self._cy:.1f} '
            f'fx=fy={self._fx:.1f}'
        )

        from sensor_msgs.msg import Image as SensorImage
        self._img_cb_group = ReentrantCallbackGroup()
        self.create_subscription(
            SensorImage,
            self.get_parameter('camera_topic').value,
            self._on_image,
            10,
            callback_group=self._img_cb_group,
        )

    def _on_image(self, msg):
        """Kamera görüntüsünden kırmızı kutunun dünya koordinatını hesapla."""
        cv2 = self._cv2
        import numpy as np

        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().debug(f'imgmsg_to_cv2 hata: {e}')
            return

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # HSV parametrelerini oku
        lh  = self.get_parameter('hsv_lower_h').value
        ls  = self.get_parameter('hsv_lower_s').value
        lv  = self.get_parameter('hsv_lower_v').value
        uh  = self.get_parameter('hsv_upper_h').value
        us  = self.get_parameter('hsv_upper_s').value
        uv  = self.get_parameter('hsv_upper_v').value
        lh2 = self.get_parameter('hsv_lower2_h').value
        uh2 = self.get_parameter('hsv_upper2_h').value

        import numpy as np
        mask1 = cv2.inRange(hsv, np.array([lh, ls, lv]),  np.array([uh, us, uv]))
        mask2 = cv2.inRange(hsv, np.array([lh2, ls, lv]), np.array([uh2, us, uv]))
        mask  = cv2.bitwise_or(mask1, mask2)

        # Gürültü temizle
        kernel = np.ones((5, 5), np.uint8)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return

        # En büyük kontur
        cnt  = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < self.get_parameter('min_contour_area').value:
            return

        # Ağırlık merkezi (piksel)
        M = cv2.moments(cnt)
        if M['m00'] == 0.0:
            return
        u = M['m10'] / M['m00']
        v = M['m01'] / M['m00']

        # Piksel → dünya koordinatı
        # Kamera: pozisyon (cam_x, cam_y, cam_z), pitch=π/2 (aşağı bakıyor)
        # pitch=π/2 sonrası eksen eşlemesi:
        #   optik eksen (+X cam) → dünya -Z (aşağı)
        #   image u (+Y cam)     → dünya -Y (ters)
        #   image v (+Z cam)     → dünya -X (ters)
        cam_x = self.get_parameter('camera_x_world').value
        cam_y = self.get_parameter('camera_y_world').value
        cam_z = self.get_parameter('camera_z_world').value
        gz    = self.get_parameter('ground_plane_z').value

        depth = cam_z - gz                          # kameradan zemine mesafe
        x_w   = cam_x - (v - self._cy) / self._fy * depth
        y_w   = cam_y - (u - self._cx) / self._fx * depth

        # Çalışma alanı filtresi
        x_min = self.get_parameter('workspace_x_min').value
        x_max = self.get_parameter('workspace_x_max').value
        y_abs = self.get_parameter('workspace_y_abs_max').value
        if x_w < x_min or x_w > x_max or abs(y_w) > y_abs:
            # Throttled WARN (debug yerine) — silent reject bir tuzaktı:
            # kullanıcı kutuyu spawn edip detection beklerken hiçbir log
            # görmüyordu. Saniyede bir uyarı yeterli.
            self.get_logger().warning(
                f'Nesne ({x_w:+.3f}, {y_w:+.3f}) calisma alani disinda '
                f'(x∈[{x_min:.2f},{x_max:.2f}], |y|≤{y_abs:.2f}). '
                f'Atildi.',
                throttle_duration_sec=1.0,
            )
            return

        # Yükseklik tahmini: kamera Z piksel büyüklüğünden tahmin
        # Kontur alanından yaklaşık boyut (varsayılan 5cm kare kutu)
        dims = self._cached_dims or (0.05, 0.05, 0.05)
        object_center_z = gz + dims[2] / 2.0

        # Boyut yayını (sabit varsayılan)
        if self._cached_dims is None:
            self._publish_dims(dims)

        # Pose yayını
        pose = PoseStamped()
        pose.header.frame_id = 'world'
        pose.header.stamp    = self.get_clock().now().to_msg()
        pose.pose.position.x = x_w
        pose.pose.position.y = y_w
        pose.pose.position.z = object_center_z
        pose.pose.orientation.w = 1.0
        self.pose_pub.publish(pose)

        self.get_logger().info(
            f'[Kamera] Kutu: piksel=({u:.0f},{v:.0f}) '
            f'dünya=({x_w:.3f},{y_w:.3f},{object_center_z:.3f})')

    # ------------------------------------------------------------------
    # gz_model modu — Gazebo CLI tabanlı tespit
    # ------------------------------------------------------------------

    def _init_gz_mode(self):
        self._poll_lock       = threading.Lock()
        self._poll_in_progress = False
        poll_rate = self.get_parameter('poll_rate_hz').value
        self.create_timer(1.0 / poll_rate, self._schedule_poll)

    def _gz_run(self, args: list) -> tuple:
        try:
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=self._gz_timeout)
            return result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            return -1, '', 'timeout'
        except Exception as exc:
            return -1, '', str(exc)

    def _fetch_scene_text(self) -> str:
        service    = f'/world/{self._world_name}/scene/info'
        timeout_ms = max(500, int(self._gz_timeout * 1000))
        code, stdout, stderr = self._gz_run([
            'gz', 'service', '-s', service,
            '--reqtype', 'gz.msgs.Empty',
            '--reptype', 'gz.msgs.Scene',
            '--timeout', str(timeout_ms),
            '--req', '',
        ])
        if code != 0:
            self.get_logger().debug(f'scene/info başarısız (code={code}): {stderr[:200]}')
            return ''
        return stdout

    def _parse_gz_pose(self, output: str):
        match = re.search(r'Pose\s*\[.*?\].*?:\s*\[([^\]]+)\]', output, re.DOTALL)
        if not match:
            return None
        try:
            coords = [float(v) for v in match.group(1).split()]
            return coords[0], coords[1], coords[2]
        except (ValueError, IndexError):
            return None

    def _fetch_pose_from_gz_model(self):
        code, stdout, _ = self._gz_run(['gz', 'model', '-m', self._model_name, '-p'])
        if code != 0:
            return None
        return self._parse_gz_pose(stdout)

    def _schedule_poll(self):
        with self._poll_lock:
            if self._poll_in_progress:
                return
            self._poll_in_progress = True
        threading.Thread(target=self._poll_gz_model, daemon=True).start()

    def _poll_gz_model(self):
        try:
            scene_text  = self._fetch_scene_text()
            coords      = None
            dims        = None
            dims_source = 'scene/info'

            if scene_text:
                coords = parse_model_pose(scene_text, self._model_name)
                dims   = parse_model_dimensions(scene_text, self._model_name, self._model_link_name)

            if coords is None:
                coords = self._fetch_pose_from_gz_model()
            if dims is None:
                dims = (0.05, 0.05, 0.05)
                dims_source = 'fallback'
                self.get_logger().warning(
                    f'Kutu boyutu bulunamadı ({self._model_name}), fallback kullanılıyor.')

            if coords is None:
                self.get_logger().debug(f'{self._model_name} pozu okunamadı')
                return

            x, y, z = coords

            falling_z = self.get_parameter('falling_z_threshold').value
            if z > falling_z:
                self.get_logger().debug(f'Kutu z={z:.3f}, düşüyor, atlandı')
                return

            x_min = self.get_parameter('workspace_x_min').value
            x_max = self.get_parameter('workspace_x_max').value
            y_abs = self.get_parameter('workspace_y_abs_max').value
            if x < x_min or x > x_max or abs(y) > y_abs:
                self.get_logger().debug(f'Kutu ({x:.3f},{y:.3f}) çalışma alanı dışı')
                return

            ground_z        = self.get_parameter('ground_plane_z').value
            object_center_z = ground_z + dims[2] / 2.0

            self._publish_dims(dims)

            pose = PoseStamped()
            pose.header.frame_id = 'world'
            pose.header.stamp    = self.get_clock().now().to_msg()
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = object_center_z
            pose.pose.orientation.w = 1.0
            self.pose_pub.publish(pose)

            dims_tuple = tuple(dims)
            if dims_tuple != self._last_reported_dims:
                self.get_logger().info(
                    f'Kutu boyutu ({dims_source}): '
                    f'{dims[0]:.3f}×{dims[1]:.3f}×{dims[2]:.3f} m')
                self._last_reported_dims = dims_tuple

            self.get_logger().info(
                f'[gz] Kutu: ({x:.3f},{y:.3f},{object_center_z:.3f}) '
                f'boyut({dims[0]:.3f}×{dims[1]:.3f}×{dims[2]:.3f})')
        finally:
            with self._poll_lock:
                self._poll_in_progress = False

    # ------------------------------------------------------------------
    # Ortak yardımcı
    # ------------------------------------------------------------------

    def _publish_dims(self, dims):
        d = Vector3()
        d.x = float(dims[0])
        d.y = float(dims[1])
        d.z = float(dims[2])
        self.dim_pub.publish(d)
        self._cached_dims = dims

        dims_tuple = tuple(dims)
        if dims_tuple != self._last_reported_dims:
            self.get_logger().info(
                f'Kutu boyutu: {d.x:.3f}×{d.y:.3f}×{d.z:.3f} m')
            self._last_reported_dims = dims_tuple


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
