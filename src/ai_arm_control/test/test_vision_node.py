import pytest
from unittest.mock import patch, MagicMock
import rclpy
from ai_arm_control.vision_node import VisionNode


class TestVisionNodeLogic:
    def _capture_publisher(self, node, attr_name: str):
        """Replace *attr_name* publish with a list-capturing stub."""
        pub = getattr(node, attr_name)
        msgs = []
        original = pub.publish

        def stub(msg):
            msgs.append(msg)
            original(msg)

        pub.publish = stub
        return msgs

    def setup_method(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = VisionNode()

    def teardown_method(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def test_valid_pose_published(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        output = "Pose [true_red_box]:\n[0.75 -0.20 0.05]"
        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=output, returncode=0)
            self.node._poll_gz_model()

        assert len(msgs) == 1
        assert msgs[0].pose.position.x == pytest.approx(0.75, abs=1e-6)
        assert msgs[0].pose.position.y == pytest.approx(-0.20, abs=1e-6)
        # Nesne merkezi z = ground_z + height/2 = 0.025 + 0.025 = 0.05
        assert msgs[0].pose.position.z == pytest.approx(0.05, abs=1e-6)
        assert msgs[0].header.frame_id == "world"

    def test_falling_box_filtered(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        # z = 0.25 is above the falling_z_threshold (0.15)
        output = "Pose [true_red_box]:\n[0.75 -0.20 0.25]"
        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=output, returncode=0)
            self.node._poll_gz_model()

        assert len(msgs) == 0

    def test_outside_workspace_x_max_filtered(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        output = "Pose [true_red_box]:\n[2.00 -0.20 0.05]"
        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=output, returncode=0)
            self.node._poll_gz_model()

        assert len(msgs) == 0

    def test_outside_workspace_y_filtered(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        output = "Pose [true_red_box]:\n[0.75 0.70 0.05]"
        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=output, returncode=0)
            self.node._poll_gz_model()

        assert len(msgs) == 0

    def test_invalid_gz_output_no_publish(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        output = "Some random error text without Pose block"
        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=output, returncode=0)
            self.node._poll_gz_model()

        assert len(msgs) == 0

    def test_gz_timeout_handled_gracefully(self):
        msgs = self._capture_publisher(self.node, "pose_pub")

        with patch("ai_arm_control.vision_node.subprocess.run") as mock_run:
            mock_run.side_effect = Exception("Connection refused")
            self.node._poll_gz_model()

        assert len(msgs) == 0
