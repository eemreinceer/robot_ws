#include "rclcpp/rclcpp.hpp"
#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_ros2/ros_node_params.hpp"
#include "ament_index_cpp/get_package_share_directory.hpp"

#include "ai_arm_bt/nodes/move_to_pose_node.hpp"
#include "ai_arm_bt/nodes/move_cartesian_relative_node.hpp"
#include "ai_arm_bt/nodes/move_to_named_target_node.hpp"
#include "ai_arm_bt/nodes/set_gripper_span_node.hpp"
#include "ai_arm_bt/nodes/attach_object_node.hpp"
#include "ai_arm_bt/nodes/detach_object_node.hpp"
#include "ai_arm_bt/nodes/detect_object_node.hpp"

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("bt_executor");

  BT::BehaviorTreeFactory factory;
  BT::RosNodeParams params;
  params.nh = node;
  params.server_timeout = std::chrono::milliseconds(2000);
  params.wait_for_server_timeout = std::chrono::milliseconds(5000);

  factory.registerNodeType<ai_arm_bt::MoveToPoseNode>("MoveToPose", params);
  factory.registerNodeType<ai_arm_bt::MoveCartesianRelativeNode>("MoveCartesianRelative", params);
  factory.registerNodeType<ai_arm_bt::MoveToNamedTargetNode>("MoveToNamedTarget", params);
  factory.registerNodeType<ai_arm_bt::SetGripperSpanNode>("SetGripperSpan", params);
  factory.registerNodeType<ai_arm_bt::AttachObjectNode>("AttachObject", params);
  factory.registerNodeType<ai_arm_bt::DetachObjectNode>("DetachObject", params);
  factory.registerNodeType<ai_arm_bt::DetectObjectNode>("DetectObject", params);

  auto pkg_dir = ament_index_cpp::get_package_share_directory("ai_arm_bt");
  auto tree_path = pkg_dir + "/trees/pick_and_place.xml";

  RCLCPP_INFO(node->get_logger(), "Loading BT from: %s", tree_path.c_str());
  auto tree = factory.createTreeFromFile(tree_path);

  rclcpp::Rate rate(10);
  while (rclcpp::ok()) {
    auto status = tree.tickOnce();
    if (status != BT::NodeStatus::RUNNING) {
      RCLCPP_INFO(node->get_logger(), "BT finished with status: %s",
                  BT::toStr(status).c_str());
      break;
    }
    rclcpp::spin_some(node);
    rate.sleep();
  }

  rclcpp::shutdown();
  return 0;
}
