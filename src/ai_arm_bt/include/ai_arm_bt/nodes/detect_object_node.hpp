#pragma once
#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_ros2/ros_node_params.hpp"
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include <chrono>

namespace ai_arm_bt
{

// Subscribes to a detection topic and waits until a pose arrives within timeout.
class DetectObjectNode : public BT::StatefulActionNode
{
public:
  DetectObjectNode(const std::string& name, const BT::NodeConfig& conf,
                   const BT::RosNodeParams& params)
    : BT::StatefulActionNode(name, conf), node_(params.nh) {}

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<std::string>("detection_topic", "/detected_object", "Topic name"),
      BT::InputPort<double>("timeout_sec", 15.0, "Timeout in seconds"),
      BT::OutputPort<geometry_msgs::msg::PoseStamped>("output_pose", "Detected pose"),
    };
  }

  BT::NodeStatus onStart() override
  {
    double timeout = 15.0;
    getInput("timeout_sec", timeout);
    timeout_ns_ = static_cast<int64_t>(timeout * 1e9);
    start_time_ = std::chrono::steady_clock::now();
    detected_ = false;

    std::string topic = "/detected_object";
    getInput("detection_topic", topic);

    auto node = node_.lock();
    if (!node) {
      RCLCPP_ERROR(rclcpp::get_logger("DetectObjectNode"), "ROS node expired in DetectObjectNode");
      return BT::NodeStatus::FAILURE;
    }

    sub_ = node->create_subscription<geometry_msgs::msg::PoseStamped>(
      topic, 10,
      [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        last_pose_ = *msg;
        detected_ = true;
      });

    return BT::NodeStatus::RUNNING;
  }

  BT::NodeStatus onRunning() override
  {
    if (detected_) {
      setOutput("output_pose", last_pose_);
      sub_.reset();
      return BT::NodeStatus::SUCCESS;
    }
    auto elapsed = std::chrono::steady_clock::now() - start_time_;
    if (std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() > timeout_ns_) {
      sub_.reset();
      return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::RUNNING;
  }

  void onHalted() override
  {
    sub_.reset();
  }

private:
  std::weak_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr sub_;
  bool detected_{false};
  geometry_msgs::msg::PoseStamped last_pose_;
  std::chrono::time_point<std::chrono::steady_clock> start_time_;
  int64_t timeout_ns_{0};
};

}  // namespace ai_arm_bt
