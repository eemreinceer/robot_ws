#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/move_cartesian_relative.hpp"

namespace ai_arm_bt
{

class MoveCartesianRelativeNode
  : public BT::RosActionNode<ai_arm_actions::action::MoveCartesianRelative>
{
public:
  MoveCartesianRelativeNode(const std::string& name, const BT::NodeConfig& conf,
                             const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<double>("delta_x", 0.0, "X delta (m)"),
      BT::InputPort<double>("delta_y", 0.0, "Y delta (m)"),
      BT::InputPort<double>("delta_z", 0.0, "Z delta (m)"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    double dx = 0.0, dy = 0.0, dz = 0.0;
    getInput("delta_x", dx);
    getInput("delta_y", dy);
    getInput("delta_z", dz);
    goal.delta.x = dx;
    goal.delta.y = dy;
    goal.delta.z = dz;
    goal.eef_step = 0.01f;
    goal.jump_threshold = 0.0f;
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "MoveCartesianRelativeNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
