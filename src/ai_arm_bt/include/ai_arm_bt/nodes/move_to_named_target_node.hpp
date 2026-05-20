#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/move_to_named_target.hpp"

namespace ai_arm_bt
{

class MoveToNamedTargetNode
  : public BT::RosActionNode<ai_arm_actions::action::MoveToNamedTarget>
{
public:
  MoveToNamedTargetNode(const std::string& name, const BT::NodeConfig& conf,
                        const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<std::string>("target_name", "home", "Named target"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    std::string target;
    getInput("target_name", target);
    goal.target_name = target;
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "MoveToNamedTargetNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
