#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/set_gripper_span.hpp"

namespace ai_arm_bt
{

class SetGripperSpanNode
  : public BT::RosActionNode<ai_arm_actions::action::SetGripperSpan>
{
public:
  SetGripperSpanNode(const std::string& name, const BT::NodeConfig& conf,
                     const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<double>("span", 0.08, "Gripper span in metres"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    double span = 0.08;
    getInput("span", span);
    goal.span = static_cast<float>(span);
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "SetGripperSpanNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
