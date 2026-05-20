#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/detach_object.hpp"

namespace ai_arm_bt
{

class DetachObjectNode
  : public BT::RosActionNode<ai_arm_actions::action::DetachObject>
{
public:
  DetachObjectNode(const std::string& name, const BT::NodeConfig& conf,
                   const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<std::string>("object_id", "grasped_box", "Object ID to detach"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    std::string id;
    getInput("object_id", id);
    goal.object_id = id;
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "DetachObjectNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
