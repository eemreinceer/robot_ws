#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/attach_object.hpp"

namespace ai_arm_bt
{

class AttachObjectNode
  : public BT::RosActionNode<ai_arm_actions::action::AttachObject>
{
public:
  AttachObjectNode(const std::string& name, const BT::NodeConfig& conf,
                   const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<std::string>("object_id", "grasped_box", "Object ID"),
      BT::InputPort<std::string>("link_name", "Link_6", "Link to attach to"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    std::string id, link;
    getInput("object_id", id);
    getInput("link_name", link);
    goal.object_id = id;
    goal.link_name = link;
    goal.touch_links = {"Link_6", "Gripper_link1", "Gripper_link2"};
    goal.dimensions.x = 0.04;
    goal.dimensions.y = 0.04;
    goal.dimensions.z = 0.04;
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "AttachObjectNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
