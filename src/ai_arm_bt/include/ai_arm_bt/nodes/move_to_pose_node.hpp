#pragma once
#include "behaviortree_ros2/bt_action_node.hpp"
#include "ai_arm_actions/action/move_to_pose.hpp"

namespace ai_arm_bt
{

class MoveToPoseNode : public BT::RosActionNode<ai_arm_actions::action::MoveToPose>
{
public:
  MoveToPoseNode(const std::string& name, const BT::NodeConfig& conf,
                 const BT::RosNodeParams& params)
    : RosActionNode(name, conf, params) {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<std::string>("target_pose_str", "", "PoseStamped as 'x y z' string"),
      BT::InputPort<std::string>("planner_id", "PTP", "Planner ID"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    std::string planner;
    getInput("planner_id", planner);
    goal.planner_id = planner;
    // target_pose is set by the BT XML port binding
    goal.target_pose.header.frame_id = "world";
    goal.target_pose.pose.orientation.w = 1.0;
    return true;
  }

  BT::NodeStatus onResultReceived(const WrappedResult& res) override
  {
    return res.result->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }

  BT::NodeStatus onFailure(BT::ActionNodeErrorCode err) override
  {
    RCLCPP_ERROR(logger(), "MoveToPoseNode error: %s", BT::toStr(err));
    return BT::NodeStatus::FAILURE;
  }
};

}  // namespace ai_arm_bt
