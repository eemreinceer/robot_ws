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
      BT::InputPort<geometry_msgs::msg::PoseStamped>("target_pose", "Target pose"),
      BT::InputPort<std::string>("planner_id", "PTP", "Planner ID"),
      BT::InputPort<bool>("position_only", false,
                          "true → yönelim kısıtı olmadan sadece pozisyona plan yap"),
    });
  }

  bool setGoal(Goal& goal) override
  {
    std::string planner;
    getInput("planner_id", planner);
    goal.planner_id = planner;

    geometry_msgs::msg::PoseStamped target;
    if (!getInput("target_pose", target)) {
      RCLCPP_ERROR(logger(), "MoveToPoseNode: target_pose not provided");
      return false;
    }

    goal.target_pose = target;
    // Hover yüksekliği: uç efektör ofseti (0.132m) + yaklaşma ofseti (0.15m)
    goal.target_pose.pose.position.z += 0.282;
    goal.target_pose.header.frame_id = "world";

    bool pos_only = false;
    getInput("position_only", pos_only);
    if (pos_only) {
      // Esnek yönelim: quaternion normunu koru ama kısıt koyma.
      // Tespit edilen pose'un yönelimi yoksa (sıfır q) pick_ik'in
      // kendi bulduğu açıyı kabul etmesi için w=1 bırakıyoruz;
      // aksi hâlde tespit yönelimini aynen geçiriyoruz.
      const auto& q = target.pose.orientation;
      bool is_zero_quat = (q.x == 0.0 && q.y == 0.0 && q.z == 0.0 && q.w == 0.0);
      if (is_zero_quat) {
        goal.target_pose.pose.orientation.w = 1.0;
      }
      // planning_pipeline boş bırakılırsa action server'daki varsayılan kullanılır;
      // position_only modu kinematics.yaml'daki gevşek eşiklerle çalışır.
    } else {
      // Katı mod: hedefin kendi yönelimini kullan (identity değil!).
      // Yönelim sıfırsa güvenli bir varsayılan (w=1) ata.
      const auto& q = target.pose.orientation;
      bool is_zero_quat = (q.x == 0.0 && q.y == 0.0 && q.z == 0.0 && q.w == 0.0);
      if (is_zero_quat) {
        goal.target_pose.pose.orientation.w = 1.0;
      }
    }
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
