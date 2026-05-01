"""
AI Arm Controller Node
======================
MoveIt2 Action Client kullanarak robot kolunu ve tutucusunu kontrol eder.
"""

import math
import threading
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetPositionIK
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import String

_STATUS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

class ArmState:
    IDLE = 'IDLE'
    PLANNING = 'PLANNING'
    EXECUTING = 'EXECUTING'
    SUCCEEDED = 'SUCCEEDED'
    ABORTED = 'ABORTED'
    REJECTED = 'REJECTED'
    ERROR = 'ERROR'

class ArmController(Node):
    def __init__(self):
        super().__init__('arm_controller_node')

        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        # Parametreler
        self.declare_parameter('planning_group', 'arm')
        self.declare_parameter('gripper_joint_name', 'gripper_joint')
        self.declare_parameter('arm_joints', ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6'])
        self.declare_parameter('planning_time', 10.0)
        self.declare_parameter('velocity_scaling', 0.3)
        self.declare_parameter('acceleration_scaling', 0.3)

        self._target_cb = MutuallyExclusiveCallbackGroup()
        self._ik_cb = MutuallyExclusiveCallbackGroup()
        self._watchdog_cb = MutuallyExclusiveCallbackGroup()
        self._js_cb = MutuallyExclusiveCallbackGroup()

        # Current joint state (for IK seed)
        self._current_joint_state: JointState = None
        self._js_lock = threading.Lock()

        # Clients
        self._action_client = ActionClient(self, MoveGroup, 'move_action', callback_group=self._ik_cb)
        self._ik_client = self.create_client(GetPositionIK, 'compute_ik', callback_group=self._ik_cb)

        # Publishers & Subscribers
        self._js_sub = self.create_subscription(
            JointState, '/joint_states', self._js_callback, 10,
            callback_group=self._js_cb)
        self._target_sub = self.create_subscription(
            PoseStamped, '/target_pose', self._target_pose_callback, 10,
            callback_group=self._target_cb)
        self._gripper_sub = self.create_subscription(
            String, '/gripper/command', self._gripper_command_callback, 10,
            callback_group=self._target_cb)
        self._status_pub = self.create_publisher(String, '/arm_status', _STATUS_QOS)

        # Gripper Controller Publisher (Direct control)
        # Single path: coordinator -> /gripper/command (String) -> arm_controller -> /gripper_controller/joint_trajectory (JT)
        # No dual-path conflict: arm_controller is the sole JT publisher for the gripper.
        self._gripper_pub = self.create_publisher(
            JointTrajectory, '/gripper_controller/joint_trajectory', 10)

        self._state = ArmState.IDLE
        self._goal_handle = None
        self._move_start_time = None

        # Watchdog Timer
        self.create_timer(2.0, self._watchdog_tick, callback_group=self._watchdog_cb)

        self.get_logger().info('Arm Controller (MoveIt + Gripper) aktif!')
        self._publish_status(ArmState.IDLE)

    def _js_callback(self, msg: JointState):
        with self._js_lock:
            self._current_joint_state = msg

    def _publish_status(self, status):
        msg = String()
        msg.data = status
        self._status_pub.publish(msg)

    def _watchdog_tick(self):
        if self._state not in [ArmState.PLANNING, ArmState.EXECUTING] or self._move_start_time is None:
            return
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if (now_sec - self._move_start_time) > 60.0:
            self.get_logger().error('Hareket timeout!')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)

    def _gripper_command_callback(self, msg: String):
        command = msg.data.lower()
        self.get_logger().info(f'Gripper: {command}')

        traj = JointTrajectory()
        # Drive both fingers directly — gz-sim-mimic-system unavailable on this install
        # gripper_joint:   lower=0.15 (open) → upper=1.047 (close), axis +z
        # gripper_joint_2: upper=-0.15 (open) → lower=-1.047 (close), axis -z (mirror)
        traj.joint_names = ['gripper_joint', 'gripper_joint_2']
        point = JointTrajectoryPoint()
        if command == 'close':
            point.positions = [0.95, -0.95]
            point.time_from_start.sec = 2
        else:
            point.positions = [0.15, -0.15]
            point.time_from_start.sec = 1
        traj.points.append(point)
        self._gripper_pub.publish(traj)

    def _target_pose_callback(self, msg: PoseStamped):
        if self._state in [ArmState.PLANNING, ArmState.EXECUTING]:
            return

        # Orientasyon: Gripper aşağı baksın (180 deg around Y)
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 1.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 0.0

        self.get_logger().info('IK aranıyor...')
        self._state = ArmState.PLANNING
        self._publish_status(ArmState.PLANNING)

        req = GetPositionIK.Request()
        req.ik_request.group_name = self.get_parameter('planning_group').value
        req.ik_request.pose_stamped = msg
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec = 5
        req.ik_request.timeout.nanosec = 0

        # Populate robot state from current joint states for a good IK seed
        with self._js_lock:
            if self._current_joint_state is not None:
                req.ik_request.robot_state.joint_state = self._current_joint_state
            else:
                self.get_logger().warn('No joint state received yet, using zero seed for IK')

        future = self._ik_client.call_async(req)
        future.add_done_callback(self._on_ik_result)

    def _on_ik_result(self, future):
        try:
            res = future.result()
        except Exception as e:
            self.get_logger().error(f'IK service call failed: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return

        if res.error_code.val != 1:
            self.get_logger().error(f'IK bulunamadı! Kod: {res.error_code.val}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return

        joint_names = self.get_parameter('arm_joints').value
        positions = []
        for name in joint_names:
            try:
                idx = res.solution.joint_state.name.index(name)
                positions.append(res.solution.joint_state.position[idx])
            except ValueError:
                self.get_logger().error(f'Joint {name} not in IK solution!')
                self._state = ArmState.ABORTED
                self._publish_status(ArmState.ABORTED)
                return

        self.get_logger().info(f'IK bulundu, joint goals: {[round(p,3) for p in positions]}')
        self._send_joint_goal(positions)

    def _send_joint_goal(self, positions):
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('move_action server not available!')
            self._state = ArmState.ERROR
            self._publish_status(ArmState.ERROR)
            return

        goal = MoveGroup.Goal()
        goal.request.group_name = self.get_parameter('planning_group').value
        goal.request.allowed_planning_time = self.get_parameter('planning_time').value
        goal.request.max_velocity_scaling_factor = self.get_parameter('velocity_scaling').value
        goal.request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scaling').value
        goal.request.num_planning_attempts = 10

        # Populate current robot state
        with self._js_lock:
            if self._current_joint_state is not None:
                goal.request.start_state.joint_state = self._current_joint_state

        joint_names = self.get_parameter('arm_joints').value
        constraints = Constraints()
        for name, pos in zip(joint_names, positions):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = pos
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        goal.request.goal_constraints.append(constraints)

        self._move_start_time = self.get_clock().now().nanoseconds / 1e9
        self._action_client.send_goal_async(goal).add_done_callback(self._goal_response)

    def _goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('Goal rejected by move_group!')
            self._state = ArmState.REJECTED
            self._publish_status(ArmState.REJECTED)
            return

        self.get_logger().info('Goal accepted, executing...')
        self._state = ArmState.EXECUTING
        handle.get_result_async().add_done_callback(self._result_callback)

    def _result_callback(self, future):
        res = future.result()
        # GoalStatus.STATUS_SUCCEEDED == 4
        if res.status == 4:
            self.get_logger().info('Hareket TAMAMLANDI!')
            self._state = ArmState.SUCCEEDED
        else:
            self.get_logger().error(f'Hareket basarisiz, status={res.status}, error_code={res.result.error_code.val}')
            self._state = ArmState.ABORTED
        self._publish_status(self._state)

def main(args=None):
    rclpy.init(args=args)
    node = ArmController()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
