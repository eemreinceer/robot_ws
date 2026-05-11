"""
AI Arm Controller Node v2
==========================
MoveIt2 Action Client kullanarak robot kolunu ve tutucusunu kontrol eder.

Yeni Ozellikler:
  - Pilz Cartesian LIN/PTP destegi
  - Adaptif gripper (/gripper/target_span)
  - /planner_type topic'inden LIN/PTP secimi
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
from std_msgs.msg import String, Float64
import tf2_ros
import tf2_geometry_msgs

from ai_arm_control.gripper_calculator import (
    object_width_to_gripper_angle,
    compute_gripper_steps,
)
from ai_arm_control.forward_kinematics import ForwardKinematics
from ai_arm_control.inverse_kinematics import InverseKinematics
from ai_arm_control.pid_controller import PIDController
from ai_arm_control.trajectory_planner import TrajectoryPlanner
from ai_arm_control.collision_checker import CollisionChecker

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

        # --- Parametreler ---
        self.declare_parameter('planning_group', 'arm')
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('gripper_joint_name', 'gripper_joint')
        self.declare_parameter('arm_joints', ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6'])
        self.declare_parameter('planning_time', 10.0)
        self.declare_parameter('velocity_scaling', 0.3)
        self.declare_parameter('acceleration_scaling', 0.3)
        self.declare_parameter('planning_pipeline', 'pilz_industrial_motion_planner')
        self.declare_parameter('planner_id', 'LIN')
        self.declare_parameter('validate_ik_with_fk', True)

        # --- Kinematics & Control Modules ---
        self._fk = ForwardKinematics()
        self._ik = InverseKinematics()
        self._pid = PIDController()
        self._trajectory_planner = TrajectoryPlanner()
        self._collision_checker = CollisionChecker()

        # --- TF2 ---
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._target_cb = MutuallyExclusiveCallbackGroup()
        self._ik_cb = MutuallyExclusiveCallbackGroup()
        self._watchdog_cb = MutuallyExclusiveCallbackGroup()
        self._js_cb = MutuallyExclusiveCallbackGroup()
        self._gripper_span_cb = MutuallyExclusiveCallbackGroup()
        # Planner type ile target pose ayni callback group'ta (sirali islenmesi icin)
        self._planner_cb = self._target_cb

        # --- State ---
        self._current_joint_state = None
        self._js_lock = threading.Lock()
        self._planner_type = 'PTP'  # default
        self._planning_pipeline = self.get_parameter('planning_pipeline').value
        self._target_span = None    # adaptif gripper hedefi
        self._ik_retry_count = 0
        self._ik_max_retries = 9
        self._ik_target_pose = None

        # --- Clients ---
        self._action_client = ActionClient(self, MoveGroup, 'move_action', callback_group=self._ik_cb)
        self._ik_client = self.create_client(GetPositionIK, 'compute_ik', callback_group=self._ik_cb)

        # --- Subscribers ---
        self._js_sub = self.create_subscription(
            JointState, '/joint_states', self._js_callback, 10,
            callback_group=self._js_cb)
        self._target_sub = self.create_subscription(
            PoseStamped, '/target_pose', self._target_pose_callback, 10,
            callback_group=self._target_cb)
        self._gripper_sub = self.create_subscription(
            String, '/gripper/command', self._gripper_command_callback, 10,
            callback_group=self._target_cb)
        self._gripper_span_sub = self.create_subscription(
            Float64, '/gripper/target_span', self._gripper_span_callback, 10,
            callback_group=self._gripper_span_cb)
        self._planner_sub = self.create_subscription(
            String, '/planner_type', self._planner_type_callback, 10,
            callback_group=self._planner_cb)
        self._named_target_sub = self.create_subscription(
            String, '/named_target', self._named_target_callback, 10,
            callback_group=self._planner_cb)
        self._status_pub = self.create_publisher(String, '/arm_status', _STATUS_QOS)

        # --- Gripper Controller Publisher ---
        self._gripper_pub = self.create_publisher(
            JointTrajectory, '/gripper_controller/joint_trajectory', 10)

        self._state = ArmState.IDLE
        self._goal_handle = None
        self._move_start_time = None

        # --- Watchdog ---
        self.create_timer(2.0, self._watchdog_tick, callback_group=self._watchdog_cb)

        self.get_logger().info('Arm Controller v2 (Pilz LIN/PTP + Adaptif Gripper) aktif!')
        self._publish_status(ArmState.IDLE)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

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

    def _planner_type_callback(self, msg: String):
        raw = msg.data.strip()
        if '/' in raw:
            parts = raw.split('/', 1)
            self._planning_pipeline = parts[0]
            self._planner_type = parts[1]
        else:
            self._planning_pipeline = self.get_parameter('planning_pipeline').value
            self._planner_type = raw
        self.get_logger().info(
            f'Planner set: pipeline={self._planning_pipeline}, planner={self._planner_type}'
        )

    def _named_target_callback(self, msg: String):
        target_name = msg.data.strip()
        if not target_name:
            return
        # Cancel any ongoing IK retries and force-override state for home
        if self._state in [ArmState.PLANNING, ArmState.EXECUTING]:
            self.get_logger().warning(
                f'Named target "{target_name}" overriding active state {self._state}'
            )
        self.get_logger().info(f'Named target received: {target_name}')
        self._execute_named_target_by_name(target_name)

    def _gripper_span_callback(self, msg: Float64):
        self._target_span = msg.data
        self.get_logger().debug(f'Target gripper span: {msg.data:.3f}m')

    def _gripper_command_callback(self, msg: String):
        command = msg.data.lower()
        self.get_logger().info(f'Gripper command: {command}')

        traj = JointTrajectory()
        traj.joint_names = ['Gripper_joint1', 'Gripper_joint2']
        point = JointTrajectoryPoint()

        if command == 'close':
            point.positions = [0.0873, 0.0873]
            point.time_from_start.sec = 1
        elif command == 'open':
            point.positions = [-0.6981, -0.6981]
            point.time_from_start.sec = 1
        elif command == 'close_steps' and self._target_span is not None:
            # Adaptif kavrama: hedef span'e gore aci hesapla
            target_angle = object_width_to_gripper_angle(self._target_span)
            steps = compute_gripper_steps(
                current_theta=-0.6981,
                target_theta=target_angle,
                num_steps=5,
            )
            # Son adimi gonder (tum adimlar tek trajectory point olarak)
            point.positions = [steps[-1], steps[-1]]
            point.time_from_start.sec = 2  # Yavas kapatma
            self.get_logger().info(
                f'Adaptive close: span={self._target_span:.3f}m -> '
                f'angle={target_angle:.3f}rad'
            )
        elif command == 'open_span' and self._target_span is not None:
            # Nesne boyutuna gore ac
            target_angle = object_width_to_gripper_angle(self._target_span)
            point.positions = [target_angle, target_angle]
            point.time_from_start.sec = 1
            self.get_logger().info(
                f'Adaptive open: span={self._target_span:.3f}m -> '
                f'angle={target_angle:.3f}rad'
            )
        else:
            # default: open
            point.positions = [-0.6981, -0.6981]
            point.time_from_start.sec = 1

        traj.points.append(point)
        self._gripper_pub.publish(traj)

    def _target_pose_callback(self, msg: PoseStamped):
        if self._state in [ArmState.PLANNING, ArmState.EXECUTING]:
            return

        # --- TF: world -> base_link ---
        target_frame = self.get_parameter('target_frame').value
        try:
            transform_timeout = rclpy.duration.Duration(seconds=2.0)
            target_in_base = self._tf_buffer.transform(
                msg, target_frame, timeout=transform_timeout)
        except tf2_ros.LookupException as e:
            self.get_logger().error(f'TF Lookup hatasi: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return
        except tf2_ros.ExtrapolationException as e:
            self.get_logger().error(f'TF Extrapolation hatasi: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return
        except Exception as e:
            self.get_logger().error(f'TF transform hatasi: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return

        # Orientasyon fallback - Eğer tüm değerler 0 ise (geçersiz quaternion)
        q = target_in_base.pose.orientation
        if abs(q.x) < 1e-6 and abs(q.y) < 1e-6 and abs(q.z) < 1e-6 and abs(q.w) < 1e-6:
            # Varsayılan: Aşağı bak (180 deg Y) + hafif eğim
            target_in_base.pose.orientation.y = 0.996
            target_in_base.pose.orientation.w = 0.087

        self.get_logger().info(
            f'IK araniyor (base_link frame), planner={self._planner_type}...'
        )
        self._state = ArmState.PLANNING
        self._publish_status(ArmState.PLANNING)

        # IK: mevcut joint state ile dene, basarisiz olursa farkli seed'lerle yeniden dene
        self._ik_target_pose = target_in_base
        self._ik_retry_count = 0
        self._try_ik(target_in_base, seed_state=None)

    def _make_ik_request(self, pose: PoseStamped, seed_js=None):
        """IK servisi icin Request olustur."""
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.get_parameter('planning_group').value
        req.ik_request.pose_stamped = pose
        req.ik_request.avoid_collisions = False  # MoveIt trajectory planner handles collision avoidance
        req.ik_request.timeout.sec = 1
        req.ik_request.timeout.nanosec = 0  # 1.0s (kinematics_solver_timeout=0.5 ile uyumlu)
        if seed_js is not None:
            req.ik_request.robot_state.joint_state = seed_js
        return req

    def _try_ik(self, pose: PoseStamped, seed_state=None):
        """IK'yi verilen seed ile dene."""
        from sensor_msgs.msg import JointState as JS
        joint_names = self.get_parameter('arm_joints').value

        if seed_state is None:
            seed_index = self._ik_retry_count
        else:
            seed_index = seed_state

        with self._js_lock:
            cur_js = self._current_joint_state

        def _cur_pos():
            if cur_js is not None and len(cur_js.position) >= 6:
                return list(cur_js.position[:6])
            return [0.0] * 6

        if seed_index == 0:
            # Deneme 0: mevcut joint state (hover konfigürasyonu)
            seed = cur_js if cur_js is not None else JS()
            if cur_js is None:
                seed.name = joint_names
                seed.position = [0.0] * len(joint_names)
        elif seed_index == 1:
            # Deneme 1: mevcut j1 + alçak-z için j2 artır, j3 azalt (descent seed)
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [
                base[0],
                min(1.57, base[1] + 0.4),   # j2 artır
                max(-1.57, base[2] - 0.4),  # j3 azalt
                base[3],
                min(1.57, base[4] + 0.5),   # j5 artır
                base[5],
            ]
        elif seed_index == 2:
            # Deneme 2: mevcut j1 + agresif alçak-z seed
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [
                base[0],
                min(1.57, base[1] + 0.7),
                max(-1.57, base[2] - 0.7),
                -0.3,
                1.5,
                0.0,
            ]
        elif seed_index == 3:
            # Deneme 3: mevcut j1 + orta alçak-z (j2 pozitif, j3 sıfır)
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [base[0], min(1.57, base[1] + 0.9), 0.0, 0.0, 0.3, 0.0]
        elif seed_index == 4:
            # Deneme 4: home + yüksek bükü (j2 neg, j3 pos — üst workspace)
            seed = JS()
            seed.name = joint_names
            seed.position = [0.0, -0.5, 0.5, 0.0, 0.5, 0.0]
        elif seed_index == 5:
            # Deneme 5: home konfigürasyonu
            seed = JS()
            seed.name = joint_names
            seed.position = [0.0] * len(joint_names)
        elif seed_index == 6:
            # Deneme 6: saga rotation + bükü
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [base[0], -0.8, 0.8, 0.0, 0.8, 0.0]
        elif seed_index == 7:
            # Deneme 7: geniş arama — j2 pozitif, j3 negatif, j1 mevcut
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [base[0], 1.0, -0.4, -0.3, 1.0, 0.0]
        elif seed_index == 8:
            # Deneme 8: tam saga rotation, hafif bükü
            seed = JS()
            seed.name = joint_names
            seed.position = [1.0, -0.5, 0.5, 0.5, 0.5, 0.3]
        elif seed_index == 9:
            # Deneme 9: tam sola rotation, hafif bükü
            seed = JS()
            seed.name = joint_names
            seed.position = [-1.0, -0.5, 0.5, -0.5, 0.5, -0.3]
        else:
            # Son deneme: geniş j2 pozitif arama
            base = _cur_pos()
            seed = JS()
            seed.name = joint_names
            seed.position = [base[0], 1.2, -0.5, 0.0, 1.2, 0.0]

        req = self._make_ik_request(pose, seed_js=seed)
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

        if res.error_code.val == 1:
            self.get_logger().info('IK cozumu bulundu, dogrulanıyor...')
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
            # Joint limit validation — must match URDF and joint_limits.yaml (all ±3.14)
            joint_limits = [
                (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14),
                (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)
            ]
            limit_violated = False
            for i, (pos, (lo, hi)) in enumerate(zip(positions, joint_limits)):
                if pos < lo - 0.01 or pos > hi + 0.01:
                    self.get_logger().warning(
                        f'IK joint {i+1}={pos:.3f} limit disi [{lo:.2f},{hi:.2f}], '
                        f'farkli seed deneniyor...'
                    )
                    limit_violated = True
                    break
            if limit_violated:
                self._ik_retry_count += 1
                if self._ik_retry_count <= self._ik_max_retries:
                    self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                else:
                    self.get_logger().error('Joint limit violation: max retries exceeded.')
                    self._state = ArmState.ABORTED
                    self._publish_status(ArmState.ABORTED)
                return

            self._validate_and_execute(positions)
        else:
            # IK Basarisiz
            self._ik_retry_count += 1
            if self._ik_retry_count <= self._ik_max_retries:
                self.get_logger().warning(
                    f'IK bulunamadi (kod {res.error_code.val}), '
                    f'farkli seed ile yeniden deneniyor '
                    f'({self._ik_retry_count}/{self._ik_max_retries})...'
                )
                self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
            else:
                self.get_logger().error(
                    f'IK {self._ik_max_retries + 1} denemede bulunamadi! '
                    f'Son kod: {res.error_code.val}.'
                )
                self._state = ArmState.ABORTED
                self._publish_status(ArmState.ABORTED)

    def _check_trajectory_safety(self, target_positions):
        with self._js_lock:
            if self._current_joint_state is None:
                self.get_logger().warning('No current joint state, skipping collision check')
                return True
            current_positions = list(self._current_joint_state.position[:6])

        joint_limits = [
            [-3.14, 3.14], [-1.57, 1.57], [-1.57, 1.57],
            [-3.14, 3.14], [-1.57, 1.57], [-3.14, 3.14]
        ]
        clamped_target = []
        for pos, (lower, upper) in zip(target_positions, joint_limits):
            clamped_target.append(max(lower, min(upper, pos)))

        trajectory = self._trajectory_planner.plan_minimum_jerk(
            current_positions, clamped_target, duration=2.0, num_points=50
        )

        has_collision, idx = self._collision_checker.check_trajectory_collision(trajectory)
        if has_collision:
            self.get_logger().warning(f'Collision detected at waypoint {idx}')
            return False

        self.get_logger().debug('Trajectory collision check passed')
        return True

    def _validate_and_execute(self, positions):
        self.get_logger().info(f'IK bulundu, joint goals: {[round(p, 3) for p in positions]}')
        
        # Validate IK solution with forward kinematics
        if self.get_parameter('validate_ik_with_fk').value:
            try:
                fk_pose = self._fk.compute_pose(positions)
                target_pose = self._ik_target_pose.pose.position
                error = math.sqrt(
                    (fk_pose.position.x - target_pose.x)**2 +
                    (fk_pose.position.y - target_pose.y)**2 +
                    (fk_pose.position.z - target_pose.z)**2
                )
                if error > 0.05:  # 5cm hata payi - artik FK dogru oldugu icin buna guvenebiliriz
                    self.get_logger().warning(f'IK validation failed: FK error = {error:.4f}m. Retrying with different seed...')
                    self._ik_retry_count += 1
                    if self._ik_retry_count <= self._ik_max_retries:
                        self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                        return
                    else:
                        self.get_logger().error(f'IK validation failed after {self._ik_max_retries+1} attempts.')
                        self._state = ArmState.ABORTED
                        self._publish_status(ArmState.ABORTED)
                        return
                else:
                    self.get_logger().debug(f'IK validated: FK error = {error:.4f}m')
            except Exception as e:
                self.get_logger().warning(f'Could not validate IK solution: {e}')

        if not self._check_trajectory_safety(positions):
            self.get_logger().error('Trajectory collision detected!')
            self._ik_retry_count += 1
            if self._ik_retry_count <= self._ik_max_retries:
                self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                return
            else:
                self.get_logger().error('No collision-free trajectory found.')
                self._state = ArmState.ABORTED
                self._publish_status(ArmState.ABORTED)
                return

        self._send_joint_goal(positions)

    def _execute_named_target_by_name(self, name):
        """Isimli bir hedefe (home vb.) hareket et."""
        if name == 'home':
            # Home for joint-space motion: always use OMPL, never Pilz LIN
            self._planning_pipeline = 'ompl'
            self._planner_type = 'RRTConnectkConfigDefault'
            self._state = ArmState.PLANNING
            joint_names = self.get_parameter('arm_joints').value
            positions = [0.0] * len(joint_names)
            self.get_logger().info('Moving to HOME (all zeros) via OMPL...')
            self._send_joint_goal(positions)
        else:
            self.get_logger().error(f'Unknown named target: {name}')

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

        # Pipeline ve planner secimi (pilz veya ompl)
        goal.request.pipeline_id = self._planning_pipeline
        goal.request.planner_id = self._planner_type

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

        # Workspace bounds — eliminates ValidateWorkspaceBounds warning and bounds OMPL search
        goal.request.workspace_parameters.header.frame_id = 'base_link'
        goal.request.workspace_parameters.min_corner.x = -1.5
        goal.request.workspace_parameters.min_corner.y = -1.5
        goal.request.workspace_parameters.min_corner.z = -0.5
        goal.request.workspace_parameters.max_corner.x = 1.5
        goal.request.workspace_parameters.max_corner.y = 1.5
        goal.request.workspace_parameters.max_corner.z = 1.5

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
        if res.status == 4:  # STATUS_SUCCEEDED
            self.get_logger().info('Hareket TAMAMLANDI!')
            self._state = ArmState.SUCCEEDED
        else:
            self.get_logger().error(
                f'Hareket basarisiz, status={res.status}, '
                f'error_code={res.result.error_code.val}'
            )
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
