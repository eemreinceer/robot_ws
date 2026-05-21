"""
AI Arm Controller Node v2
==========================
MoveIt2 Action Client kullanarak robot kolunu ve tutucusunu kontrol eder.

Yeni Ozellikler:
  - Pilz Cartesian LIN/PTP destegi
  - Adaptif gripper (/gripper/target_span)
  - /planner_type topic'inden LIN/PTP secimi
"""
import json
import math
import threading
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints, JointConstraint,
    PositionConstraint, OrientationConstraint, BoundingVolume,
)
from moveit_msgs.srv import GetPositionIK
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose as GeoPose, PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import String, Float64
import tf2_ros
import tf2_geometry_msgs

from ai_arm_control.gripper_calculator import (
    compute_gripper_steps,
    span_to_joint_angle,
)
from ai_arm_control.forward_kinematics import ForwardKinematics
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
    _ARM_JOINT_LIMITS = [
        (-3.14, 3.14),  # Joint_1
        (-3.14, 3.14),  # Joint_2
        (-3.14, 3.14),  # Joint_3
        (-3.14, 3.14),  # Joint_4
        (-3.14, 3.14),  # Joint_5
        (-3.14, 3.14),  # Joint_6
    ]
    _IK_BRANCH_WEIGHTS = [1.0, 3.0, 3.0, 1.5, 1.0, 1.0]
    _IK_BRANCH_COST_THRESHOLD = 1.5

    def __init__(self):
        super().__init__('arm_controller_node')

        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        # --- Parametreler ---
        self.declare_parameter('planning_group', 'arm')
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('gripper_joint_name', 'Gripper_joint1')
        self.declare_parameter('arm_joints', ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6'])
        self.declare_parameter('planning_time', 10.0)
        self.declare_parameter('velocity_scaling', 0.3)
        self.declare_parameter('acceleration_scaling', 0.3)
        self.declare_parameter('planning_pipeline', 'pilz_industrial_motion_planner')
        self.declare_parameter('planner_id', 'LIN')
        self.declare_parameter('validate_ik_with_fk', True)
        self.declare_parameter('ik_fk_tolerance_m', 0.02)
        self.declare_parameter('ik_avoid_collisions', True)

        # --- Kinematics & Control Modules ---
        self._fk = ForwardKinematics()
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
        # Gripper span and command share a callback group so span is processed
        # before the command when coordinator publishes them back-to-back.
        self._gripper_span_cb = self._target_cb
        # Planner type ile target pose ayni callback group'ta (sirali islenmesi icin)
        self._planner_cb = self._target_cb

        # --- State ---
        self._current_joint_state = None
        self._js_lock = threading.Lock()
        # Guards the PLANNING→EXECUTING transition against concurrent future callbacks
        # (future.add_done_callback bypasses ROS2 callback groups in MultiThreadedExecutor)
        self._ik_execute_lock = threading.Lock()
        self._planner_type = 'PTP'  # default
        self._planning_pipeline = self.get_parameter('planning_pipeline').value
        self._target_span = None    # adaptif gripper hedefi
        self._last_gripper_angle = -0.6981
        self._ik_retry_count = 0
        self._ik_max_retries = 12
        self._ik_target_pose = None
        self._ik_best_positions = None
        self._ik_best_cost = float('inf')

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

    def _agent_debug_log(self, hypothesis_id: str, location: str, message: str, data: dict):
        try:
            payload = {
                'sessionId': 'c472b8',
                'runId': 'ik-debug',
                'hypothesisId': hypothesis_id,
                'location': location,
                'message': message,
                'data': data,
                'timestamp': int(time.time() * 1000),
            }
            with open('/home/pipe/projects/robot_ws/.cursor/debug-c472b8.log', 'a') as f:
                f.write(json.dumps(payload, default=str) + '\n')
        except Exception:
            pass

    def _pose_snapshot(self, pose_stamped: PoseStamped):
        pose = pose_stamped.pose
        return {
            'frame_id': pose_stamped.header.frame_id,
            'position': {
                'x': round(float(pose.position.x), 4),
                'y': round(float(pose.position.y), 4),
                'z': round(float(pose.position.z), 4),
            },
            'orientation': {
                'x': round(float(pose.orientation.x), 4),
                'y': round(float(pose.orientation.y), 4),
                'z': round(float(pose.orientation.z), 4),
                'w': round(float(pose.orientation.w), 4),
            },
        }

    def _joint_snapshot(self, joint_state):
        if joint_state is None:
            return None
        return {
            'names': list(joint_state.name),
            'positions': [round(float(p), 4) for p in joint_state.position],
        }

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

    def _parse_gripper_command(self, raw: str):
        """Parse 'command' or 'command:span_m' messages."""
        text = raw.strip()
        if ':' in text:
            command, span_text = text.split(':', 1)
            return command.lower(), float(span_text)
        return text.lower(), None

    def _gripper_command_callback(self, msg: String):
        command, span_override = self._parse_gripper_command(msg.data)
        if span_override is not None:
            self._target_span = span_override
        self.get_logger().info(f'Gripper command: {command}')

        traj = JointTrajectory()
        traj.joint_names = ['Gripper_joint1', 'Gripper_joint2']
        point = JointTrajectoryPoint()

        if command == 'close':
            point.positions = [0.0873, 0.0873]
            point.time_from_start.sec = 1
            self._last_gripper_angle = 0.0873
        elif command == 'open':
            point.positions = [-0.6981, -0.6981]
            point.time_from_start.sec = 1
            self._last_gripper_angle = -0.6981
        elif command == 'close_steps' and self._target_span is None:
            self.get_logger().error(
                'close_steps without target span; publish command as close_steps:<span_m>'
            )
        elif command == 'close_steps' and self._target_span is not None:
            target_angle = span_to_joint_angle(self._target_span)
            steps = compute_gripper_steps(
                current_theta=self._last_gripper_angle,
                target_theta=target_angle,
                num_steps=5,
            )
            for i, step in enumerate(steps, start=1):
                step_point = JointTrajectoryPoint()
                step_point.positions = [step, step]
                step_point.time_from_start.sec = i
                traj.points.append(step_point)
            self._last_gripper_angle = target_angle
            self.get_logger().info(
                f'Adaptive close: span={self._target_span:.3f}m -> '
                f'angle={target_angle:.3f}rad in {len(steps)} steps'
            )
            self._gripper_pub.publish(traj)
            return
        elif command == 'open_span' and self._target_span is not None:
            target_angle = span_to_joint_angle(self._target_span)
            point.positions = [target_angle, target_angle]
            point.time_from_start.sec = 1
            self._last_gripper_angle = target_angle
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

        target_msg = msg
        target_has_orientation = True
        raw_frame = msg.header.frame_id
        if '|' in raw_frame:
            frame_parts = raw_frame.split('|')
            frame_id = frame_parts[0]
            metadata = {}
            for part in frame_parts[1:]:
                if '=' in part:
                    key, value = part.split('=', 1)
                    metadata[key] = value
            planner_override = metadata.get('planner')
            if planner_override:
                self._planner_type_callback(String(data=planner_override))
            target_has_orientation = metadata.get('orientation', 'explicit') != 'none'
            target_msg = PoseStamped()
            target_msg.header = msg.header
            target_msg.header.frame_id = frame_id
            target_msg.pose = msg.pose

        # --- TF: world -> base_link ---
        target_frame = self.get_parameter('target_frame').value
        try:
            transform_timeout = rclpy.duration.Duration(seconds=2.0)
            target_in_base = self._tf_buffer.transform(
                target_msg, target_frame, timeout=transform_timeout)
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
            # Varsayılan: gerçek 180 derece Y dönüşü ile aşağı bak.
            target_in_base.pose.orientation.x = 0.0
            target_in_base.pose.orientation.y = 1.0
            target_in_base.pose.orientation.z = 0.0
            target_in_base.pose.orientation.w = 0.0

        self._state = ArmState.PLANNING
        self._publish_status(ArmState.PLANNING)
        self._ik_target_pose = target_in_base
        with self._js_lock:
            cur_js = self._current_joint_state
        # region agent log
        self._agent_debug_log(
            'H1,H2,H3,H4',
            'arm_controller.py:_target_pose_callback',
            'target pose transformed and planner branch selected',
            {
                'planner_type': self._planner_type,
                'planning_pipeline': self._planning_pipeline,
                'target_has_orientation': bool(target_has_orientation),
                'target_pose': self._pose_snapshot(target_in_base),
                'current_joint_state': self._joint_snapshot(cur_js),
            },
        )
        # endregion

        if self._planner_type == 'LIN':
            self.get_logger().info('LIN Cartesian hareket: pose goal dogrudan gonderiliyor...')
            self._send_cartesian_goal(target_in_base, include_orientation=target_has_orientation)
        else:
            # PTP veya diger joint-space planner
            self.get_logger().info(
                f'IK araniyor (base_link frame), planner={self._planner_type}...'
            )
            self._reset_ik_search()
            self._try_ik(target_in_base, seed_state=None)

    def _reset_ik_search(self):
        self._ik_retry_count = 0
        self._ik_best_positions = None
        self._ik_best_cost = float('inf')

    def _current_arm_positions(self):
        joint_names = self.get_parameter('arm_joints').value
        with self._js_lock:
            cur_js = self._current_joint_state
        if cur_js is None:
            return None
        by_name = dict(zip(cur_js.name, cur_js.position))
        if not all(name in by_name for name in joint_names):
            return None
        return [by_name[name] for name in joint_names]

    @staticmethod
    def _wrapped_joint_delta(current: float, target: float) -> float:
        delta = target - current
        while delta > math.pi:
            delta -= 2.0 * math.pi
        while delta < -math.pi:
            delta += 2.0 * math.pi
        return delta

    def _ik_branch_cost(self, solution: list) -> float:
        """Weighted joint-space distance from current config (lower = smoother PTP)."""
        current = self._current_arm_positions()
        if current is None:
            return 0.0
        cost = 0.0
        for cur, sol, weight in zip(
            current, solution, self._IK_BRANCH_WEIGHTS,
        ):
            cost += weight * abs(self._wrapped_joint_delta(cur, sol))
        if abs(solution[2]) > 2.0:
            cost += 4.0
        return cost

    def _make_ik_request(self, pose: PoseStamped, seed_js=None, avoid_collisions=None):
        """IK servisi icin Request olustur."""
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.get_parameter('planning_group').value
        req.ik_request.pose_stamped = pose
        if avoid_collisions is None:
            avoid_collisions = self.get_parameter('ik_avoid_collisions').value
        req.ik_request.avoid_collisions = bool(avoid_collisions)
        # pick_ik global modu için yeterli süre: kinematics_solver_timeout (0.5s) + marj
        req.ik_request.timeout.sec = 1
        req.ik_request.timeout.nanosec = 0
        if seed_js is not None:
            req.ik_request.robot_state.joint_state = seed_js

        # NOT: Joint_3 kobra kısıtı IK request'ten kaldırıldı.
        # pick_ik'te ek constraint cost_threshold'u aşıp feasible çözümleri
        # reddettiriyordu. Kobra tespiti _validate_and_execute içindeki
        # joint limit kontrolüyle yapılıyor.
        return req

    def _diagnose_ik_variant(self, pose: PoseStamped, label: str, avoid_collisions: bool):
        with self._js_lock:
            seed = self._current_joint_state
        req = self._make_ik_request(
            pose,
            seed_js=seed,
            avoid_collisions=avoid_collisions,
        )
        # region agent log
        self._agent_debug_log(
            'H1,H2,H3',
            'arm_controller.py:_diagnose_ik_variant',
            'diagnostic compute_ik call',
            {
                'label': label,
                'pose': self._pose_snapshot(pose),
                'seed_joint_state': self._joint_snapshot(seed),
                'avoid_collisions': bool(avoid_collisions),
            },
        )
        # endregion

        future = self._ik_client.call_async(req)

        def _log_diagnostic_result(done_future):
            try:
                res = done_future.result()
                positions = None
                if res.error_code.val == 1:
                    joint_names = self.get_parameter('arm_joints').value
                    positions = []
                    for name in joint_names:
                        idx = res.solution.joint_state.name.index(name)
                        positions.append(round(float(res.solution.joint_state.position[idx]), 4))
                # region agent log
                self._agent_debug_log(
                    'H1,H2,H3',
                    'arm_controller.py:_diagnose_ik_variant',
                    'diagnostic compute_ik result',
                    {
                        'label': label,
                        'avoid_collisions': bool(avoid_collisions),
                        'error_code': int(res.error_code.val),
                        'solution_positions': positions,
                    },
                )
                # endregion
            except Exception as e:
                # region agent log
                self._agent_debug_log(
                    'H1,H2,H3',
                    'arm_controller.py:_diagnose_ik_variant',
                    'diagnostic compute_ik exception',
                    {'label': label, 'error': str(e)},
                )
                # endregion

        future.add_done_callback(_log_diagnostic_result)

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
            if cur_js is not None:
                by_name = dict(zip(cur_js.name, cur_js.position))
                if all(name in by_name for name in joint_names):
                    return [by_name[name] for name in joint_names]
            return [1.5708, 0.0, 0.0, 0.0, 0.0, 0.0]

        def _clamp_joint(joint_index, position):
            lower, upper = self._ARM_JOINT_LIMITS[joint_index]
            return max(lower, min(upper, position))

        # Hedef yönünden J1 hesapla — doğal ileri-uzanış için temel
        if self._ik_target_pose is not None:
            tx = self._ik_target_pose.pose.position.x
            ty = self._ik_target_pose.pose.position.y
            j1_from_target = _clamp_joint(0, math.atan2(ty, tx))
        else:
            j1_from_target = 1.5708

        if seed_index == 0:
            # Deneme 0: mevcut arm joint state — gripper jointlerini filtrele,
            # pick_ik yalnızca arm grubunu bekler.
            if cur_js is not None:
                seed = JS()
                seed.name = []
                seed.position = []
                by_name = dict(zip(cur_js.name, cur_js.position))
                for name in joint_names:
                    seed.name.append(name)
                    seed.position.append(by_name.get(name, 0.0))
            else:
                seed = JS()
                seed.name = joint_names
                seed.position = [j1_from_target, 0.5, -0.5, 0.0, 1.0, 0.0]
        elif seed_index == 1:
            # Deneme 1: Hedef yönüne göre J1, doğal ileri-uzanış.
            # J2>0 = ileri omuz, J3 moderate = dirsek flip yok.
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 0.5, -0.5, 0.0, 1.0, 0.0]
        elif seed_index == 2:
            # Deneme 2: Daha fazla öne eğim
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 0.8, -0.8, 0.0, 1.2, 0.0]
        elif seed_index == 3:
            # Deneme 3: Agresif öne eğim
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 1.0, -1.0, 0.0, 1.5, 0.0]
        elif seed_index == 4:
            # Deneme 4: Hafif öne eğim, farklı J4/J6
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 0.6, -0.6, 0.5, 1.0, 0.3]
        elif seed_index == 5:
            # Deneme 5: Daha az J1 bağımlı, j2 pozitif büyük
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 1.2, -0.5, 0.0, 1.2, 0.0]
        elif seed_index == 6:
            # Deneme 6: j2 çok hafif, j5 pozitif
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 0.3, -0.3, 0.0, 0.8, 0.0]
        elif seed_index == 7:
            # Deneme 7: hafif öne eğim (eski agresif dal kaldırıldı — PTP detour)
            seed = JS()
            seed.name = joint_names
            seed.position = [j1_from_target, 0.45, -0.45, 0.0, 0.9, 0.0]
        elif seed_index == 8:
            # Deneme 8: J1 +2.0 offset — geriye sarım konfigürasyonu
            # (bu arm geometrisi için tek geçerli gripper-down IK dalı)
            seed = JS()
            seed.name = joint_names
            seed.position = [_clamp_joint(0, j1_from_target + 2.0), 0.6, -0.5, 0.0, 1.5, 0.0]
        elif seed_index == 9:
            # Deneme 9: J1 +1.5 offset — alternatif sarım
            seed = JS()
            seed.name = joint_names
            seed.position = [_clamp_joint(0, j1_from_target + 1.5), 0.7, -0.6, 0.0, 1.2, 0.0]
        elif seed_index == 10:
            # Deneme 10: J1 +2.0 + farklı J5/J6
            seed = JS()
            seed.name = joint_names
            seed.position = [_clamp_joint(0, j1_from_target + 2.0), 0.5, -0.4, -0.4, 1.5, -1.9]
        else:
            # Son deneme: J1 +1.8 orta offset
            seed = JS()
            seed.name = joint_names
            seed.position = [_clamp_joint(0, j1_from_target + 1.8), 0.6, -0.5, 0.0, 1.4, 0.0]

        req = self._make_ik_request(pose, seed_js=seed)
        # region agent log
        self._agent_debug_log(
            'H1,H2,H3',
            'arm_controller.py:_try_ik',
            'calling compute_ik',
            {
                'seed_index': seed_index,
                'pose': self._pose_snapshot(pose),
                'seed_joint_state': self._joint_snapshot(seed),
                'avoid_collisions': bool(req.ik_request.avoid_collisions),
                'timeout_ns': int(req.ik_request.timeout.nanosec),
            },
        )
        # endregion
        future = self._ik_client.call_async(req)
        future.add_done_callback(self._on_ik_result)

    def _on_ik_result(self, future):
        # Guard: future.add_done_callback bypasses callback groups in MultiThreadedExecutor.
        # Multiple IK futures can resolve concurrently — only the first should proceed.
        if self._state != ArmState.PLANNING:
            return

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
            # region agent log
            self._agent_debug_log(
                'H2,H3',
                'arm_controller.py:_on_ik_result',
                'compute_ik returned solution',
                {
                    'retry_count': self._ik_retry_count,
                    'solution_positions': [round(float(p), 4) for p in positions],
                    'solution_joint_names': list(res.solution.joint_state.name),
                },
            )
            # endregion
            limit_violated = False
            for i, (pos, (lo, hi)) in enumerate(zip(positions, self._ARM_JOINT_LIMITS)):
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

            # Kobra check: Joint_3 > ±2.5 rad (~143°) öz-çarpışma konfigürasyonu
            j3 = positions[2]
            if abs(j3) > 2.5:
                self.get_logger().warning(
                    f'Kobra pozisyonu reddedildi (Joint_3={j3:.3f} rad), farkli seed deneniyor...'
                )
                self._ik_retry_count += 1
                if self._ik_retry_count <= self._ik_max_retries:
                    self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                else:
                    self.get_logger().error('Kobra: max retries exceeded.')
                    self._state = ArmState.ABORTED
                    self._publish_status(ArmState.ABORTED)
                return

            branch_cost = self._ik_branch_cost(positions)
            if branch_cost < self._ik_best_cost:
                self._ik_best_cost = branch_cost
                self._ik_best_positions = list(positions)

            if (
                branch_cost > self._IK_BRANCH_COST_THRESHOLD
                and self._ik_retry_count < self._ik_max_retries
            ):
                self.get_logger().info(
                    f'IK dal maliyeti yuksek ({branch_cost:.2f}), '
                    f'alternatif seed deneniyor ({self._ik_retry_count + 1}/'
                    f'{self._ik_max_retries})...'
                )
                self._ik_retry_count += 1
                self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                return

            execute_positions = self._ik_best_positions or positions
            if execute_positions is not positions:
                self.get_logger().info(
                    f'En iyi IK dal secildi (maliyet={self._ik_best_cost:.2f}): '
                    f'{[round(p, 3) for p in execute_positions]}'
                )

            # Atomic PLANNING→EXECUTING transition under lock.
            # future.add_done_callback bypasses callback groups, so concurrent
            # futures can race past the guard check at the top of this method.
            # The lock ensures exactly one callback sends a goal to MoveIt.
            with self._ik_execute_lock:
                if self._state != ArmState.PLANNING:
                    return
                self._state = ArmState.EXECUTING
            self._validate_and_execute(execute_positions)
        else:
            # region agent log
            self._agent_debug_log(
                'H1,H2,H3',
                'arm_controller.py:_on_ik_result',
                'compute_ik failed',
                {
                    'retry_count': self._ik_retry_count,
                    'error_code': int(res.error_code.val),
                    'target_pose': self._pose_snapshot(self._ik_target_pose) if self._ik_target_pose is not None else None,
                },
            )
            # endregion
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
        if self._planning_pipeline in ('ompl', 'pilz_industrial_motion_planner'):
            self.get_logger().debug(
                f'Skipping local joint interpolation precheck for {self._planning_pipeline}; '
                'MoveIt will plan and validate the collision-free path.'
            )
            return True

        with self._js_lock:
            if self._current_joint_state is None:
                self.get_logger().warning('No current joint state, skipping collision check')
                return True
            current_positions = list(self._current_joint_state.position[:6])

        clamped_target = []
        for pos, (lower, upper) in zip(target_positions, self._ARM_JOINT_LIMITS):
            clamped_target.append(max(lower, min(upper, pos)))

        trajectory = self._trajectory_planner.plan_minimum_jerk(
            current_positions, clamped_target, duration=2.0, num_points=50
        )

        has_collision, idx, msg = self._collision_checker.check_trajectory_collision(trajectory)
        if has_collision:
            self.get_logger().warning(f'Collision detected at waypoint {idx}: {msg}')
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
                tolerance = self.get_parameter('ik_fk_tolerance_m').value
                # region agent log
                self._agent_debug_log(
                    'H3',
                    'arm_controller.py:_validate_and_execute',
                    'FK validation for IK solution',
                    {
                        'positions': [round(float(p), 4) for p in positions],
                        'fk_position': {
                            'x': round(float(fk_pose.position.x), 4),
                            'y': round(float(fk_pose.position.y), 4),
                            'z': round(float(fk_pose.position.z), 4),
                        },
                        'target_position': {
                            'x': round(float(target_pose.x), 4),
                            'y': round(float(target_pose.y), 4),
                            'z': round(float(target_pose.z), 4),
                        },
                        'error': round(float(error), 5),
                        'tolerance': round(float(tolerance), 5),
                    },
                )
                # endregion
                if error > tolerance:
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
        # Clear stale IK state so _result_callback doesn't retry a previous pose
        self._ik_target_pose = None
        self._reset_ik_search()

        if name in ('home', 'home_with_box'):
            self._state = ArmState.PLANNING
            self._publish_status(ArmState.PLANNING)
            joint_names = self.get_parameter('arm_joints').value
            positions = [1.5708] + [0.0] * (len(joint_names) - 1)

            if name == 'home_with_box':
                # Pilz PTP with low velocity: arm is always near hover after grasp lift
                self._planning_pipeline = 'pilz_industrial_motion_planner'
                self._planner_type = 'PTP'
                self.get_logger().info('Moving to HOME with box (low velocity) via Pilz PTP...')
                self._send_joint_goal(positions, velocity_override=0.15, acceleration_override=0.10)
            else:
                # OMPL for plain home: more robust from arbitrary post-pipeline configs
                self._planning_pipeline = 'ompl'
                self._planner_type = 'RRTConnect'
                self.get_logger().info('Moving to HOME via OMPL RRTConnect...')
                self._send_joint_goal(positions)
        else:
            self.get_logger().error(f'Unknown named target: {name}')

    def _build_workspace_bounds(self, goal):
        """Workspace sınırlarını MoveGroup goal'una ekle."""
        goal.request.workspace_parameters.header.frame_id = 'base_link'
        goal.request.workspace_parameters.min_corner.x = -1.5
        goal.request.workspace_parameters.min_corner.y = -1.5
        goal.request.workspace_parameters.min_corner.z = -0.5
        goal.request.workspace_parameters.max_corner.x = 1.5
        goal.request.workspace_parameters.max_corner.y = 1.5
        goal.request.workspace_parameters.max_corner.z = 1.5

    def _build_base_goal(self, num_attempts: int = 10) -> MoveGroup.Goal:
        """Ortak MoveGroup.Goal alanlarını doldur."""
        goal = MoveGroup.Goal()
        goal.request.group_name = self.get_parameter('planning_group').value
        goal.request.allowed_planning_time = self.get_parameter('planning_time').value
        goal.request.max_velocity_scaling_factor = self.get_parameter('velocity_scaling').value
        goal.request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scaling').value
        goal.request.num_planning_attempts = num_attempts
        goal.request.pipeline_id = self._planning_pipeline
        goal.request.planner_id = self._planner_type
        with self._js_lock:
            if self._current_joint_state is not None:
                goal.request.start_state.joint_state = self._current_joint_state
        self._build_workspace_bounds(goal)
        return goal

    def _send_cartesian_goal(self, pose: PoseStamped, include_orientation: bool = True):
        """Pilz LIN için pose goal (PositionConstraint + OrientationConstraint) gönder.

        Pilz LIN is a Cartesian planner — it requires a pose goal, not joint constraints.
        Sending joint constraints to LIN returns error -31 (NO_IK_SOLUTION).
        """
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('move_action server not available!')
            self._state = ArmState.ERROR
            self._publish_status(ArmState.ERROR)
            return

        goal = self._build_base_goal(num_attempts=3)

        # Position constraint — 5mm sphere tolerance around target
        pc = PositionConstraint()
        pc.header = pose.header
        pc.link_name = 'tcp'
        pc.target_point_offset.x = 0.0
        pc.target_point_offset.y = 0.0
        pc.target_point_offset.z = 0.0
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]
        primitive_pose = GeoPose()
        primitive_pose.position = pose.pose.position
        primitive_pose.orientation.w = 1.0
        bv = BoundingVolume()
        bv.primitives.append(sphere)
        bv.primitive_poses.append(primitive_pose)
        pc.constraint_region = bv
        pc.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pc)
        orientation_tolerance = None
        if include_orientation:
            # Orientation constraint
            oc = OrientationConstraint()
            oc.header = pose.header
            oc.link_name = 'tcp'
            oc.orientation = pose.pose.orientation
            oc.absolute_x_axis_tolerance = 0.05
            oc.absolute_y_axis_tolerance = 0.05
            oc.absolute_z_axis_tolerance = 0.05
            oc.weight = 1.0
            constraints.orientation_constraints.append(oc)
            orientation_tolerance = {
                'x': float(oc.absolute_x_axis_tolerance),
                'y': float(oc.absolute_y_axis_tolerance),
                'z': float(oc.absolute_z_axis_tolerance),
            }
        goal.request.goal_constraints.append(constraints)

        # region agent log
        self._agent_debug_log(
            'H3,H4,H5',
            'arm_controller.py:_send_cartesian_goal',
            'sending pose goal constraints',
            {
                'planning_pipeline': self._planning_pipeline,
                'planner_type': self._planner_type,
                'allowed_planning_time': float(goal.request.allowed_planning_time),
                'num_attempts': int(goal.request.num_planning_attempts),
                'position_tolerance_radius': 0.005,
                'include_orientation': bool(include_orientation),
                'orientation_tolerance_rad': orientation_tolerance,
                'pose': self._pose_snapshot(pose),
            },
        )
        # endregion

        self._move_start_time = self.get_clock().now().nanoseconds / 1e9
        self._action_client.send_goal_async(goal).add_done_callback(self._goal_response)

    def _send_joint_goal(self, positions, velocity_override=None, acceleration_override=None):
        """PTP / OMPL için joint constraint goal gönder.

        Args:
            positions: Joint hedef pozisyonları.
            velocity_override: Opsiyonel hız ölçekleme (0-1). None ise parametre değeri kullanılır.
            acceleration_override: Opsiyonel ivme ölçekleme (0-1). None ise parametre değeri kullanılır.
        """
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('move_action server not available!')
            self._state = ArmState.ERROR
            self._publish_status(ArmState.ERROR)
            return

        goal = self._build_base_goal(num_attempts=10)

        # Override velocity/acceleration if requested (e.g. home_with_box)
        if velocity_override is not None:
            goal.request.max_velocity_scaling_factor = float(velocity_override)
        if acceleration_override is not None:
            goal.request.max_acceleration_scaling_factor = float(acceleration_override)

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
        try:
            handle = future.result()
        except Exception as e:
            self.get_logger().error(f'Goal response exception: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return
        if not handle.accepted:
            self.get_logger().error('Goal rejected by move_group!')
            self._state = ArmState.REJECTED
            self._publish_status(ArmState.REJECTED)
            return

        self.get_logger().info('Goal accepted, executing...')
        self._state = ArmState.EXECUTING
        self._publish_status(ArmState.EXECUTING)
        handle.get_result_async().add_done_callback(self._result_callback)

    def _result_callback(self, future):
        try:
            res = future.result()
        except Exception as e:
            self.get_logger().error(f'Result callback exception: {e}')
            self._state = ArmState.ABORTED
            self._publish_status(ArmState.ABORTED)
            return
        # region agent log
        self._agent_debug_log(
            'H2,H4,H5',
            'arm_controller.py:_result_callback',
            'MoveGroup action result',
            {
                'status': int(res.status),
                'error_code': int(res.result.error_code.val),
                'planner_type': self._planner_type,
                'planning_pipeline': self._planning_pipeline,
                'ik_target_pose': self._pose_snapshot(self._ik_target_pose) if self._ik_target_pose is not None else None,
            },
        )
        # endregion
        error_code_val = res.result.error_code.val
        if res.status == 4 and error_code_val == 1:  # ACTION_SUCCEEDED + MOVEIT_SUCCESS
            self.get_logger().info('Hareket TAMAMLANDI!')
            self._state = ArmState.SUCCEEDED
        else:
            self.get_logger().error(
                f'Hareket basarisiz, status={res.status}, '
                f'error_code={error_code_val}'
            )
            if (
                self._ik_target_pose is not None
                and self._planner_type != 'LIN'
                and self._ik_retry_count < self._ik_max_retries
            ):
                self._ik_retry_count += 1
                self.get_logger().warning(
                    f'MoveIt rejected this IK branch; trying seed '
                    f'{self._ik_retry_count}/{self._ik_max_retries}...'
                )
                self._state = ArmState.PLANNING
                self._publish_status(ArmState.PLANNING)
                self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
                return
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
