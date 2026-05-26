import atexit
import os
import subprocess
import tempfile
import yaml
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
    DeclareLaunchArgument,
)
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro
from ament_index_python.packages import get_package_share_directory


def load_yaml(package_name, file_path):
    """Load a YAML file from a package share directory."""
    full_path = os.path.join(get_package_share_directory(package_name), file_path)
    with open(full_path, 'r') as f:
        return yaml.safe_load(f)


def generate_launch_description():
    # Package directories
    robot_pkg_dir = get_package_share_directory('my_robot_description')
    ai_arm_pkg_dir = get_package_share_directory('ai_arm_control')

    # Environment Variables
    set_qt_platform = SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb')
    set_gz_resource_path = SetEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.path.join(robot_pkg_dir, '..')
    )

    # Paths
    xacro_file = os.path.join(robot_pkg_dir, "urdf", "my_robot.urdf.xacro")
    srdf_path = os.path.join(robot_pkg_dir, "config", "my_robot.srdf")
    world_sdf_template = os.path.join(robot_pkg_dir, "worlds", "ai_world.sdf")
    ai_camera_sdf = os.path.join(robot_pkg_dir, "worlds", "ai_camera.sdf")
    # Use ai_arm_control path to avoid CM 4.44.0 node_options bug: the my_robot_description
    # path contains "robot_description" which triggers the CM to skip the --params-file
    # yaml value in determine_controller_node_options, leaving --params-file stranded.
    controllers_yaml = os.path.join(ai_arm_pkg_dir, "config", "ros2_controllers.yaml")

    # Resolve {AI_CAMERA_URI} placeholder in the world SDF so the camera include
    # works without hardcoded paths. Write the result to a temp file.
    with open(world_sdf_template, 'r') as f:
        world_sdf_content = f.read().replace('{AI_CAMERA_URI}', f'file://{ai_camera_sdf}')
    _world_tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False)
    _world_tmp.write(world_sdf_content)
    _world_tmp.close()
    world_sdf = _world_tmp.name
    atexit.register(lambda p=world_sdf: os.path.exists(p) and os.unlink(p))

    # Robot description from xacro — pass the controllers yaml path as a xacro
    # arg because $(find ...) substitution does not work in xacro CLI on Jazzy
    # (it silently expands to empty), so we resolve the path here and inject it.
    doc = xacro.process_file(xacro_file, mappings={
        'controllers_yaml': controllers_yaml,
        'use_sim': 'true',
    })
    robot_description_xml = doc.toxml()

    # Convert URDF to SDF via gz sdf -p so the gz_ros2_control plugin's
    # <parameters> child element survives with its text content intact.
    # When Gazebo spawns from a URDF string (via -topic), the internal
    # URDF->SDF conversion on Jazzy/Harmonic produces a <parameters> element
    # with empty text content (the path is lost). Spawning from native SDF
    # avoids this conversion step and preserves the text content correctly.
    _urdf_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False)
    _urdf_tmp.write(robot_description_xml)
    _urdf_tmp.close()
    try:
        _sdf_result = subprocess.run(
            ["gz", "sdf", "-p", _urdf_tmp.name],
            capture_output=True, text=True,
        )
        if _sdf_result.returncode != 0:
            raise RuntimeError(f"gz sdf -p failed: {_sdf_result.stderr}")
        _sdf_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".sdf", delete=False)
        _sdf_tmp.write(_sdf_result.stdout)
        _sdf_tmp.close()
        robot_sdf_path = _sdf_tmp.name
    finally:
        os.unlink(_urdf_tmp.name)
    # SDF temp is consumed by gz sim spawn; clean up on launch exit.
    atexit.register(lambda p=robot_sdf_path: os.path.exists(p) and os.unlink(p))



    # Read SRDF content
    with open(srdf_path, 'r') as f:
        robot_description_semantic = f.read()

    # Load MoveIt YAML configs manually to avoid MoveItConfigsBuilder issues
    kinematics_yaml = load_yaml("my_robot_description", "config/kinematics.yaml")
    pilz_planning_yaml = load_yaml("my_robot_description", "config/pilz_planning.yaml")
    ompl_planning_yaml = load_yaml("my_robot_description", "config/ompl_planning.yaml")
    joint_limits_yaml = load_yaml("my_robot_description", "config/joint_limits.yaml")
    moveit_controllers_yaml = load_yaml("my_robot_description", "config/moveit_controllers.yaml")
    cartesian_limits_yaml = load_yaml("my_robot_description", "config/pilz_cartesian_limits.yaml")

    # Merge joint_limits + cartesian_limits into robot_description_planning
    # Pilz requires cartesian_limits under robot_description_planning namespace
    robot_description_planning = {}
    robot_description_planning.update(joint_limits_yaml)
    robot_description_planning.update(cartesian_limits_yaml)

    # Build MoveIt parameters dict — Pilz + OMPL pipelines
    moveit_params = {
        'robot_description': robot_description_xml,
        'robot_description_semantic': robot_description_semantic,
        'robot_description_kinematics': kinematics_yaml,
        'robot_description_planning': robot_description_planning,
        'planning_pipelines': ['pilz_industrial_motion_planner', 'ompl'],
        'default_planning_pipeline': 'pilz_industrial_motion_planner',
        'pilz_industrial_motion_planner': pilz_planning_yaml,
        'ompl': ompl_planning_yaml,
        'use_sim_time': True,
    }
    # Merge in moveit controller manager settings
    moveit_params.update(moveit_controllers_yaml)

    # Planning scene monitor params
    planning_scene_monitor_params = {
        'publish_planning_scene': True,
        'publish_geometry_updates': True,
        'publish_state_updates': True,
        'publish_transforms_updates': True,
        'publish_robot_description': True,
        'publish_robot_description_semantic': True,
    }

    # Gazebo Sim
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ]),
        launch_arguments={'gz_args': f'-r -v 3 {world_sdf}'}.items(),
    )

    # Spawn Robot from native SDF (converted from URDF via gz sdf -p above).
    # RSP still uses robot_description_xml (URDF) for /tf, /joint_states display.
    # Gazebo gets native SDF so <plugin><parameters> text content is preserved.
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'my_robot', '-file', robot_sdf_path],
        output='screen',
    )

    # Controller Spawners: pass controllers_yaml via --param-file.
    # IMPORTANT: controllers_yaml must point to ai_arm_control (not my_robot_description) to
    # avoid CM 4.44.0 determine_controller_node_options() bug where any --params-file whose
    # path contains 'robot_description' gets its VALUE stripped but the FLAG is kept, causing
    # a stranded --params-file that consumes -p (use_sim_time arg) as its file path.
    # --switch-timeout 15 suppresses a false-negative "Failed to activate" log
    # the spawner emits when sim-time jumps at startup race the switch service.
    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--param-file', controllers_yaml,
                   '--switch-timeout', '15'],
        output='screen',
    )

    arm_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller', '--param-file', controllers_yaml,
                   '--switch-timeout', '15'],
        output='screen',
    )

    gripper_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller', '--param-file', controllers_yaml,
                   '--switch-timeout', '15'],
        output='screen',
    )

    # Move Group
    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[
            moveit_params,
            planning_scene_monitor_params,
        ],
    )

    # Bridge - Gazebodan ROSa joint stateleri
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/overhead_camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/empty/pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # Robot State Publisher — subscribes to /joint_states (default) which
    # gz_ros2_control's joint_state_broadcaster publishes natively over rclcpp.
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {'robot_description': robot_description_xml},
            {'use_sim_time': True},
        ],
    )

    # Planning Scene Manager — ground plane collision object
    planning_scene_manager = Node(
        package='ai_arm_control', executable='planning_scene_manager',
        parameters=[{'use_sim_time': True, 'ground_plane_z': 0.0}], output='screen',
    )

    # AI Nodes — params_file launch argümanı ile override edilebilir
    # (default: paket içindeki ai_arm_params.yaml).
    default_params_file = os.path.join(ai_arm_pkg_dir, 'config', 'ai_arm_params.yaml')
    params_file = LaunchConfiguration('params_file')
    vision_node = Node(
        package='ai_arm_control', executable='vision_node',
        parameters=[params_file, {'use_sim_time': True}], output='screen',
    )
    arm_controller_node = Node(
        package='ai_arm_control', executable='arm_controller',
        parameters=[params_file, {'use_sim_time': True}], output='screen',
    )
    coordinator_node = Node(
        package='ai_arm_control', executable='coordinator_node',
        parameters=[params_file, {'use_sim_time': True}], output='screen',
        condition=UnlessCondition(LaunchConfiguration('use_bt')),
    )

    use_sim_time_param = {'use_sim_time': True}
    use_bt_condition = IfCondition(LaunchConfiguration('use_bt'))

    bt_executor_node = Node(
        package='ai_arm_bt',
        executable='bt_executor',
        name='bt_executor',
        output='screen',
        parameters=[{'use_sim_time': True}],
        condition=use_bt_condition,
    )
    move_to_pose_server_node = Node(
        package='ai_arm_control',
        executable='move_to_pose_server',
        name='move_to_pose_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )
    move_cartesian_relative_server_node = Node(
        package='ai_arm_control',
        executable='move_cartesian_relative_server',
        name='move_cartesian_relative_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )
    move_to_named_target_server_node = Node(
        package='ai_arm_control',
        executable='move_to_named_target_server',
        name='move_to_named_target_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )
    set_gripper_span_server_node = Node(
        package='ai_arm_control',
        executable='set_gripper_span_server',
        name='set_gripper_span_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )
    attach_object_server_node = Node(
        package='ai_arm_control',
        executable='attach_object_server',
        name='attach_object_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )
    detach_object_server_node = Node(
        package='ai_arm_control',
        executable='detach_object_server',
        name='detach_object_server',
        output='screen',
        parameters=[params_file, use_sim_time_param],
        condition=use_bt_condition,
    )

    # RViz - with MoveIt parameters so it can show robot model and planning
    rviz_config_file = os.path.join(robot_pkg_dir, "rviz", "my_robot.rviz")
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[
            moveit_params,
        ],
    )

    use_bt_arg = DeclareLaunchArgument(
        'use_bt',
        default_value='false',
        description='Behavior Tree executorunu coordinator yerine baslat'
    )

    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=default_params_file,
        description='Parametre dosyasi yolu (vision, arm_controller, coordinator vs.)'
    )

    return LaunchDescription([
        set_qt_platform, set_gz_resource_path,
        use_bt_arg,
        params_file_arg,
        robot_state_publisher, gazebo, spawn_robot, bridge, #rviz_node,
        
        # After spawn: pre-load CM params (controller types) immediately,
        # then start JSB spawner after 8s (gives CM time to init hardware).
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=spawn_robot,
                on_exit=[
                    TimerAction(
                        period=8.0,
                        actions=[joint_state_broadcaster_spawner],
                    ),
                ],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=joint_state_broadcaster_spawner,
                on_exit=[
                    TimerAction(
                        period=5.0,
                        actions=[arm_controller_spawner, gripper_controller_spawner],
                    )
                ],
            )
        ),
        
        # AI node'lari controller'lar hazir olduktan sonra
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=arm_controller_spawner,
                on_exit=[
                    move_group_node,
                    planning_scene_manager,
                    vision_node,
                    arm_controller_node,
                    coordinator_node,
                    bt_executor_node,
                    move_to_pose_server_node,
                    move_cartesian_relative_server_node,
                    move_to_named_target_server_node,
                    set_gripper_span_server_node,
                    attach_object_server_node,
                    detach_object_server_node,
                ],
            )
        ),
    ])
