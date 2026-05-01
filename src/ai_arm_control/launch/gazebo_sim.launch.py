import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    ExecuteProcess,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder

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
    urdf_path = os.path.join(robot_pkg_dir, "urdf", "my_robot.urdf.xacro")
    srdf_path = os.path.join(robot_pkg_dir, "config", "my_robot.srdf")
    
    # MoveIt Configuration
    moveit_config = (
        MoveItConfigsBuilder("my_robot", package_name="my_robot_description")
        .robot_description(file_path=urdf_path)
        .robot_description_semantic(file_path=srdf_path)
        .trajectory_execution(file_path=os.path.join(robot_pkg_dir, "config", "moveit_controllers.yaml"))
        .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
        .planning_scene_monitor(
            publish_robot_description=True,
            publish_robot_description_semantic=True,
            publish_planning_scene=True,
        )
        .to_moveit_configs()
    )

    # Robot State Publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='both',
        parameters=[moveit_config.robot_description, {'use_sim_time': True}],
    )

    # Gazebo Sim
    world_sdf = '/home/pipe/robot_ws/ai_world.sdf'
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ]),
        launch_arguments={'gz_args': f'-r -v 3 {world_sdf}'}.items(),
    )

    # Spawn Robot
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'my_robot', '-topic', 'robot_description', '-z', '0.0'],
        output='screen',
    )

    # Controllers
    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen',
    )

    arm_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller'],
        output='screen',
    )

    gripper_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller'],
        output='screen',
    )

    # Move Group
    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[moveit_config.to_dict(), {'use_sim_time': True}],
    )

    # Bridge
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

    # AI Nodes
    params_file = os.path.join(ai_arm_pkg_dir, 'config', 'ai_arm_params.yaml')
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
    )

    # RViz
    rviz_config_file = os.path.join(robot_pkg_dir, "rviz", "my_robot.rviz")
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([
        set_qt_platform, set_gz_resource_path,
        gazebo, robot_state_publisher, spawn_robot, bridge, rviz_node,
        
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=spawn_robot,
                on_exit=[joint_state_broadcaster_spawner],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=joint_state_broadcaster_spawner,
                on_exit=[arm_controller_spawner, gripper_controller_spawner],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=arm_controller_spawner,
                on_exit=[move_group_node, vision_node, arm_controller_node, coordinator_node],
            )
        ),
    ])
