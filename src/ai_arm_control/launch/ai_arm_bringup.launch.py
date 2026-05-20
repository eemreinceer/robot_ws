"""
AI Arm Control — Ana Launch Dosyası
====================================
Tüm AI arm control node'larını ve gerekli bridge'leri başlatır.

Kullanım:
  ros2 launch ai_arm_control ai_arm_bringup.launch.py

Not: Bu launch dosyası, simülasyonun (gazebo_sim.launch.py)
     zaten çalıştığını varsayar.
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Paket yolları
    pkg_share = get_package_share_directory('ai_arm_control')
    params_file = os.path.join(pkg_share, 'config', 'ai_arm_params.yaml')

    # ---- Argümanlar ----
    declared_arguments = [
        DeclareLaunchArgument(
            'params_file',
            default_value=params_file,
            description='Parametre dosyası yolu'
        ),
        DeclareLaunchArgument(
            'launch_camera_bridge',
            default_value='true',
            description='Gazebo kamera bridge başlatılsın mı?'
        ),
        DeclareLaunchArgument(
            'use_bt',
            default_value='false',
            description='BT executor kullan (true=bt_executor, false=coordinator_node)'
        ),
    ]

    # ---- Gazebo Kamera → ROS2 Bridge ----
    # ai_camera.sdf'deki kamera sensöründen gelen görüntüyü
    # ROS2 /camera/image_raw topic'ine köprüler
    camera_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='camera_bridge',
        arguments=[
            '/overhead_camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
        ],
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # ---- Kamera Statik TF ----
    # ai_camera.sdf: <pose>0.5 0.0 1.0 3.14159 0 0</pose>
    # SDF pose order: x y z roll pitch yaw
    # static_transform_publisher args: x y z yaw pitch roll parent child
    camera_static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_static_tf',
        arguments=[
            '--x', '0.5', '--y', '0.0', '--z', '1.0',
            '--roll', '3.14159', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'world', '--child-frame-id', 'camera_link'
        ],
        parameters=[{'use_sim_time': True}],
        output='log',
    )

    # ---- Vision Node ----
    vision_node = Node(
        package='ai_arm_control',
        executable='vision_node',
        name='vision_node',
        output='screen',
        parameters=[params_file],
    )

    # ---- Arm Controller Node ----
    arm_controller_node = Node(
        package='ai_arm_control',
        executable='arm_controller',
        name='arm_controller_node',
        output='screen',
        parameters=[params_file],
    )

    # ---- Planning Scene Manager ----
    planning_scene_manager = Node(
        package='ai_arm_control',
        executable='planning_scene_manager',
        name='planning_scene_manager',
        output='screen',
        parameters=[{'use_sim_time': True, 'ground_plane_z': 0.0}],
    )

    # ---- Coordinator Node (legacy, devre disi use_bt:=true ile) ----
    coordinator_node = Node(
        package='ai_arm_control',
        executable='coordinator_node',
        name='coordinator_node',
        output='screen',
        parameters=[params_file],
        condition=UnlessCondition(LaunchConfiguration('use_bt')),
    )

    # ---- BT Executor (use_bt:=true ile aktif) ----
    bt_executor_node = Node(
        package='ai_arm_bt',
        executable='bt_executor',
        name='bt_executor',
        output='screen',
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('use_bt')),
    )

    # ---- Position Error Node ----
    position_error_node = Node(
        package='ai_arm_control',
        executable='position_error_node',
        name='position_error_node',
        output='screen',
        parameters=[params_file],
    )

    return LaunchDescription(
        declared_arguments + [
            LogInfo(msg='🚀 AI Arm Control v2 başlatılıyor...'),
            camera_bridge,
            camera_static_tf,
            planning_scene_manager,
            vision_node,
            arm_controller_node,
            coordinator_node,
            bt_executor_node,
            position_error_node,
            LogInfo(msg='✅ Tüm node\'lar başlatıldı.'),
        ]
    )
