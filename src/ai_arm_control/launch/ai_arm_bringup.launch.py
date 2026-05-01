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
            '/gripper/attach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/gripper/detach@std_msgs/msg/Empty]gz.msgs.Empty',
        ],
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # ---- Kamera Statik TF ----
    # ai_camera.sdf: <pose>1.0 0.0 1.0 0 0.8 3.1415</pose>
    # world → camera_link static transform yayınla
    # static_transform_publisher: x y z yaw pitch roll parent child
    camera_static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_static_tf',
        arguments=[
            '--x', '1.0', '--y', '0.0', '--z', '1.0',
            '--roll', '0.0', '--pitch', '0.8', '--yaw', '3.1415',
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

    # ---- Coordinator Node ----
    coordinator_node = Node(
        package='ai_arm_control',
        executable='coordinator_node',
        name='coordinator_node',
        output='screen',
        parameters=[params_file],
    )

    return LaunchDescription(
        declared_arguments + [
            LogInfo(msg='🚀 AI Arm Control sistemi başlatılıyor...'),
            camera_bridge,
            camera_static_tf,
            vision_node,
            arm_controller_node,
            coordinator_node,
            LogInfo(msg='✅ Tüm node\'lar başlatıldı.'),
        ]
    )
