from launch import LaunchDescription
from launch_ros.actions import Node
import xacro
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory('my_robot_description')
    
    # URDF/XACRO
    xacro_file = os.path.join(pkg_share, 'urdf', 'my_robot.urdf.xacro')
    doc = xacro.process_file(xacro_file)
    robot_description = doc.toxml()
    
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
    )

    jsp = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(
            get_package_share_directory('my_robot_description'),
            'rviz', 'my_robot.rviz'
        ), '-f', 'base_link'],
    )

    return LaunchDescription([rsp, jsp, rviz])