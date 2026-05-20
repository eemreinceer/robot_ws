import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'ai_arm_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch dosyaları
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        # Config dosyaları
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pipe',
    maintainer_email='pipe@todo.todo',
    description='AI destekli UR robot kol kontrol paketi - Gazebo simülasyonu ile kamera tabanlı nesne tespiti ve pick-place',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_controller = ai_arm_control.arm_controller:main',
            'vision_node = ai_arm_control.vision_node:main',
            'coordinator_node = ai_arm_control.coordinator_node:main',
            'planning_scene_manager = ai_arm_control.planning_scene_manager:main',
            'position_error_node = ai_arm_control.position_error_node:main',
            'red_box_grasp_validation = ai_arm_control.grasp_validation:main',
            'move_to_pose_server = ai_arm_control.actions.move_to_pose_server:main',
            'move_cartesian_relative_server = ai_arm_control.actions.move_cartesian_relative_server:main',
            'move_to_named_target_server = ai_arm_control.actions.move_to_named_target_server:main',
            'set_gripper_span_server = ai_arm_control.actions.set_gripper_span_server:main',
            'attach_object_server = ai_arm_control.actions.attach_object_server:main',
            'detach_object_server = ai_arm_control.actions.detach_object_server:main',
        ],
    },
)