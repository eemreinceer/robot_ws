import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'ai_arm_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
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
        ],
    },
)