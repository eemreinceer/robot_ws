cmake_minimum_required(VERSION 3.8)
project(my_robot_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY meshes urdf launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
