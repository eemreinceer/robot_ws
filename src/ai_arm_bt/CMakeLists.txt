cmake_minimum_required(VERSION 3.8)
project(ai_arm_bt)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(behaviortree_ros2 REQUIRED)
find_package(ai_arm_actions REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)

add_executable(bt_executor src/bt_executor_main.cpp)

target_include_directories(bt_executor PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

target_compile_features(bt_executor PUBLIC cxx_std_17)

ament_target_dependencies(bt_executor
  rclcpp
  rclcpp_action
  behaviortree_cpp
  behaviortree_ros2
  ai_arm_actions
  geometry_msgs
  ament_index_cpp
)

install(TARGETS bt_executor
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY trees/
  DESTINATION share/${PROJECT_NAME}/trees)

install(DIRECTORY include/
  DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
