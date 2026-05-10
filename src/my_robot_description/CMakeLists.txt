cmake_minimum_required(VERSION 3.8)
project(my_robot_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY meshes urdf launch config rviz worlds
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(urdf REQUIRED)

  ament_add_gtest(test_urdf_kinematics test/test_urdf_kinematics.cpp)
  target_link_libraries(test_urdf_kinematics urdf::urdf)
  target_compile_definitions(test_urdf_kinematics PRIVATE
    TEST_URDF_FILE="${CMAKE_CURRENT_SOURCE_DIR}/urdf/my_robot.urdf"
  )
endif()

ament_package()
