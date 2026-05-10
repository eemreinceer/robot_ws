# CMake generated Testfile for 
# Source directory: /home/pipe/projects/robot_ws/src/my_robot_description
# Build directory: /home/pipe/projects/robot_ws/build/my_robot_description
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test_urdf_kinematics "/usr/bin/python3" "-u" "/opt/ros/jazzy/share/ament_cmake_test/cmake/run_test.py" "/home/pipe/projects/robot_ws/build/my_robot_description/test_results/my_robot_description/test_urdf_kinematics.gtest.xml" "--package-name" "my_robot_description" "--output-file" "/home/pipe/projects/robot_ws/build/my_robot_description/ament_cmake_gtest/test_urdf_kinematics.txt" "--command" "/home/pipe/projects/robot_ws/build/my_robot_description/test_urdf_kinematics" "--gtest_output=xml:/home/pipe/projects/robot_ws/build/my_robot_description/test_results/my_robot_description/test_urdf_kinematics.gtest.xml")
set_tests_properties(test_urdf_kinematics PROPERTIES  LABELS "gtest" REQUIRED_FILES "/home/pipe/projects/robot_ws/build/my_robot_description/test_urdf_kinematics" TIMEOUT "60" WORKING_DIRECTORY "/home/pipe/projects/robot_ws/build/my_robot_description" _BACKTRACE_TRIPLES "/opt/ros/jazzy/share/ament_cmake_test/cmake/ament_add_test.cmake;125;add_test;/opt/ros/jazzy/share/ament_cmake_gtest/cmake/ament_add_gtest_test.cmake;95;ament_add_test;/opt/ros/jazzy/share/ament_cmake_gtest/cmake/ament_add_gtest.cmake;93;ament_add_gtest_test;/home/pipe/projects/robot_ws/src/my_robot_description/CMakeLists.txt;14;ament_add_gtest;/home/pipe/projects/robot_ws/src/my_robot_description/CMakeLists.txt;0;")
subdirs("gtest")
