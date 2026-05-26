# Red Box Grasp Validation Report

## Scenario

Validated scenario: Gazebo spawns `true_red_box`, the robot detects it, moves to a hover pose, approaches the box, closes the gripper, and lifts while holding the object. Placement is intentionally skipped in runtime config because this project phase requires proof of grasp and lift.

## Mathematical Proof

- Box size: `0.050 x 0.050 x 0.050 m`.
- Open span: `0.050 + 0.005 = 0.055 m`, joint angle `-0.146942 rad`.
- Grasp span: `0.050 - 0.002 = 0.048 m`, joint angle `-0.050489 rad`.
- STL/URDF measured contact offset from `Link_6`: `0.132403 m`.
- Grasp target: `ground_z + height/2 + tip_offset = 0.025 + 0.025 + 0.132403 = 0.182403 m`.
- Hover/lift target: `0.182403 + 0.200 = 0.382403 m`.

These values are verified by `ai_arm_control.grasp_validation` and `test_red_box_grasp_validation.py`.

## Live Simulation Evidence

Representative spawn: `./spawn_box.sh 0.225 0.0 0.05`.

Observed in the successful run:

- `Box at (0.225, 0.000, 0.050) size(0.050x0.050x0.050)`.
- `Approach -> hover at z=0.382, gripper span=0.055m`.
- `Planner set: pipeline=ompl, planner=RRTConnectkConfigDefault` for descent after unsafe LIN branches were rejected.
- `Grasping object with 5 steps, target angle=-0.050rad`.
- `Adaptive close: span=0.048m -> angle=-0.050rad`.
- `Lifting to z=0.382`.
- `Completed trajectory execution with status SUCCEEDED`.
- `Lift completed. Holding object; scenario complete.`

## Important Fixes

- `gripper_tip_offset` changed from `0.030` to `0.132`, based on URDF/STL contact geometry.
- Open span and grasp span are now separate: open uses clearance, grasp uses compression.
- Planner and gripper command publications now wait briefly after their dependent values to avoid topic race conditions.
- Descent uses OMPL joint-space planning instead of forcing LIN through collision-prone Cartesian branches.
- MoveIt branch failures now retry the next IK seed instead of aborting on the first invalid branch.
- Runtime stops after lift in `COMPLETED` state to prevent re-triggering on the same box.

## Test Results

- `python3 -m pytest ...`: 47 passed.
- `colcon build --packages-select ai_arm_control my_robot_description`: passed.
- `urdf-validator`: structural checks passed for URDF/SRDF, with only manual ACM caveats noted for gripper-related disable pairs.
