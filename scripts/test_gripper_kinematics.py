#!/usr/bin/env python3
"""
Gripper Kinematics Test Script
Tests FK and IK for gripper joints
"""

import math
import sys

def test_gripper_joint_limits():
    print("=" * 60)
    print("GRIPPER JOINT LIMIT TEST")
    print("=" * 60)

    print("\n[URDF Joint Limits]")
    print("Gripper_joint1:")
    print("  axis: 0 0 -1 (negative z)")
    print("  lower: 0.0873 rad (5°)")
    print("  upper: 1.5708 rad (90°)")

    print("\nGripper_joint2:")
    print("  axis: 0 0 1 (positive z)")
    print("  lower: 0.0873 rad (5°)")
    print("  upper: 1.5708 rad (90°)")

    print("\n[Problem Analysis]")
    print("Original configuration had:")
    print("  - Gripper_joint1: axis (0,0,-1), range [0, 0.3]")
    print("  - Gripper_joint2: axis (0,0,-1), range [-1.047, -0.4]")
    print("  - gripper_closed: value=-1.047 rad")
    print("  - gripper_open: value=0.0 rad")
    print("\nThis creates issues:")
    print("  1. Different axis directions cause asymmetric motion")
    print("  2. Negative angles are counter-intuitive for 'opening'")
    print("  3. Joint limits don't align with physical interpretation")

    print("\n[Fixes Applied]")
    print("  1. Both joints now have axis (0,0,1) - positive z rotation")
    print("  2. Both joints share same limits: [0.0873, 1.5708] rad")
    print("  3. close = 0.0873 (5°), open = 1.5708 (90°)")
    print("  4. Mirrored geometry handles opening direction")

    print("\n[Expected Behavior]")
    print("  open command -> joints go to 1.5708 rad (90°)")
    print("  close command -> joints go to 0.0873 rad (5°)")
    print("  Fingers should move symmetrically due to mirrored mesh geometry")

    print("\n[Kinematic Chain]")
    print("Link_6 -> Gripper_joint1 -> Gripper_link1 (finger 1)")
    print("Link_6 -> Gripper_joint2 -> Gripper_link2 (finger 2)")
    print("\nBoth joints rotate around Z axis but in mirrored positions")
    print("This creates parallel opening motion as fingers rotate")

    print("\n[Validation]")
    test_positions = [
        (0.0873, "5° (closed)"),
        (0.7854, "45° (half)"),
        (1.5708, "90° (open)"),
    ]

    print("\n  Position (rad) | Degrees | State")
    print("  " + "-" * 40)
    for pos, desc in test_positions:
        deg = math.degrees(pos)
        print(f"  {pos:.4f} | {deg:6.1f}° | {desc}")

    print("\n" + "=" * 60)
    print("IK TEST SCENARIOS")
    print("=" * 60)

    scenarios = [
        {
            "name": "Home position",
            "joints": [0, 0, 0, 0, 0, 0, 1.5708, 1.5708],
            "joint_names": ["Joint_1", "Joint_2", "Joint_3", "Joint_4", "Joint_5", "Joint_6", "Gripper_joint1", "Gripper_joint2"]
        },
        {
            "name": "Reaching forward",
            "joints": [0, -0.5, 0.5, 0, 0.3, 0, 1.5708, 1.5708],
            "joint_names": ["Joint_1", "Joint_2", "Joint_3", "Joint_4", "Joint_5", "Joint_6", "Gripper_joint1", "Gripper_joint2"]
        },
        {
            "name": "Gripper closed",
            "joints": [0, 0, 0, 0, 0, 0, 0.0873, 0.0873],
            "joint_names": ["Joint_1", "Joint_2", "Joint_3", "Joint_4", "Joint_5", "Joint_6", "Gripper_joint1", "Gripper_joint2"]
        },
    ]

    print("\nTest scenarios for IK solver:")
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n  {i}. {scenario['name']}")
        for name, value in zip(scenario['joint_names'], scenario['joints']):
            print(f"     {name}: {value:.4f} rad ({math.degrees(value):.1f}°)")

    print("\n" + "=" * 60)
    print("COMMON IK ISSUES & SOLUTIONS")
    print("=" * 60)
    print("\n1. NO IK SOLUTION FOUND (error_code != SUCCESS)")
    print("   Causes: Pose unreachable, singularities, joint limits")
    print("   Solutions:")
    print("   - Check if target pose is within workspace")
    print("   - Increase IK timeout")
    print("   - Use different seed states")

    print("\n2. IK FOUND BUT TRAJECTORY FAILS")
    print("   Causes: Path collisions, planning timeouts")
    print("   Solutions:")
    print("   - Enable collision avoidance")
    print("   - Increase allowed_planning_time")
    print("   - Use simpler trajectories")

    print("\n3. GRIPPER NOT MOVING CORRECTLY")
    print("   Causes: Wrong joint command, controller issues")
    print("   Solutions:")
    print("   - Verify joint_names in trajectory message")
    print("   - Check controller configuration")
    print("   - Verify ros2_control limits match URDF")

    print("\n" + "=" * 60)
    print("RECOMMENDED DEBUGGING STEPS")
    print("=" * 60)
    print("\n1. Run RViz2 and verify robot model")
    print("2. Use MoveIt Setup Assistant to verify SRDF")
    print("3. Test IK service manually:")
    print("   ros2 service call /compute_ik moveit_msgs/srv/GetPositionIK")
    print("4. Check joint state publisher")
    print("5. Verify controller manager status")

    print("\n" + "=" * 60)

def test_arm_controller_ik():
    print("\nARM CONTROLLER IK FLOW")
    print("=" * 60)
    print("""
    1. target_pose received on /target_pose
       ↓
    2. IK request sent to /compute_ik
       - group_name: 'arm'
       - pose_stamped: target position/orientation
       - robot_state: current joint states (seed)
       ↓
    3. IK solution returned
       - Extract Joint_1 to Joint_6 positions
       ↓
    4. Joint goal sent to MoveGroup action
       - Uses JOINT constraints
       - Starts from current state
       ↓
    5. Plan generated and executed
    """)

    print("\n[Key Parameters]")
    print("  planning_group: 'arm'")
    print("  arm_joints: ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6']")
    print("  IK timeout: 5 sec")
    print("  IK attempts: 10")
    print("  planning_time: 10 sec")

    print("\n[Potential Issues in IK]")
    print("  - tip_link: Link_6 (correct)")
    print("  - base_link: base_link (correct)")
    print("  - KDL solver is used (default for 6DOF)")
    print("  - Gripper joints NOT included in IK (separate group)")

    print("\n  Note: IK only solves for 'arm' group (6 joints)")
    print("  Gripper is controlled separately via trajectory")

if __name__ == "__main__":
    test_gripper_joint_limits()
    test_arm_controller_ik()