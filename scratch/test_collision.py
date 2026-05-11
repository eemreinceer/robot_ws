import sys
import os
import numpy as np

# Add workspace to path
sys.path.append('/home/pipe/projects/robot_ws/src/ai_arm_control')

from ai_arm_control.collision_checker import CollisionChecker

cc = CollisionChecker()

# Failing goal state from logs
joint_goals = [-0.727, 0.616, 1.928, -0.163, 0.449, 0.06]

is_collision, reason = cc.check_collision(joint_goals)

print(f"Goal State Collision: {is_collision}")
print(f"Reason: {reason}")

# Test home state
home = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
is_collision_home, reason_home = cc.check_collision(home)
print(f"Home State Collision: {is_collision_home}")
print(f"Reason: {reason_home}")
