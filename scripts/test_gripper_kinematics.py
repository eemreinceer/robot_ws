#!/usr/bin/env python3
"""
Gripper kinematics diagnostic script.

Prints span ↔ angle lookup tables and validates the gripper FK geometry
for a set of representative arm configurations.

Usage (no ROS2 environment required):
    python3 scripts/test_gripper_kinematics.py
"""

import math
import sys
import os

# Allow running without installing the package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'install',
                                'ai_arm_control', 'lib', 'python3',
                                'dist-packages'))

from ai_arm_control.gripper_calculator import (
    span_to_joint_angle,
    joint_angle_to_span,
    _GRIPPER_SPAN_CLOSED,
    _GRIPPER_SPAN_OPEN,
    _THETA_CLOSED,
    _THETA_OPEN,
)


# ──────────────────────────────────────────────────────────────────────────────
# URDF reference data
# ──────────────────────────────────────────────────────────────────────────────

URDF_GRIPPER_JOINTS = {
    'Gripper_joint1': {
        'parent': 'Link_6',
        'axis':   [0, 0, -1],
        'lower':  -0.6981,
        'upper':   0.0873,
        'xyz':    [0.016384,    0.038223,  0.022892],
        'rpy':    [-1.5708,     1.0809,    1.3594  ],
    },
    'Gripper_joint2': {
        'parent': 'Link_6',
        'axis':   [0, 0,  1],
        'lower':  -0.6981,
        'upper':   0.0873,
        'xyz':    [-0.00074056, -0.04158,  0.022892],
        'rpy':    [-1.5708,      1.0809,   1.3594  ],
    },
}


def print_header(title: str) -> None:
    print()
    print('=' * 60)
    print(title)
    print('=' * 60)


def test_urdf_limits() -> None:
    print_header('URDF JOINT LIMITS')
    for name, d in URDF_GRIPPER_JOINTS.items():
        print(f"\n  {name}")
        print(f"    parent : {d['parent']}")
        print(f"    axis   : {d['axis']}")
        print(f"    limits : [{d['lower']:.4f}, {d['upper']:.4f}] rad"
              f"  ({math.degrees(d['lower']):.1f}°, {math.degrees(d['upper']):.1f}°)")
        print(f"    xyz    : {d['xyz']}")
        print(f"    rpy    : {d['rpy']}")


def test_span_table() -> None:
    print_header('SPAN ↔ JOINT ANGLE TABLE')
    print(f"\n  {'Span (m)':>10}  {'Theta (rad)':>12}  {'Theta (°)':>10}  State")
    print('  ' + '-' * 50)
    spans = [
        (_GRIPPER_SPAN_CLOSED, 'fully closed'),
        (0.050,                'partial'),
        (0.065,                'half open'),
        (0.080,                'mostly open'),
        (_GRIPPER_SPAN_OPEN,   'fully open'),
    ]
    for span, label in spans:
        theta = span_to_joint_angle(span)
        print(f"  {span:>10.3f}  {theta:>12.4f}  {math.degrees(theta):>10.2f}°  {label}")


def test_angle_table() -> None:
    print_header('JOINT ANGLE → SPAN TABLE')
    print(f"\n  {'Theta (rad)':>12}  {'Theta (°)':>10}  {'Span (m)':>10}  State")
    print('  ' + '-' * 50)
    angles = [
        (_THETA_CLOSED, 'closed'),
        (-0.3,          'partial'),
        (-0.5,          'mostly open'),
        (_THETA_OPEN,   'open'),
    ]
    for theta, label in angles:
        span = joint_angle_to_span(theta)
        print(f"  {theta:>12.4f}  {math.degrees(theta):>10.2f}°  {span:>10.3f}  {label}")


def test_roundtrip() -> None:
    print_header('SPAN → ANGLE → SPAN ROUNDTRIP')
    spans  = [_GRIPPER_SPAN_CLOSED, 0.050, 0.065, 0.080, _GRIPPER_SPAN_OPEN]
    errors = []
    print(f"\n  {'Span in':>10}  {'Span out':>10}  {'Error (µm)':>12}")
    print('  ' + '-' * 40)
    for s_in in spans:
        theta  = span_to_joint_angle(s_in)
        s_out  = joint_angle_to_span(theta)
        err_um = abs(s_out - s_in) * 1e6
        errors.append(err_um)
        print(f"  {s_in:>10.3f}  {s_out:>10.3f}  {err_um:>12.2f}")
    print(f"\n  Max roundtrip error: {max(errors):.2f} µm")


def test_ik_scenarios() -> None:
    print_header('IK SCENARIOS (arm + gripper joint positions)')
    scenarios = [
        {
            'name':   'Home',
            'arm':    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'gripper_span': _GRIPPER_SPAN_OPEN,
        },
        {
            'name':   'Reach forward, open',
            'arm':    [0.0, -0.5, 0.5, 0.0, 0.3, 0.0],
            'gripper_span': _GRIPPER_SPAN_OPEN,
        },
        {
            'name':   'Reach forward, closed',
            'arm':    [0.0, -0.5, 0.5, 0.0, 0.3, 0.0],
            'gripper_span': _GRIPPER_SPAN_CLOSED,
        },
    ]
    for s in scenarios:
        theta_g = span_to_joint_angle(s['gripper_span'])
        span_g  = joint_angle_to_span(theta_g)
        print(f"\n  {s['name']}")
        print(f"    arm joints   : {[f'{v:.3f}' for v in s['arm']]}")
        print(f"    gripper theta: {theta_g:.4f} rad  ({math.degrees(theta_g):.1f}°)")
        print(f"    gripper span : {span_g*100:.1f} cm")


if __name__ == '__main__':
    test_urdf_limits()
    test_span_table()
    test_angle_table()
    test_roundtrip()
    test_ik_scenarios()
    print()
