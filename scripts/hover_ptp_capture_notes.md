# Hover PTP capture (kinematics debug)

## Diagnose (sim + MoveIt)

- Python FK vs MoveIt FK: **0.01 mm** (all configs including hover-like)
- pick_ik roundtrip: **0.00 mm** at tested configs
- Python IK hover-only tests: position ~8–11 mm, orientation poor (offline solver; production uses pick_ik)

## Before fix (gazebo_sim launch log)

- First PTP hover IK accepted: `[2.072, 0.104, 0.512, 2.771, -1.131, 1.304]` from home — large joint-space detour.

## After fix (`arm_controller` branch scoring)

- Tracks lowest `_ik_branch_cost` across seeds; retries if cost > 1.5.
- Removed aggressive seed `[2.07, 0.31, 0.42, 2.77, -1.02, 1.30]`.
- `validate_ik_with_fk: true` (FK matches KDL).

## Target pose (coordinator)

- `grasp_z = ground_z + height * grasp_height_fraction + gripper_tip_offset`
- `gripper_tip_offset` = `DEFAULT_LINK6_TIP_OFFSET_Z` (0.132 m, mesh-calibrated)
- `approach_z = grasp_z + 0.15 m`

## Manual capture commands

```bash
ros2 topic echo /target_pose --once
ros2 topic echo /joint_states --once
# arm_controller logs: "IK dal maliyeti", "En iyi IK dal secildi", "joint goals"
```
