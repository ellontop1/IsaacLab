# Reachy2 Integration Summary for Isaac Lab

This document summarizes the Reachy2 robot integration into Isaac Lab for pick-and-place manipulation tasks.

## Files Created/Modified

### 1. **Pick-Place Environment Configuration**
**File:** `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/pickplace_reachy2_env_cfg.py`

This is the main environment configuration file for Reachy2 pick-and-place tasks. It includes:

#### Robot Configuration
- **USD File:** `/home/ellontop/Developer/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/reachy2.usd`
- **Base Link:** `base_link`
- **Position:** `(0, 0, 0.0)` with rotation `(0.7071, 0, 0, 0.7071)`

#### Joint Names (from reachy2.xml)
**Right Arm:**
- `r_shoulder_pitch`, `r_shoulder_roll`
- `r_elbow_yaw`, `r_elbow_pitch`
- `r_wrist_roll`, `r_wrist_pitch`, `r_wrist_yaw`

**Left Arm:**
- `l_shoulder_pitch`, `l_shoulder_roll`
- `l_elbow_yaw`, `l_elbow_pitch`
- `l_wrist_roll`, `l_wrist_pitch`, `l_wrist_yaw`

**Head:**
- `neck_roll`, `neck_pitch`, `neck_yaw`

**Grippers:**
- `l_hand_finger` (range: 0.0 to 2.27)
- `r_hand_finger` (range: 0.0 to 2.27)

#### End-Effector Links
- **Left:** `l_wrist_link`
- **Right:** `r_wrist_link`

### 2. **Reachy2 Retargeter**
**File:** `source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/pollen/reachy2_retargeter.py`

A custom retargeter for mapping OpenXR hand tracking data to Reachy2's pincette grippers.

#### Key Features:
- **Wrist Pose Tracking:** Converts OpenXR wrist poses to robot end-effector commands
- **Gripper Control:** Maps thumb-to-index distance to gripper open/close values
  - Closed: 0.0
  - Open: 2.27
- **Visualization Support:** Optional markers for tracked hand joints
- **Dual Hand Support:** Handles both left and right hands simultaneously

#### Configuration Parameters:
```python
Reachy2RetargeterCfg(
    enable_visualization=True,
    num_open_xr_hand_joints=52,  # 26 per hand
    hand_joint_names=["l_hand_finger", "r_hand_finger"],
    gripper_open_value=2.27,
    gripper_closed_value=0.0,
)
```

### 3. **Package Structure**
```
source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/pollen/
├── __init__.py
└── reachy2_retargeter.py
```

## Key Differences from GR1T2

| Feature | GR1T2 | Reachy2 |
|---------|-------|---------|
| **Hand Type** | Dexterous hands (22 joints) | Pincette grippers (1 joint per hand) |
| **Hand Retargeting** | Full dex-retargeting with URDF | Simple distance-based gripper control |
| **Elbow Joint** | `elbow_pitch` | `elbow_yaw` + `elbow_pitch` |
| **Wrist Joints** | 3 DOF | 3 DOF |
| **Gripper Range** | Multiple finger joints | 0.0 to 2.27 (single joint) |

## Initial Joint Positions

```python
joint_pos={
    # Right arm
    "r_shoulder_pitch": 0.0,
    "r_shoulder_roll": -0.3,  # Slight outward
    "r_elbow_yaw": 0.0,
    "r_elbow_pitch": -1.5,   # Bent ~86 degrees
    "r_wrist_roll": 0.0,
    "r_wrist_pitch": 0.0,
    "r_wrist_yaw": 0.0,
    
    # Left arm (symmetric)
    "l_shoulder_pitch": 0.0,
    "l_shoulder_roll": 0.3,  # Slight outward
    "l_elbow_yaw": 0.0,
    "l_elbow_pitch": -1.5,
    "l_wrist_roll": 0.0,
    "l_wrist_pitch": 0.0,
    "l_wrist_yaw": 0.0,
    
    # Grippers open
    ".*_hand_finger": 0.0,
}
```

## Actuator Configuration

```python
actuators={
    "arms": ImplicitActuatorCfg(
        joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*"],
        stiffness=80.0,
        damping=4.0,
    ),
    "grippers": ImplicitActuatorCfg(
        joint_names_expr=[".*_hand_finger"],
        stiffness=100.0,
        damping=10.0,
    ),
}
```

## Pink IK Controller Configuration

- **Controlled Joints:** 14 (7 per arm)
- **Hand Joints:** 2 (1 per gripper)
- **Target Links:** `l_wrist_link`, `r_wrist_link`
- **Frame Tasks:** Position and orientation control for both wrists
- **Null Space Posture:** Maintains natural arm configuration

## Teleoperation Devices

The configuration supports two teleoperation modalities:

1. **OpenXR Hand Tracking** - Direct hand pose tracking
2. **Manus/Vive** - Glove-based hand tracking

Both use the `Reachy2RetargeterCfg` for consistent hand-to-gripper mapping.

## Usage Example

```python
from isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_reachy2_env_cfg import (
    PickPlaceReachy2EnvCfg
)

# Create environment
env_cfg = PickPlaceReachy2EnvCfg()
env = gym.make("Isaac-Pick-Place-Reachy2-v0", cfg=env_cfg)
```

## Notes and Considerations

1. **Joint Names:** All joint names are based on the reachy2.xml MJCF file provided
2. **Link Names:** End-effector link names may need adjustment based on the actual USD file structure
3. **Gripper Control:** The retargeter uses a simple distance-based approach suitable for pincette grippers
4. **Frame Rotation:** The right wrist uses a 180° Z-axis rotation for coordinate frame alignment (may need tuning)
5. **URDF Generation:** The USD file is automatically converted to URDF at runtime for Pink IK controller

## Testing Recommendations

1. **Verify Joint Names:** Load the reachy2.usd in Isaac Sim and verify all joint names match
2. **Check Link Names:** Confirm `l_wrist_link` and `r_wrist_link` exist in the USD hierarchy
3. **Test Gripper Range:** Verify the 0.0-2.27 range produces expected gripper motion
4. **Calibrate Wrist Orientation:** The 180° rotation may need adjustment based on robot orientation
5. **Tune IK Parameters:** Position/orientation costs may need tuning for smoother motion

## Future Improvements

1. **Link Name Auto-Detection:** Automatically detect wrist link names from USD
2. **Adaptive Gripper Mapping:** Calibrate thumb-index distance thresholds per user
3. **Multiple Retargeting Modes:** Add options for different gripper control strategies
4. **Mobile Base Integration:** Add support for Reachy2's mobile base joints
5. **Vision Integration:** Use head cameras for visual servoing tasks

## Source Files Reference

- **MJCF File:** `/home/ellontop/Downloads/mjcf_usd/mjcf/reachy2.xml`
- **USD File:** `source/isaaclab_tasks/.../pick_place/reachy2.usd`
- **Reference Implementation:** GR1T2 retargeter and environment configurations

---

**Created:** 2025-12-09
**Robot:** Reachy2 by Pollen Robotics
**Framework:** Isaac Lab (Omniverse Isaac Sim)

