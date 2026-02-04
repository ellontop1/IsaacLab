# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Pollen Robotics Reachy2 Robot.

The following configuration parameters are available:

* :obj:`REACHY2_CFG`: The Reachy2 humanoid robot with mobile base.
* :obj:`REACHY2_HIGH_PD_CFG`: The Reachy2 humanoid configured with high PD gains on upper body joints for manipulation tasks.

Reference: https://www.pollen-robotics.com/reachy-2/
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# Get the USD file path - check multiple possible locations
def _get_reachy2_usd_path():
    """Get the path to reachy2.usd file, checking multiple possible locations."""
    possible_paths = [
        # Relative to isaaclab_tasks (Docker/installed location)
        os.path.join(os.path.dirname(__file__), "../../../isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/reachy2.usd"),
        # Workspace location (Docker)
        "/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/reachy2.usd",
        # Development location (host)
        "/home/ellontop/Developer/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/reachy2.usd",
    ]
    
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            return abs_path
    
    # If none found, return the relative path and let it fail with a clear error
    return possible_paths[0]

_REACHY2_USD_PATH = _get_reachy2_usd_path()

##
# Configuration
##


REACHY2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_REACHY2_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.7071, 0.0, 0.0, 0.7071),  # 90 degree rotation around X-axis
        joint_pos={
            # Right arm joints
            "r_shoulder_pitch": 0.0,
            "r_shoulder_roll": -0.3,
            "r_elbow_yaw": 0.0,
            "r_elbow_pitch": -1.5,
            "r_wrist_roll": 0.0,
            "r_wrist_pitch": 0.0,
            "r_wrist_yaw": 0.0,
            # Left arm joints
            "l_shoulder_pitch": 0.0,
            "l_shoulder_roll": 0.3,
            "l_elbow_yaw": 0.0,
            "l_elbow_pitch": -1.5,
            "l_wrist_roll": 0.0,
            "l_wrist_pitch": 0.0,
            "l_wrist_yaw": 0.0,
            # Head joints
            "neck_roll": 0.0,
            "neck_pitch": 0.0,
            "neck_yaw": 0.0,
            # Grippers
            ".*_hand_finger": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "head": ImplicitActuatorCfg(
            joint_names_expr=["neck_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=200.0,
            damping=10.0,
        ),
        "right_arm": ImplicitActuatorCfg(
            joint_names_expr=["r_shoulder_.*", "r_elbow_.*", "r_wrist_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=80.0,
            damping=4.0,
        ),
        "left_arm": ImplicitActuatorCfg(
            joint_names_expr=["l_shoulder_.*", "l_elbow_.*", "l_wrist_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=80.0,
            damping=4.0,
        ),
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=[".*_hand_finger"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=100.0,
            damping=10.0,
        ),
    },
)
"""Configuration for the Reachy2 Humanoid robot with default PD gains."""


REACHY2_HIGH_PD_CFG = REACHY2_CFG.replace(
    actuators={
        "head": ImplicitActuatorCfg(
            joint_names_expr=["neck_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=400.0,
            damping=20.0,
            armature=0.01,
        ),
        "right_arm": ImplicitActuatorCfg(
            joint_names_expr=["r_shoulder_.*", "r_elbow_.*", "r_wrist_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=800.0,
            damping=40.0,
            armature=0.01,
        ),
        "left_arm": ImplicitActuatorCfg(
            joint_names_expr=["l_shoulder_.*", "l_elbow_.*", "l_wrist_.*"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=800.0,
            damping=40.0,
            armature=0.01,
        ),
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=[".*_hand_finger"],
            effort_limit=50.0,
            velocity_limit=None,
            stiffness=200.0,
            damping=20.0,
            armature=0.01,
        ),
    },
)
"""Configuration for the Reachy2 Humanoid with high PD gains for manipulation tasks."""

