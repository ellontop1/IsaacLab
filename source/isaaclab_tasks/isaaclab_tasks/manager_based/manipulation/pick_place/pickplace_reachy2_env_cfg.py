# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import tempfile
import torch

import carb
from pink.tasks import DampingTask, FrameTask

import isaaclab.controllers.utils as ControllerUtils
import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.pink_ik import NullSpacePostureTask, PinkIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.openxr import ManusViveCfg, OpenXRDeviceCfg, XrCfg
from isaaclab.devices.openxr.retargeters.humanoid.pollen.reachy2_retargeter import Reachy2RetargeterCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from . import mdp

from isaaclab_assets.robots.reachy2 import REACHY2_HIGH_PD_CFG  # isort: skip


##
# Scene definition
##
@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):

    # Table
    packing_table = AssetBaseCfg(
        prim_path="/World/envs/env_.*/PackingTable",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.55, 0.0], rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/PackingTable/packing_table.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
    )

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[-0.45, 0.45, 0.9996], rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Mimic/pick_place_task/pick_place_assets/steering_wheel.usd",
            scale=(0.75, 0.75, 0.75),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        ),
    )

    # Second object closer to the table
    object2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object2",  # Different prim_path!
        init_state=RigidObjectCfg.InitialStateCfg(pos=[-0.2, 0.75, 0.9996], rot=[1, 0, 0, 0]),  # Closer to table (y=0.75 vs 0.45)
        spawn=UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Mimic/pick_place_task/pick_place_assets/steering_wheel.usd",
            scale=(0.75, 0.75, 0.75),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        ),
    )

    # Reachy2 robot configured for pick-place manipulation tasks
    # NOTE: The USD file has multiple articulation roots (worldBody and base_link/base_link)
    # We explicitly specify which one to use via articulation_root_prim_path
    robot: ArticulationCfg = REACHY2_HIGH_PD_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        articulation_root_prim_path="/base_link/base_link",  # Specify which articulation root to use
        spawn=sim_utils.UsdFileCfg(
            usd_path=REACHY2_HIGH_PD_CFG.spawn.usd_path,
            rigid_props=REACHY2_HIGH_PD_CFG.spawn.rigid_props,
            articulation_props=REACHY2_HIGH_PD_CFG.spawn.articulation_props,
            activate_contact_sensors=True,
            copy_from_source=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0, 0, 0.0),
            rot=(0.7071, 0, 0, 0.7071),
            joint_pos={
                # Right arm joints - from reachy2.xml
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
                # Gripper joints
                ".*_hand_finger": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
    )

    # Ground plane
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=GroundPlaneCfg(),
    )

    # Lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


##
# MDP settings
##
@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    upper_body_ik = PinkInverseKinematicsActionCfg(
        pink_controlled_joint_names=[
            # Left arm joints (from reachy2.xml actuators)
            "l_shoulder_pitch",
            "l_shoulder_roll",
            "l_elbow_yaw",
            "l_elbow_pitch",
            "l_wrist_roll",
            "l_wrist_pitch",
            "l_wrist_yaw",
            # Right arm joints
            "r_shoulder_pitch",
            "r_shoulder_roll",
            "r_elbow_yaw",
            "r_elbow_pitch",
            "r_wrist_roll",
            "r_wrist_pitch",
            "r_wrist_yaw",
        ],
        hand_joint_names=[
            # Gripper joints from reachy2.xml
            "l_hand_finger",
            "r_hand_finger",
        ],
        target_eef_link_names={
            "left_wrist": "l_wrist_link",
            "right_wrist": "r_wrist_link",
        },
        # the robot in the sim scene we are controlling
        asset_name="robot",
        # Configuration for the IK controller
        # The frames names are the ones present in the URDF file
        # The urdf has to be generated from the USD that is being used in the scene
        controller=PinkIKControllerCfg(
            articulation_name="robot",
            base_link_name="base_link",
            num_hand_joints=2,
            show_ik_warnings=False,
            fail_on_joint_limit_violation=False,
            variable_input_tasks=[
                FrameTask(
                    "l_wrist_link",
                    position_cost=8.0,  # [cost] / [m]
                    orientation_cost=1.0,  # [cost] / [rad]
                    lm_damping=12,  # dampening for solver for step jumps
                    gain=0.5,
                ),
                FrameTask(
                    "r_wrist_link",
                    position_cost=8.0,  # [cost] / [m]
                    orientation_cost=1.0,  # [cost] / [rad]
                    lm_damping=12,  # dampening for solver for step jumps
                    gain=0.5,
                ),
                DampingTask(
                    cost=0.5,  # [cost] * [s] / [rad]
                ),
                NullSpacePostureTask(
                    cost=0.5,
                    lm_damping=1,
                    controlled_frames=[
                        "l_wrist_link",
                        "r_wrist_link",
                    ],
                    controlled_joints=[
                        "l_shoulder_pitch",
                        "l_shoulder_roll",
                        "l_elbow_yaw",
                        "l_elbow_pitch",
                        "r_shoulder_pitch",
                        "r_shoulder_roll",
                        "r_elbow_yaw",
                        "r_elbow_pitch",
                    ],
                ),
            ],
            fixed_input_tasks=[],
            xr_enabled=bool(carb.settings.get_settings().get("/app/xr/enabled")),
        ),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group with state values."""

        actions = ObsTerm(func=mdp.last_action)
        robot_joint_pos = ObsTerm(
            func=base_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        robot_root_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_root_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})
        object_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object")})
        object2_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("object2")})
        object2_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object2")})
        robot_links_state = ObsTerm(func=mdp.get_all_robot_link_state)

        # End-effector observations using actual reachy2 link names
        left_eef_pos = ObsTerm(func=mdp.get_eef_pos, params={"link_name": "l_wrist_link"})
        left_eef_quat = ObsTerm(func=mdp.get_eef_quat, params={"link_name": "l_wrist_link"})
        right_eef_pos = ObsTerm(func=mdp.get_eef_pos, params={"link_name": "r_wrist_link"})
        right_eef_quat = ObsTerm(func=mdp.get_eef_quat, params={"link_name": "r_wrist_link"})

        hand_joint_state = ObsTerm(func=mdp.get_robot_joint_state, params={"joint_names": [".*_hand_finger"]})
        head_joint_state = ObsTerm(
            func=mdp.get_robot_joint_state,
            params={"joint_names": ["neck_roll", "neck_pitch", "neck_yaw"]},
        )

        object = ObsTerm(
            func=mdp.object_obs,
            params={"left_eef_link_name": "l_wrist_link", "right_eef_link_name": "r_wrist_link"},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg("object")}
    )

    object2_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg("object2")}
    )

    success = DoneTerm(func=mdp.task_done_pick_place, params={"task_link_name": "r_wrist_link"})


@configclass
class EventCfg:
    """Configuration for events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.01, 0.01],
                "y": [-0.01, 0.01],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    reset_object2 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.01, 0.01],
                "y": [-0.01, 0.01],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object2"),
        },
    )


@configclass
class PickPlaceReachy2EnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the Reachy2 environment."""

    # Scene settings
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # MDP settings
    terminations: TerminationsCfg = TerminationsCfg()
    events = EventCfg()

    # Unused managers
    commands = None
    rewards = None
    curriculum = None

    # Position of the XR anchor in the world frame
    xr: XrCfg = XrCfg(
        anchor_pos=(0.0, 0.0, 0.0),
        anchor_rot=(1.0, 0.0, 0.0, 0.0),
    )

    # OpenXR hand tracking has 26 joints per hand
    NUM_OPENXR_HAND_JOINTS = 26

    # Temporary directory for URDF files
    temp_urdf_dir = tempfile.gettempdir()

    # Idle action to hold robot in default pose
    # Action format: [left arm pos (3), left arm quat (4), right arm pos (3), right arm quat (4),
    #                 left hand joint pos (1), right hand joint pos (1)]
    idle_action = torch.tensor([
        -0.22878,  # left arm x
        0.2536,    # left arm y
        1.0953,    # left arm z
        0.5,       # left arm quat w
        0.5,       # left arm quat x
        -0.5,      # left arm quat y
        0.5,       # left arm quat z
        0.22878,   # right arm x
        0.2536,    # right arm y
        1.0953,    # right arm z
        0.5,       # right arm quat w
        0.5,       # right arm quat x
        -0.5,      # right arm quat y
        0.5,       # right arm quat z
        0.0,       # left hand finger
        0.0,       # right hand finger
    ])

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 6
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 1 / 120  # 120Hz
        self.sim.render_interval = 2

        # Convert USD to URDF for Pink IK controller
        # NOTE: The reachy2.usd file has structural issues that prevent automatic conversion
        import os
        import carb
        
        # Check for pre-existing URDF
        usd_dir = os.path.dirname(self.scene.robot.spawn.usd_path)
        preconverted_urdf = os.path.join(usd_dir, "reachy2.urdf")
        
        # Try pre-converted URDF first
        if os.path.exists(preconverted_urdf):
            print("+++++++++++++++++++++++++++++++++++")
            # carb.log_info(f"Using pre-converted URDF: {preconverted_urdf}")
            # self.actions.upper_body_ik.controller.urdf_path = preconverted_urdf
            # self.actions.upper_body_ik.controller.mesh_path = usd_dir
            carb.log_info("Attempting USD to URDF conversion...")
            temp_urdf_output_path, temp_urdf_meshes_output_path = ControllerUtils.convert_usd_to_urdf(
                self.scene.robot.spawn.usd_path, self.temp_urdf_dir, force_conversion=True
            )
            self.actions.upper_body_ik.controller.urdf_path = temp_urdf_output_path
            self.actions.upper_body_ik.controller.mesh_path = temp_urdf_meshes_output_path
            carb.log_info(f"Successfully converted USD to URDF: {temp_urdf_output_path}")
            
            
        # Try USD conversion with error handling
        else:
            print("------------------------------------")
            try:
                carb.log_info("Attempting USD to URDF conversion...")
                temp_urdf_output_path, temp_urdf_meshes_output_path = ControllerUtils.convert_usd_to_urdf(
                    self.scene.robot.spawn.usd_path, self.temp_urdf_dir, force_conversion=True
                )
                self.actions.upper_body_ik.controller.urdf_path = temp_urdf_output_path
                self.actions.upper_body_ik.controller.mesh_path = temp_urdf_meshes_output_path
                carb.log_info(f"Successfully converted USD to URDF: {temp_urdf_output_path}")
                
            except RuntimeError as e:
                error_msg = (
                    f"\n{'='*80}\n"
                    f"ERROR: USD to URDF conversion failed for Reachy2!\n"
                    f"Reason: {str(e)}\n\n"
                    f"SOLUTION: You need to provide a pre-converted URDF file.\n"
                    f"Expected location: {preconverted_urdf}\n\n"
                    f"To fix this:\n"
                    f"1. Convert the MJCF file to URDF manually:\n"
                    f"   - Use a tool like mjcf2urdf or MuJoCo's built-in converter\n"
                    f"   - Save as: {preconverted_urdf}\n"
                    f"2. OR fix the reachy2.usd file structure to remove the '/meshes' Scope\n"
                    f"3. OR use a different robot configuration without Pink IK\n"
                    f"{'='*80}\n"
                )
                carb.log_error(error_msg)
                raise RuntimeError(error_msg) from e

        # Configure teleoperation devices with Reachy2 retargeter
        self.teleop_devices = DevicesCfg(
            devices={
                "handtracking": OpenXRDeviceCfg(
                    retargeters=[
                        Reachy2RetargeterCfg(
                            enable_visualization=True,
                            # number of joints in both hands (26 per hand)
                            num_open_xr_hand_joints=2 * self.NUM_OPENXR_HAND_JOINTS,
                            sim_device=self.sim.device,
                            hand_joint_names=self.actions.upper_body_ik.hand_joint_names,
                            gripper_open_value=2.27,  # From reachy2.xml
                            gripper_closed_value=0.0,
                        ),
                    ],
                    sim_device=self.sim.device,
                    xr_cfg=self.xr,
                ),
                "manusvive": ManusViveCfg(
                    retargeters=[
                        Reachy2RetargeterCfg(
                            enable_visualization=True,
                            num_open_xr_hand_joints=2 * 26,
                            sim_device=self.sim.device,
                            hand_joint_names=self.actions.upper_body_ik.hand_joint_names,
                            gripper_open_value=2.27,
                            gripper_closed_value=0.0,
                        ),
                    ],
                    sim_device=self.sim.device,
                    xr_cfg=self.xr,
                ),
            }
        )