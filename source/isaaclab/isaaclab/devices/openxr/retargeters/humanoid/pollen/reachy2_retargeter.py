# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import torch
from dataclasses import dataclass

import isaaclab.sim as sim_utils
import isaaclab.utils.math as PoseUtils
from isaaclab.devices.device_base import DeviceBase
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


class Reachy2Retargeter(RetargeterBase):
    """Retargets OpenXR hand tracking data to Reachy2 hand end-effector commands.

    This retargeter maps hand tracking data from OpenXR to joint commands for the Reachy2 robot's hands.
    It handles both left and right hands, converting wrist poses and hand closure to pincette gripper commands.
    
    The Reachy2 robot uses pincette-style grippers with a single actuated joint per hand:
    - l_hand_finger: Left gripper opening/closing
    - r_hand_finger: Right gripper opening/closing
    """

    def __init__(
        self,
        cfg: Reachy2RetargeterCfg,
    ):
        """Initialize the Reachy2 hand retargeter.

        Args:
            cfg: Configuration for the retargeter
        """

        super().__init__(cfg)
        self._hand_joint_names = cfg.hand_joint_names
        
        # Initialize visualization if enabled
        self._enable_visualization = cfg.enable_visualization
        self._num_open_xr_hand_joints = cfg.num_open_xr_hand_joints
        self._sim_device = cfg.sim_device
        
        # Gripper control parameters
        self._gripper_open_value = cfg.gripper_open_value
        self._gripper_closed_value = cfg.gripper_closed_value
        self._closure_threshold = cfg.closure_threshold
        
        if self._enable_visualization:
            marker_cfg = VisualizationMarkersCfg(
                prim_path="/Visuals/reachy2_markers",
                markers={
                    "joint": sim_utils.SphereCfg(
                        radius=0.005,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                    ),
                },
            )
            self._markers = VisualizationMarkers(marker_cfg)

    def retarget(self, data: dict) -> torch.Tensor:
        """Convert hand joint poses to robot end-effector commands.

        Args:
            data: Dictionary mapping tracking targets to joint data dictionaries.

        Returns:
            Tensor containing: [left_wrist_pose (7), right_wrist_pose (7), hand_joints (2)]
            where hand_joints = [l_hand_finger, r_hand_finger]
        """

        # Access the left and right hand data using the enum key
        left_hand_poses = data[DeviceBase.TrackingTarget.HAND_LEFT]
        right_hand_poses = data[DeviceBase.TrackingTarget.HAND_RIGHT]

        left_wrist = left_hand_poses.get("wrist")
        right_wrist = right_hand_poses.get("wrist")

        if self._enable_visualization:
            joints_position = np.zeros((self._num_open_xr_hand_joints, 3))

            joints_position[::2] = np.array([pose[:3] for pose in left_hand_poses.values()])
            joints_position[1::2] = np.array([pose[:3] for pose in right_hand_poses.values()])

            self._markers.visualize(translations=torch.tensor(joints_position, device=self._sim_device))

        # Compute hand closure for pincette grippers
        # We use the distance between thumb and index finger tips as a measure of hand closure
        left_gripper_value = self._compute_gripper_value(left_hand_poses)
        right_gripper_value = self._compute_gripper_value(right_hand_poses)

        # Map gripper values to the hand joint names
        retargeted_hand_joints = np.zeros(len(self._hand_joint_names))
        
        # Find indices for left and right hand fingers
        try:
            left_idx = self._hand_joint_names.index("l_hand_finger")
            retargeted_hand_joints[left_idx] = left_gripper_value
        except ValueError:
            pass  # l_hand_finger not in joint names
            
        try:
            right_idx = self._hand_joint_names.index("r_hand_finger")
            retargeted_hand_joints[right_idx] = right_gripper_value
        except ValueError:
            pass  # r_hand_finger not in joint names

        # Convert numpy arrays to tensors and concatenate them
        left_wrist_tensor = torch.tensor(left_wrist, dtype=torch.float32, device=self._sim_device)
        right_wrist_tensor = torch.tensor(
            self._retarget_abs(right_wrist), dtype=torch.float32, device=self._sim_device
        )
        hand_joints_tensor = torch.tensor(retargeted_hand_joints, dtype=torch.float32, device=self._sim_device)

        # Combine all tensors into a single tensor
        return torch.cat([left_wrist_tensor, right_wrist_tensor, hand_joints_tensor])

    def get_requirements(self) -> list[RetargeterBase.Requirement]:
        return [RetargeterBase.Requirement.HAND_TRACKING]

    def _compute_gripper_value(self, hand_poses: dict) -> float:
        """Compute gripper value from hand poses.

        Uses the distance between thumb tip and index tip to determine gripper opening.

        Args:
            hand_poses: Dictionary of hand joint poses from OpenXR

        Returns:
            Gripper joint value (0 = closed, 2.27 = open for Reachy2)
        """
        # Get thumb and index finger tip positions
        try:
            # OpenXR hand joint naming: thumb_tip, index_tip
            thumb_tip_pos = None
            index_tip_pos = None
            
            for joint_name, pose in hand_poses.items():
                if "thumb" in joint_name.lower() and "tip" in joint_name.lower():
                    thumb_tip_pos = np.array(pose[:3])
                elif "index" in joint_name.lower() and "tip" in joint_name.lower():
                    index_tip_pos = np.array(pose[:3])
            
            if thumb_tip_pos is not None and index_tip_pos is not None:
                # Compute distance between thumb and index tips
                distance = np.linalg.norm(thumb_tip_pos - index_tip_pos)
                
                # Map distance to gripper value
                # Typical hand: closed ~0.02m, open ~0.1m
                # Reachy2 gripper: closed 0.0, open 2.27
                normalized_distance = np.clip((distance - 0.02) / (0.1 - 0.02), 0.0, 1.0)
                gripper_value = normalized_distance * (self._gripper_open_value - self._gripper_closed_value)
                
                return float(gripper_value)
            else:
                # If we can't find the joints, return middle position
                return float((self._gripper_open_value + self._gripper_closed_value) / 2.0)
                
        except Exception:
            # Return safe default on any error
            return float((self._gripper_open_value + self._gripper_closed_value) / 2.0)

    def _retarget_abs(self, wrist: np.ndarray) -> np.ndarray:
        """Handle absolute pose retargeting.

        Args:
            wrist: Wrist pose data from OpenXR [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z]

        Returns:
            Retargeted wrist pose in USD control frame
        """

        # Convert wrist data in openxr frame to usd control frame

        # Create pose object for openxr_right_wrist_in_world
        # Note: The pose utils require torch tensors
        wrist_pos = torch.tensor(wrist[:3], dtype=torch.float32)
        wrist_quat = torch.tensor(wrist[3:], dtype=torch.float32)
        openxr_right_wrist_in_world = PoseUtils.make_pose(wrist_pos, PoseUtils.matrix_from_quat(wrist_quat))

        # The usd control frame is 180 degrees rotated around z axis wrt to the openxr frame
        # This was determined through trial and error and may need adjustment for Reachy2
        zero_pos = torch.zeros(3, dtype=torch.float32)
        # 180 degree rotation around z axis
        z_axis_rot_quat = torch.tensor([0, 0, 0, 1], dtype=torch.float32)
        usd_right_wrist_in_openxr_right_wrist = PoseUtils.make_pose(
            zero_pos, PoseUtils.matrix_from_quat(z_axis_rot_quat)
        )

        # Convert wrist pose in openxr frame to usd control frame
        usd_right_wrist_in_world = PoseUtils.pose_in_A_to_pose_in_B(
            usd_right_wrist_in_openxr_right_wrist, openxr_right_wrist_in_world
        )

        # extract position and rotation
        usd_right_wrist_in_world_pos, usd_right_wrist_in_world_mat = PoseUtils.unmake_pose(usd_right_wrist_in_world)
        usd_right_wrist_in_world_quat = PoseUtils.quat_from_matrix(usd_right_wrist_in_world_mat)

        return np.concatenate([usd_right_wrist_in_world_pos.numpy(), usd_right_wrist_in_world_quat.numpy()])


@dataclass
class Reachy2RetargeterCfg(RetargeterCfg):
    """Configuration for the Reachy2 retargeter."""

    enable_visualization: bool = False
    """Whether to visualize tracked hand joints."""
    
    num_open_xr_hand_joints: int = 52  # 26 joints per hand
    """Number of joints tracked by OpenXR for both hands."""
    
    hand_joint_names: list[str] | None = None
    """List of robot hand joint names (should include l_hand_finger and r_hand_finger)."""
    
    gripper_open_value: float = 2.27
    """Gripper joint value when fully open (from reachy2.xml)."""
    
    gripper_closed_value: float = 0.0
    """Gripper joint value when fully closed."""
    
    closure_threshold: float = 0.5
    """Threshold for determining if hand is open or closed."""
    
    retargeter_type: type[RetargeterBase] = Reachy2Retargeter
    """Type of the retargeter."""

