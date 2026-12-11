"""Reward terms (weights live in env_cfg). All return a [num_envs] tensor; mjlab multiplies by the step dt.

Staging follows the usual recipe for articulated-object tasks:
  robosuite Door:    0.25*(1 - tanh(10*d_handle)) + 0.25*clip(|q_handle|/(pi/2)), success hinge > 0.3 rad
  Isaac Lab cabinet: approach (inverse-square) + align + grasp + open bonus + multi-stage thresholds,
                     action_rate_l2 (-1e-2) and joint_vel_l2 (-1e-4) penalties, no success termination.
Every term is bounded to [0, 1] (or a small penalty) so weights read as relative importance.
"""
from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .observations import site_axis_w, site_pos_w


def _unit(v, device):
    v = torch.tensor(v, device=device, dtype=torch.float32)
    return v / v.norm()


# ---------------------------------------------------------------- stage 1: reach the latch
def reach_target(env, tool: SceneEntityCfg, target: SceneEntityCfg, std: float = 0.1) -> torch.Tensor:
    """1 - tanh(d / std), d = TCP -> target site on the latch handle."""
    d = (site_pos_w(env, target) - site_pos_w(env, tool)).norm(dim=1)
    return 1.0 - torch.tanh(d / std)


def align_ee(env, tool: SceneEntityCfg, target: SceneEntityCfg, approach_axis, finger_axis,
             std: float = 0.3) -> torch.Tensor:
    """Isaac Lab align_ee_handle style: 0.5 * sum(sign(c) c^2) over the TCP z axis vs the approach axis and the TCP x
    axis (finger opening direction) vs the finger axis. A finger axis anti-parallel to the target is as good (the gripper
    is symmetric), hence |c| for it. Scaled by proximity to `target`, so orientation alone earns nothing far away."""
    cz = (site_axis_w(env, tool, "z") * _unit(approach_axis, env.device)).sum(dim=1)
    cx = (site_axis_w(env, tool, "x") * _unit(finger_axis, env.device)).sum(dim=1).abs()
    return 0.5 * (torch.sign(cz) * cz * cz + cx * cx) * reach_target(env, tool, target, std)


def contact_found(env, sensor_name: str) -> torch.Tensor:
    """1 while the sensor reports any contact (finger touching the latch handle)."""
    found = env.scene[sensor_name].data.found
    return (found > 0).any(dim=1).float()


# ---------------------------------------------------------------- stage 2: push the latch
def latch_progress(env, latch: SceneEntityCfg, unlock_angle: float) -> torch.Tensor:
    """Normalised latch rotation in [0, 1] (robosuite's handle-rotation term)."""
    q = env.scene[latch.name].data.joint_pos[:, latch.joint_ids[0]]
    return (q / unlock_angle).clamp(0.0, 1.0)


def latch_unlocked(env, latch: SceneEntityCfg, unlock_angle: float) -> torch.Tensor:
    """Persistent bonus while the latch is past the unlock angle."""
    return (env.scene[latch.name].data.joint_pos[:, latch.joint_ids[0]] >= unlock_angle).float()


# ---------------------------------------------------------------- stage 3 (door-open variant)
def reach_grasp_point(env, tool: SceneEntityCfg, target: SceneEntityCfg, latch: SceneEntityCfg,
                      unlock_angle: float, std: float = 0.1) -> torch.Tensor:
    """1 - tanh(d / std), d = TCP -> grasp point on the T-grip; only once the latch is unlocked."""
    return reach_target(env, tool, target, std) * latch_unlocked(env, latch, unlock_angle)


def handle_grasped(env, sensor_name: str) -> torch.Tensor:
    """1 when both finger pads touch the handle (a closed external grip around it)."""
    found = env.scene[sensor_name].data.found
    return ((found > 0).sum(dim=1) == found.shape[1]).float()


def door_open_progress(env, door: SceneEntityCfg, latch: SceneEntityCfg, unlock_angle: float,
                       door_open_angle: float) -> torch.Tensor:
    """Door opening in [0, 1], only counted once the latch is unlocked (door angle is negative when opening)."""
    q = -env.scene[door.name].data.joint_pos[:, door.joint_ids[0]]
    return (q / door_open_angle).clamp(0.0, 1.0) * latch_unlocked(env, latch, unlock_angle)


def door_open_stages(env, door: SceneEntityCfg, door_open_angle: float,
                     stages: tuple[float, ...] = (0.05, 0.25, 0.5, 1.0)) -> torch.Tensor:
    """Isaac Lab-style multi-stage bonus: +1/len(stages) per fraction of door_open_angle passed."""
    frac = -env.scene[door.name].data.joint_pos[:, door.joint_ids[0]] / door_open_angle
    return torch.stack([(frac > s).float() for s in stages], dim=0).mean(dim=0)


# ---------------------------------------------------------------- regularisation / safety
def arm_contact(env, sensor_name: str) -> torch.Tensor:
    """1 if any arm link or the gripper housing (anything but the fingers) touches anything."""
    return contact_found(env, sensor_name)


def handle_force_excess(env, sensor_name: str, max_force: float = 40.0) -> torch.Tensor:
    """Normalised finger contact force on the latch beyond max_force (don't smash the latch), taken as the peak over
    the physics substeps of the control step and capped at 5."""
    sensor: ContactSensor = env.scene[sensor_name]
    f = sensor.data.force_history.norm(dim=-1).sum(dim=1).amax(dim=1)     # [B, fingers, substeps, 3] -> [B]
    return ((f - max_force) / max_force).clamp(0.0, 5.0)


def joint_speed_excess(env, asset_cfg: SceneEntityCfg, max_speed: float) -> torch.Tensor:
    """Joint speed beyond max_speed [rad/s] (open the latch, don't slap it)."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids[0]]
    return (qd.abs() - max_speed).clamp(min=0.0)
