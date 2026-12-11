"""Termination terms: return a [num_envs] bool tensor."""
from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg


def sim_unstable(env, asset_cfg: SceneEntityCfg, max_qvel: float = 100.0) -> torch.Tensor:
    qvel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return ~torch.isfinite(qvel).all(dim=1) | (qvel.abs().amax(dim=1) > max_qvel)


def joint_above(env, asset_cfg: SceneEntityCfg, threshold: float, sign: float = 1.0) -> torch.Tensor:
    """sign * joint position >= threshold (optional success termination: latch unlocked / door opened)."""
    return sign * env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids[0]] >= threshold
