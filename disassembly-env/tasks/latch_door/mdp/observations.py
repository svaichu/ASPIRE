"""Policy observations (batched torch). Positions/directions are expressed in the robot base frame so the policy is
invariant to where the pedestal stands. Sites / joints come in as `SceneEntityCfg` params (resolved by mjlab)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def site_pos_w(env, cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[cfg.name].data.site_pos_w[:, cfg.site_ids].squeeze(1)


def site_axis_w(env, cfg: SceneEntityCfg, axis: str) -> torch.Tensor:
    quat = env.scene[cfg.name].data.site_quat_w[:, cfg.site_ids].squeeze(1)
    v = torch.tensor(_AXES[axis], device=env.device).expand(quat.shape[0], 3)
    return quat_apply(quat, v)


def _to_base(env, v_w: torch.Tensor, point: bool, robot: str = "robot") -> torch.Tensor:
    data = env.scene[robot].data
    if point:
        v_w = v_w - data.root_link_pos_w
    return quat_apply_inverse(data.root_link_quat_w, v_w)


def tool_pos_b(env, tool: SceneEntityCfg) -> torch.Tensor:
    """TCP (between the 2FG7 finger pads) position in the robot base frame."""
    return _to_base(env, site_pos_w(env, tool), point=True)


def tool_axis_b(env, tool: SceneEntityCfg, axis: str = "z") -> torch.Tensor:
    """TCP z (approach) or x (finger-opening) axis in the robot base frame."""
    return _to_base(env, site_axis_w(env, tool, axis), point=False)


def target_rel_tool_b(env, tool: SceneEntityCfg, target: SceneEntityCfg) -> torch.Tensor:
    """Vector TCP -> target site (push / grasp point on the latch handle), base-frame orientation."""
    return _to_base(env, site_pos_w(env, target) - site_pos_w(env, tool), point=False)


def gripper_width(env, asset_cfg: SceneEntityCfg, closed_width: float = 0.035) -> torch.Tensor:
    """2FG7 opening [m]: closed width + the travel of both fingers."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return (closed_width + q.sum(dim=1, keepdim=True))


def joint_pos_scaled(env, asset_cfg: SceneEntityCfg, scale: float = 1.0) -> torch.Tensor:
    """Joint position(s) of an entity multiplied by `scale` (e.g. latch angle / unlock angle)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids] * scale
