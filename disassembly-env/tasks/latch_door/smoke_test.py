"""Smoke test: build the task, reset, step with zero / random actions, print per-term rewards and the latch angle.

    uv run python -m tasks.latch_door.smoke_test [--task Tomra-Latch-Push] [--num-envs 4] [--device cpu|cuda:0]
"""
import argparse

import torch

import tasks.latch_door  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Tomra-Latch-Push")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.num_envs
    env = ManagerBasedRlEnv(cfg, device=a.device)
    obs, _ = env.reset()
    print("obs groups:", {k: tuple(v.shape) for k, v in obs.items()}, "| action dim:", env.action_manager.total_action_dim)
    machine = env.scene["machine"]
    lid = machine.find_joints(("lock_turn",))[0][0]
    for name, policy in (("zero", lambda: torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)),
                         ("random", lambda: torch.rand(env.num_envs, env.action_manager.total_action_dim, device=env.device) * 2 - 1)):
        env.reset()
        for _ in range(a.steps):
            obs, rew, term, trunc, extras = env.step(policy())
        print(f"[{name}] reward/env={rew.cpu().numpy().round(4)} latch={machine.data.joint_pos[:, lid].cpu().numpy().round(3)}"
              f" terminated={term.cpu().numpy()} finite_obs={all(torch.isfinite(v).all().item() for v in obs.values())}")
    print("reward terms:", [k for k in env.reward_manager.active_terms])
    env.close()


if __name__ == "__main__":
    main()
