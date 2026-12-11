"""Scripted (non-learned) policy for the latch-push task, driven through mjlab's own DifferentialIKActionCfg.

The task env is rebuilt with a task-space action (absolute TCP pose target, world frame) instead of joint targets;
everything else (scene, sensors, rewards, terminations, events) is the registered task. The script:
  1. approach: move the TCP onto the push point on the latch grip, keeping the reset orientation
  2. push:     advance the target along the direction the push point moves when the latch turns toward "unlocked"
until the latch passes the unlock angle. Then the same env is run with random actions as a baseline.

    uv run python -m tasks.latch_door.scripted_check [--num-envs 4] [--device cpu]
"""
import argparse

import torch

import tasks.latch_door  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
from mjlab.tasks.registry import load_env_cfg

from .env_cfg import UNLOCK_ANGLE
from .scene import TCP_SITE, UR_JOINTS


def make_env(task: str, num_envs: int, device: str) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = num_envs
    cfg.actions = {"arm": DifferentialIKActionCfg(
        entity_name="robot", actuator_names=UR_JOINTS, frame_type="site", frame_name=TCP_SITE,
        use_relative_mode=False, damping=0.05, max_dq=0.2, orientation_weight=1.0)}
    return ManagerBasedRlEnv(cfg, device=device)


def push_direction(env) -> torch.Tensor:
    """Unit velocity of the push point when lock_turn rotates toward unlock: joint axis x lever arm (world)."""
    machine = env.scene["machine"]
    jid = int(machine.indexing.joint_ids[machine.find_joints(("lock_turn",))[0][0]])
    d = env.sim.data
    v = torch.cross(d.xaxis[:, jid], push_point(env) - d.xanchor[:, jid], dim=-1)
    return v / (v.norm(dim=-1, keepdim=True) + 1e-9)


def push_point(env) -> torch.Tensor:
    m = env.scene["machine"]
    return m.data.site_pos_w[:, m.find_sites(("latch_push",))[0][0]]


def run_scripted(env, max_steps=200, approach_steps=40, push_speed=0.01, verbose=True):
    machine, robot = env.scene["machine"], env.scene["robot"]
    lid = machine.find_joints(("lock_turn",))[0][0]
    tid = robot.find_sites((TCP_SITE,))[0][0]
    env.reset()
    quat = robot.data.site_quat_w[:, tid].clone()                    # keep the ready-pose TCP orientation
    done_at = torch.full((env.num_envs,), -1, device=env.device)
    for t in range(max_steps):
        tcp = robot.data.site_pos_w[:, tid]
        if t < approach_steps:                                         # 1. approach: TCP -> push point
            target = push_point(env)
        else:                                                          # 2. push along the arc
            target = tcp + push_speed * push_direction(env) * 5.0
        obs, rew, term, trunc, _ = env.step(torch.cat([target, quat], dim=-1))
        latch = machine.data.joint_pos[:, lid]
        newly = (latch >= UNLOCK_ANGLE) & (done_at < 0)
        done_at[newly] = t
        if verbose and t % 20 == 0:
            print(f"  t={t:3d} latch={[round(float(x), 1) for x in torch.rad2deg(latch)]} deg  "
                  f"tcp->push={[round(float(x), 3) for x in (push_point(env) - tcp).norm(dim=-1)]} m")
        if (done_at >= 0).all():
            break
    return done_at, torch.rad2deg(machine.data.joint_pos[:, lid])


def run_random(env, steps=200):
    machine = env.scene["machine"]
    lid = machine.find_joints(("lock_turn",))[0][0]
    env.reset()
    best = torch.zeros(env.num_envs, device=env.device)
    for _ in range(steps):
        a = torch.rand(env.num_envs, env.action_manager.total_action_dim, device=env.device) * 2 - 1
        pos = push_point(env)
        a[:, :3] = pos + 0.2 * a[:, :3]
        a[:, 3:] = torch.tensor([1.0, 0, 0, 0], device=env.device)
        env.step(a)
        best = torch.maximum(best, machine.data.joint_pos[:, lid])
    return torch.rad2deg(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Tomra-Latch-Push")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    env = make_env(a.task, a.num_envs, a.device)
    done_at, final = run_scripted(env)
    dt = env.step_dt
    print(f"scripted: unlocked {int((done_at >= 0).sum())}/{a.num_envs} envs; "
          f"steps to unlock={done_at.tolist()} (= {[round(float(x) * dt, 2) for x in done_at]} s); final latch={final.tolist()} deg")
    print(f"random baseline: max latch angle over 200 steps = {run_random(env).tolist()} deg")
    env.close()


if __name__ == "__main__":
    main()
