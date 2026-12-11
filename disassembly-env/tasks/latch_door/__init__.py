"""Registers the mjlab tasks `Tomra-Latch-Push` and `Tomra-Latch-Door-Open` (import this package to register)."""
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import make_latch_door_env_cfg, make_latch_push_env_cfg
from .rl_cfg import ppo_runner_cfg

register_mjlab_task(
    task_id="Tomra-Latch-Push",
    env_cfg=make_latch_push_env_cfg(),
    play_env_cfg=make_latch_push_env_cfg(play=True),
    rl_cfg=ppo_runner_cfg("tomra_latch_push"),
)
register_mjlab_task(
    task_id="Tomra-Latch-Door-Open",
    env_cfg=make_latch_door_env_cfg(),
    play_env_cfg=make_latch_door_env_cfg(play=True),
    rl_cfg=ppo_runner_cfg("tomra_latch_door_open", max_iterations=5000),
)
