"""mjlab's own `train` CLI with this repo's tasks registered.

    uv run python train.py Tomra-Latch-Push --env.scene.num-envs 4096
"""
import tasks.latch_door  # noqa: F401  (registers Tomra-* tasks)
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
