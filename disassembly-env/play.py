"""mjlab's own `play` CLI with this repo's tasks registered.

    uv run python play.py Tomra-Latch-Push --checkpoint-file logs/rsl_rl/tomra_latch_push/<run>/model_X.pt
    uv run python play.py Tomra-Latch-Push --agent zero      # viewer with zero actions (no checkpoint needed)
"""
import tasks.latch_door  # noqa: F401  (registers Tomra-* tasks)
from mjlab.scripts.play import main

if __name__ == "__main__":
    main()
