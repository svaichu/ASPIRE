import sys, glob, os
import wandb
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

project, run_dir = sys.argv[1], sys.argv[2].rstrip("/")
ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})  # 0 = load all points
ea.Reload()

# Optional 3rd arg: id of an existing run to update (the id is the last part of the run URL).
# Without it, the id is derived from the folder name, so re-running updates the same run.
run_id = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(run_dir).replace("_", "-")
run = wandb.init(project=project, id=run_id, resume="allow", name=os.path.basename(run_dir),
                 config={"source_dir": run_dir})

# Only replay scalars into a fresh run; a resumed run already has them.
if not run.resumed:
    by_step = {}
    for tag in ea.Tags()["scalars"]:
        for e in ea.Scalars(tag):
            by_step.setdefault(e.step, {})[tag] = e.value
    for step in sorted(by_step):
        run.log(by_step[step], step=step)

# Upload checkpoints (model_*.pt) as one model artifact, and the saved params/configs.
ckpts = sorted(glob.glob(os.path.join(run_dir, "model_*.pt")),
               key=lambda p: int(os.path.basename(p)[6:-3]))
if ckpts:
    art = wandb.Artifact(f"{os.path.basename(run_dir)}-checkpoints", type="model")
    for p in ckpts:
        art.add_file(p)
    run.log_artifact(art, aliases=["latest"])
params = os.path.join(run_dir, "params")
if os.path.isdir(params):
    cfg_art = wandb.Artifact(f"{os.path.basename(run_dir)}-params", type="config")
    cfg_art.add_dir(params)
    run.log_artifact(cfg_art)
run.finish()