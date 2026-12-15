"""V3 task identities. All tasks currently start from the full closed scene."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DisassemblyTaskMetadata:
    task_name: str
    language: str
    task_id: int = 0
    horizon: int = 3000
    family: str = "disassembly"
    camera_names: tuple[str, ...] = ("front", "arm_wrist")
    arms: tuple[str, ...] = ("primary",)

    @property
    def suite_name(self):
        return self.task_name

    @property
    def task_ref(self):
        return f"{self.task_name}:0"

    def to_manifest_record(self):
        return dict(task_name=self.task_name, suite_name=self.suite_name,
                    task_id=0, family=self.family, language=self.language,
                    task_ref=self.task_ref, camera_names=list(self.camera_names),
                    arms=list(self.arms), scene_version="v3")


TASKS = tuple(DisassemblyTaskMetadata(*item) for item in (
    ("latch_unlock", "Unlock the door latch and withdraw the fingers."),
    ("door_open", "Unlock the latch and open the door."),
    ("wrench_pick", "Unlock the latch, open the door, and pick the wrench from its holder."),
))


class DisassemblyTaskRegistry:
    def resolve(self, task_ref, task_id=None):
        if isinstance(task_ref, DisassemblyTaskMetadata):
            task_ref = task_ref.task_ref
        if isinstance(task_ref, tuple):
            task_ref, task_id = task_ref
        if isinstance(task_ref, str) and ":" in task_ref:
            task_ref, suffix = task_ref.rsplit(":", 1)
            task_id = int(suffix)
        if task_id not in (None, 0):
            raise ValueError("disassembly tasks have task_id=0")
        for task in TASKS:
            if task.task_name == task_ref:
                return task
        raise ValueError(f"unknown disassembly task: {task_ref!r}")
