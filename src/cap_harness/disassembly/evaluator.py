"""Host-only witnesses for the ordered nominal v3 tasks, sampled at 20 Hz."""
import numpy as np


class StageEvaluator:
    def __init__(self, model, data, task):
        self.model, self.data, self.task = model, data, task
        self.wrench = data.body("ks_tools_10mm_extension")
        self.origin = self.wrench.xpos.copy()
        self.fingers = {model.body("arm_2fg7_finger_" + s).id for s in ("left", "right")}
        self.robot = {i for i in range(model.nbody) if model.body(i).name.startswith("arm_")}
        self.weld = model.equality("pcb_mount_weld").id
        self.ideal = model.equality("wrench_ideal_grasp").id
        self.success = False
        self.unlock_x = None
        self.unlock_ticks = self.open_ticks = self.hold_ticks = 0
        self.lifted = None
        self.support = set()

    def update(self):
        d = self.data
        self.success = False
        tip = d.site("arm_2fg7_fingertip").xpos
        contacts = set()
        touching = False
        for c in d.contact:
            pair = set(self.model.geom_bodyid[c.geom])
            if self.wrench.id in pair:
                contacts.update(pair - {self.wrench.id})
            if pair & self.robot:
                touching = True

        unlocked = (d.joint("lock_turn").qpos[0] >= np.deg2rad(80)
                    and d.eq_active[self.weld] and not d.eq_active[self.ideal])
        if not unlocked:
            self.unlock_x = None
            self.unlock_ticks = 0
        elif self.unlock_ticks < 20:
            if self.unlock_x is None:
                self.unlock_x = float(tip[0])
            withdrawn = tip[0] - self.unlock_x >= .08 and not touching
            self.unlock_ticks = self.unlock_ticks + 1 if withdrawn else 0
        if self.task == "latch_unlock":
            self.success = self.unlock_ticks >= 20 and not touching
            return

        if self.unlock_ticks < 20 or d.joint("door_hinge").qpos[0] > -.5:
            self.open_ticks = 0
        elif self.open_ticks < 20:
            self.open_ticks = 0 if touching else self.open_ticks + 1
        if self.task == "door_open":
            self.success = self.open_ticks >= 20 and not touching
            return

        pos = self.wrench.xpos
        # V3 holder extends 31 mm up and the socket at most 169 mm down.
        clear = pos[2] - .169 > d.body("tool_holder").xpos[2] + .031
        if (self.open_ticks < 20 or not contacts or not contacts <= self.fingers
                or not clear or pos[2] - self.origin[2] < .10):
            self.lifted = None
            self.hold_ticks = 0
            self.support.clear()
            return
        if self.lifted is None:
            self.lifted = pos.copy()
            self.offset = pos - tip
        if np.linalg.norm(pos - tip - self.offset) > .005:
            self.lifted = None
            self.hold_ticks = 0
            self.support.clear()
            return
        if np.linalg.norm(pos[:2] - self.lifted[:2]) >= .05:
            self.hold_ticks += 1
            self.support.update(contacts)
        else:
            self.hold_ticks = 0
            self.support.clear()
        self.success = self.hold_ticks >= 20 and self.support == self.fingers
