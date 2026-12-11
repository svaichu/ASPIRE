"""mjlab env config for "push the latch to open the door" (TOMRA machine, UR20 + OnRobot 2FG7).

Entities: `machine` (door, latch, ...), `module` (sensor module), `robot` (pedestal + UR20 + 2FG7); see scene.py.
Everything is a manager-based mjlab config (scene / actions / observations / events / rewards / terminations), so
`num_envs` GPU-parallel worlds + RSL-RL PPO work out of the box (see README).
"""
from __future__ import annotations

import math

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, RelativeJointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation.mdp import illegal_contact
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import mdp
from .scene import (ARM_BODIES, FINGER_BODIES, FINGER_JOINTS, FINGER_PADS, GRIPPER_OPEN_Q, MODULE_POS, PARAMS, TCP_SITE,
                    UR_JOINTS, machine_spec, module_spec, robot_spec)

UNLOCK_ANGLE = math.radians(80.0)       # lock_turn range is 0..90 deg, the catch clears well before 80
DOOR_OPEN_ANGLE = 0.5                   # rad (~29 deg); robosuite Door uses 0.3 rad
HOME_QPOS = tuple(math.radians(d) for d in (90, -120, 150, 0, 90, 0))   # reset pose of the arm (UR_JOINTS order)
DECIMATION = 10                         # 0.002 s * 10 -> 50 Hz control

# handles into the entities, resolved by mjlab at manager init
TOOL = SceneEntityCfg("robot", site_names=(TCP_SITE,))
PUSH_POINT = SceneEntityCfg("machine", site_names=("latch_push",))
GRASP_POINT = SceneEntityCfg("machine", site_names=("latch_grasp",))
LATCH = SceneEntityCfg("machine", joint_names=("lock_turn",))
DOOR = SceneEntityCfg("machine", joint_names=("door_hinge",))
ARM = SceneEntityCfg("robot", joint_names=UR_JOINTS)
FINGERS = SceneEntityCfg("robot", joint_names=FINGER_JOINTS)


# ------------------------------------------------------------------ entities
def _machine_cfg() -> EntityCfg:
    # printer / bin / module latch keep their XML position actuators (hold at 0); door + lock actuators are removed
    return EntityCfg(spec_fn=machine_spec, init_state=EntityCfg.InitialStateCfg(joint_pos={".*": 0.0}))


def _module_cfg() -> EntityCfg:
    return EntityCfg(spec_fn=module_spec, init_state=EntityCfg.InitialStateCfg(pos=MODULE_POS))


def _robot_cfg() -> EntityCfg:
    ready = dict(zip(UR_JOINTS, HOME_QPOS))
    return EntityCfg(
        spec_fn=robot_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=PARAMS.robot_base_pos,
            joint_pos={**ready, **{j: 0.0 for j in FINGER_JOINTS}},   # fingers closed: the closed pair is the pusher
        ),
        articulation=EntityArticulationInfoCfg(actuators=(
            # gains / limits of the UR20 (from the XML: kp, kv, forcerange), joint-space PD
            BuiltinPositionActuatorCfg(target_names_expr=("shoulder_pan_joint", "shoulder_lift_joint"),
                                       stiffness=10000.0, damping=1000.0, effort_limit=738.0),
            BuiltinPositionActuatorCfg(target_names_expr=("elbow_joint",),
                                       stiffness=8000.0, damping=800.0, effort_limit=433.0),
            BuiltinPositionActuatorCfg(target_names_expr=("wrist_1_joint", "wrist_2_joint", "wrist_3_joint"),
                                       stiffness=3000.0, damping=300.0, effort_limit=107.0),
            # 2FG7: position actuator on the left finger (the right one follows through the equality constraint).
            # Equivalent of the XML's `fingers` actuator: force = 2*35000*2*(q* - q), +-70 N, joint damping stays.
            BuiltinPositionActuatorCfg(target_names_expr=(FINGER_JOINTS[0],),
                                       stiffness=140000.0, damping=0.0, effort_limit=70.0),
        )),
    )


# ------------------------------------------------------------------ sensors
def _sensors() -> tuple[ContactSensorCfg, ...]:
    handle = ContactMatch(mode="body", pattern="lock_handle", entity="machine")
    return (
        # any arm link / gripper housing (not the fingers) touching anything: penalty + collision termination
        ContactSensorCfg(name="arm_contact", primary=ContactMatch(mode="body", pattern=ARM_BODIES, entity="robot"),
                         fields=("found", "force"), reduce="netforce", history_length=DECIMATION),
        # finger <-> latch handle (net force per finger)
        ContactSensorCfg(name="finger_handle", primary=ContactMatch(mode="body", pattern=FINGER_BODIES, entity="robot"),
                         secondary=handle, fields=("found", "force"), reduce="netforce", history_length=DECIMATION),
        # the two finger pads on the handle (closed grip)
        ContactSensorCfg(name="pad_handle", primary=ContactMatch(mode="geom", pattern=FINGER_PADS, entity="robot"),
                         secondary=handle, fields=("found",), reduce="netforce"),
    )


# ------------------------------------------------------------------ MDP
def make_latch_push_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 1: push the latch handle from 0 (locked) to >= UNLOCK_ANGLE. No success termination (as in Isaac Lab's
    cabinet task): the persistent latch rewards keep the policy from hovering."""
    actor_terms = {
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": ARM}, noise=Unoise(n_min=-0.01, n_max=0.01)),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": ARM}, noise=Unoise(n_min=-0.05, n_max=0.05),
                                        clip=(-10.0, 10.0)),
        "tool_pos": ObservationTermCfg(func=mdp.tool_pos_b, params={"tool": TOOL}),
        "tool_axis": ObservationTermCfg(func=mdp.tool_axis_b, params={"tool": TOOL, "axis": "z"}),
        "finger_axis": ObservationTermCfg(func=mdp.tool_axis_b, params={"tool": TOOL, "axis": "x"}),
        "gripper": ObservationTermCfg(func=mdp.gripper_width, params={"asset_cfg": FINGERS}, noise=Unoise(n_min=-0.001, n_max=0.001)),
        "push_point_rel": ObservationTermCfg(func=mdp.target_rel_tool_b, params={"tool": TOOL, "target": PUSH_POINT},
                                             noise=Unoise(n_min=-0.005, n_max=0.005)),
        "latch": ObservationTermCfg(func=mdp.joint_pos_scaled, params={"asset_cfg": LATCH, "scale": 1.0 / UNLOCK_ANGLE}),
        "latch_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": LATCH}, clip=(-10.0, 10.0)),
        "door": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": DOOR}),
        "door_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": DOOR}, clip=(-10.0, 10.0)),
        "actions": ObservationTermCfg(func=mdp.last_action, clip=(-5.0, 5.0)),
    }
    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
        "critic": ObservationGroupCfg(dict(actor_terms), enable_corruption=False),
    }

    actions = {
        # relative joint targets: current q + scale * a, so the latch (1.3 m from HOME_QPOS) is reachable with small
        # actions. The gripper stays closed in this task.
        "arm": RelativeJointPositionActionCfg(entity_name="robot", actuator_names=UR_JOINTS, scale=0.1),
    }

    zero = {"pose_range": {}, "velocity_range": {}}
    events = {
        # place every entity at its env origin (+ default joint state); fixed-base entities need this to leave (0,0,0)
        "reset_scene": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
        # the real pedestal is never placed exactly
        "robot_base": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset", params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "yaw": (-math.radians(3), math.radians(3))},
            "velocity_range": {}, "asset_cfg": SceneEntityCfg("robot")}),
        "robot_joints": EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0), "asset_cfg": ARM}),
        "latch_friction": EventTermCfg(func=dr.joint_friction, mode="reset", params={
            "asset_cfg": LATCH, "ranges": (0.5, 2.0), "operation": "scale"}),
        "latch_damping": EventTermCfg(func=dr.joint_damping, mode="reset", params={
            "asset_cfg": LATCH, "ranges": (0.5, 2.0), "operation": "scale"}),
        "door_friction": EventTermCfg(func=dr.joint_friction, mode="reset", params={
            "asset_cfg": DOOR, "ranges": (0.5, 2.0), "operation": "scale"}),
        "door_damping": EventTermCfg(func=dr.joint_damping, mode="reset", params={
            "asset_cfg": DOOR, "ranges": (0.5, 2.0), "operation": "scale"}),
    }

    rewards = {
        # (1) reach the latch handle: the wide kernel leads from HOME_QPOS, the narrow one gives the last centimetres
        "reach_push_point_coarse": RewardTermCfg(func=mdp.reach_target, weight=1.0,
                                                 params={"tool": TOOL, "target": PUSH_POINT, "std": 1.0}),
        "reach_push_point": RewardTermCfg(func=mdp.reach_target, weight=1.0,
                                          params={"tool": TOOL, "target": PUSH_POINT, "std": 0.1}),
        "align_ee": RewardTermCfg(func=mdp.align_ee, weight=0.5, params={
            "tool": TOOL, "target": PUSH_POINT, "std": 0.3,
            "approach_axis": PARAMS.approach_axis, "finger_axis": PARAMS.finger_axis}),
        "touch_handle": RewardTermCfg(func=mdp.contact_found, weight=0.25, params={"sensor_name": "finger_handle"}),
        # (2) push it to the unlocked position
        "latch_progress": RewardTermCfg(func=mdp.latch_progress, weight=4.0,
                                        params={"latch": LATCH, "unlock_angle": UNLOCK_ANGLE}),
        "latch_unlocked": RewardTermCfg(func=mdp.latch_unlocked, weight=4.0,
                                        params={"latch": LATCH, "unlock_angle": UNLOCK_ANGLE}),
        # regularisation / safety
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-1e-2),
        "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": ARM}),
        "arm_contact": RewardTermCfg(func=mdp.arm_contact, weight=-1.0, params={"sensor_name": "arm_contact"}),
        "handle_force": RewardTermCfg(func=mdp.handle_force_excess, weight=-2.0,
                                      params={"sensor_name": "finger_handle", "max_force": 40.0}),
        "latch_speed": RewardTermCfg(func=mdp.joint_speed_excess, weight=-0.5,
                                     params={"asset_cfg": LATCH, "max_speed": 2.0}),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "arm_collision": TerminationTermCfg(func=illegal_contact,
                                            params={"sensor_name": "arm_contact", "force_threshold": 100.0}),
        "unstable": TerminationTermCfg(func=mdp.sim_unstable, params={"asset_cfg": ARM, "max_qvel": 100.0}),
    }

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=1,
            env_spacing=4.0,
            entities={"machine": _machine_cfg(), "module": _module_cfg(), "robot": _robot_cfg()},
            sensors=_sensors(),
        ),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, lookat=(0.6, 0.3, 1.1), distance=3.0,
                            elevation=-10.0, azimuth=140.0),
        sim=SimulationCfg(nconmax=120, njmax=1200,
                          mujoco=MujocoCfg(timestep=0.002, integrator="implicitfast", iterations=20, ls_iterations=40)),
        decimation=DECIMATION,
        episode_length_s=1e9 if play else 8.0,
    )


def make_latch_door_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 1 + 2: unlock, then swing the door open past DOOR_OPEN_ANGLE.
    The door opens outward (toward the robot), so after unlocking the 2FG7 has to grasp the T-grip and pull it along
    the door's arc: the gripper opening becomes an action, and grasp terms are added (Isaac Lab cabinet-style:
    approach -> grasp -> open, with the opening rewards counted only once the latch is unlocked)."""
    cfg = make_latch_push_env_cfg(play)
    cfg.episode_length_s = 1e9 if play else 15.0
    # last action joins the observations through last_action; the gripper is a second action term
    cfg.actions["gripper"] = JointPositionActionCfg(
        entity_name="robot", actuator_names=(FINGER_JOINTS[0],), scale=GRIPPER_OPEN_Q / 2, offset=GRIPPER_OPEN_Q / 2,
        use_default_offset=False)
    for group in cfg.observations.values():
        group.terms["grasp_point_rel"] = ObservationTermCfg(
            func=mdp.target_rel_tool_b, params={"tool": TOOL, "target": GRASP_POINT})
    cfg.rewards.update({
        "reach_grasp_point": RewardTermCfg(func=mdp.reach_grasp_point, weight=1.0, params={
            "tool": TOOL, "target": GRASP_POINT, "latch": LATCH, "unlock_angle": UNLOCK_ANGLE, "std": 0.1}),
        "grasp_handle": RewardTermCfg(func=mdp.handle_grasped, weight=1.0, params={"sensor_name": "pad_handle"}),
        "door_progress": RewardTermCfg(func=mdp.door_open_progress, weight=6.0, params={
            "door": DOOR, "latch": LATCH, "unlock_angle": UNLOCK_ANGLE, "door_open_angle": DOOR_OPEN_ANGLE}),
        "door_stages": RewardTermCfg(func=mdp.door_open_stages, weight=1.0,
                                     params={"door": DOOR, "door_open_angle": DOOR_OPEN_ANGLE}),
    })
    return cfg
