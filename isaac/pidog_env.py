#!/usr/bin/env python3
"""
PiDog flat-terrain velocity-tracking environment for Isaac Lab.

The two design constraints that make this different from a stock quadruped env:

1. THE POLICY IS BLIND TO ITS OWN JOINTS. PiDog has no encoders and no torque
   sensing. The only proprioception available at deploy time is the SH3001 IMU
   (accelerometer + gyro, fresh at 20 Hz) and the angles the policy itself
   commanded. Every stock locomotion env feeds `joint_pos` and `joint_vel` into
   the policy; doing that here trains a policy that cannot be deployed. The
   observation builder below refuses to include them -- they go to the CRITIC
   only, which is discarded after training.

2. THE ACTUATOR IS THE HARD PART. Cheap PWM servos with latency, a slew ceiling
   and gear lash sit between the action and the world. `pidog_rl.servo_model`
   models all three and randomizes them per episode.

The control rate is pinned to the IMU's 20 Hz, because that is the rate at which
the real robot's observations actually become fresh.
"""

from __future__ import annotations

import math

import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.visualizers import VisualizerCfg
from isaaclab_isaacsim.physics import PhysxCfg

from pidog_rl import hardware as hw
from pidog_rl.servo_model import ServoChain, ServoRandomizationCfg

from .pidog_articulation import PIDOG_CFG

# Policy control period. hw.IMU_HZ is 20, from the 0.05 s sleep in pidog.py's
# _imu_thread -- observations do not become fresh faster than this on hardware.
CONTROL_DT = 1.0 / hw.IMU_HZ
PHYSICS_DT = 1.0 / 200.0
DECIMATION = int(round(CONTROL_DT / PHYSICS_DT))  # 10


@configclass
class EventCfg:
    """Domain randomization over the parameters the URDF is still guessing.

    Body mass, fore-aft COM and ground friction are the three that most change
    which gait is optimal, and all three are unmeasured -- see
    urdf_description/MEASUREMENTS.md rows 2, 6 and (implicitly) the rubber feet.
    """

    body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.7, 1.4),
            "operation": "scale",
        },
    )
    body_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            # fore-aft is the axis that actually matters: the battery and Pi are
            # not centred, and we do not yet know which way they bias it
            "com_range": {"x": (-0.020, 0.020), "y": (-0.005, 0.005),
                          "z": (-0.005, 0.005)},
        },
    )
    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_lower_link"),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint",
                                                             ".*_knee_joint"]),
            "stiffness_distribution_params": (0.6, 1.6),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
        },
    )
    push = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
    )


@configclass
class PidogSceneCfg(InteractiveSceneCfg):
    """Ground, robot and light. Isaac Lab 3.x builds and clones these itself."""

    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane",
                                 collision_group=-1)
    robot: ArticulationCfg = replace(PIDOG_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    # SIMULATION ONLY. PiDog has no foot sensors: this feeds the reward and
    # eval_gait.py, and must never be added to the policy observation.
    feet = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_lower_link",
                            history_length=DECIMATION, track_air_time=True,
                            force_threshold=0.2)  # N; the whole robot weighs ~6 N
    # visual only: without a light the GUI viewport renders black
    light = AssetBaseCfg(prim_path="/World/Light",
                         spawn=sim_utils.DomeLightCfg(intensity=2000.0,
                                                      color=(0.75, 0.75, 0.75)))


@configclass
class PidogEnvCfg(DirectRLEnvCfg):
    decimation = DECIMATION
    episode_length_s = 20.0

    #: 8 leg joints. Actions are residuals on the standing pose, in radians.
    action_space = 8
    action_scale = math.radians(35.0)

    #: See _get_observations for the term-by-term breakdown.
    observation_space = 28
    #: Privileged critic observations (asymmetric actor-critic).
    state_space = 47

    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        # Isaac Lab 3.x defaults to Newton; PhysxCfg selects Isaac Sim's PhysX
        physics=PhysxCfg(),
        # Initial GUI camera. PiDog is ~15 cm long, so the stock 7.5 m viewpoint
        # shows nothing useful.
        visualizer_cfgs=VisualizerCfg(eye=(2.0, 2.0, 1.2), lookat=(0.0, 0.0, 0.1)),
    )
    scene: PidogSceneCfg = PidogSceneCfg(num_envs=4096, env_spacing=1.0,
                                         replicate_physics=True)

    servo = ServoRandomizationCfg()

    # -- command ranges, m/s and rad/s --------------------------------------
    # Deliberately modest. A 145 mm robot with 42/76 mm links and 9 g servos is
    # not going to run; asking for 1 m/s here just teaches it to fall over fast.
    lin_vel_x_range = (-0.10, 0.20)
    lin_vel_y_range = (-0.05, 0.05)
    ang_vel_z_range = (-0.8, 0.8)

    # -- observation noise, matched to what an SH3001 actually gives you -----
    gyro_noise_std = 0.05          # rad/s
    accel_noise_std = 0.30         # m/s^2
    gravity_noise_std = 0.02

    #: Physical-parameter randomization. The ranges are wide on purpose: every
    #: quantity randomized here is one that MEASUREMENTS.md still lists as a
    #: guess, so the policy is asked to be robust across the whole plausible
    #: band rather than to one made-up number. Narrow these once you have real
    #: measurements -- wide randomization costs sample efficiency.
    events: EventCfg = EventCfg()

    # -- reward weights -----------------------------------------------------
    rew_lin_vel_xy = 2.0
    rew_ang_vel_z = 1.0
    lin_vel_tol = 0.02             # squared-error width of the tracking rewards
    ang_vel_tol = 0.1
    pen_lin_vel_z = -1.0
    pen_ang_vel_xy = -0.05
    pen_orientation = -2.0
    pen_action_rate = -0.02
    pen_joint_limit = -1.0
    pen_base_contact = -5.0
    rew_alive = 0.5

    # -- gait shaping, only while commanded to move ---------------------------
    # Velocity tracking alone is happy with a three-legged limp. Each leg loses
    # up to pen_idle_leg if it stays planted or lifted past these times.
    pen_idle_leg = -1.0
    max_stance_s = 0.5
    max_swing_s = 0.3
    pen_foot_slip = -0.5           # per m/s of sliding, per foot on the ground

    base_height_target = 0.085     # m, matches the 80 mm stand pose
    pen_base_height = -2.0

    #: terminate if the chassis tips past this many degrees
    tip_over_deg = 60.0


class PidogEnv(DirectRLEnv):
    cfg: PidogEnvCfg

    def __init__(self, cfg: PidogEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene["robot"]
        self._leg_ids, _ = self.robot.find_joints(list(hw.JOINT_NAMES), preserve_order=True)
        self._leg_ids = torch.tensor(self._leg_ids, device=self.device, dtype=torch.long)
        self._other_ids, _ = self.robot.find_joints(["head_.*", "tail_joint"])
        self._other_ids = torch.tensor(self._other_ids, device=self.device, dtype=torch.long)

        self._base_id, _ = self.robot.find_bodies("base_link")

        # simulator-only foot contact, ordered fl, fr, hl, hr
        feet = [f"{leg}_lower_link" for leg in ("fl", "fr", "hl", "hr")]
        self._feet = self.scene["feet"]
        self._feet_sensor_ids, _ = self._feet.find_sensors(feet, preserve_order=True)
        self._feet_body_ids, _ = self.robot.find_bodies(feet, preserve_order=True)
        self._foot_offset = torch.tensor([0.0, 0.0, -hw.FOOT_MM / 1000.0], device=self.device
                                         ).repeat(self.num_envs, 4, 1)

        # standing pose, in URDF joint values, ordered like hw.JOINT_NAMES
        stand = hw.servo_to_urdf_rad(hw.stand_pose_servo_deg(height_mm=80.0))
        self._stand = torch.tensor(stand, device=self.device).repeat(self.num_envs, 1)

        # PHYSICS_DT, not CONTROL_DT: _apply_action steps this once per physics step
        self._servo = ServoChain(self.num_envs, len(hw.JOINT_NAMES), PHYSICS_DT,
                                 cfg.servo, device=self.device)

        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self._prev_action = torch.zeros(self.num_envs, 8, device=self.device)
        #: the angles we last ASKED for -- this, not the true joint state, is
        #: what the real robot can feed back into its own observation.
        self._commanded = self._stand.clone()

        lo = torch.tensor([math.radians(hw.SERVO_LIMIT_DEG[0])], device=self.device)
        hi = torch.tensor([math.radians(hw.SERVO_LIMIT_DEG[1])], device=self.device)
        self._q_lo, self._q_hi = lo, hi

    # -- stepping ---------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_action = self.actions.clone() if hasattr(self, "actions") else actions
        self.actions = actions.clone()
        # residual policy: actions perturb a known-good standing pose rather
        # than commanding absolute angles from scratch
        target = self._stand + self.cfg.action_scale * torch.tanh(self.actions)
        # the driver's own clamp, so sim and robot saturate identically
        self._commanded = torch.clamp(target, self._q_lo, self._q_hi)

    def _apply_action(self) -> None:
        # everything the real command path does to a setpoint before the shaft
        # sees it: latency, calibration offset, gear lash, slew ceiling
        shaft = self._servo.step(self._commanded)
        self.robot.actuators.target_command.set_position_index(
            value=shaft, joint_ids=self._leg_ids)
        # head and tail are held at neutral
        self.robot.actuators.target_command.set_position_index(
            value=torch.zeros(self.num_envs, len(self._other_ids), device=self.device),
            joint_ids=self._other_ids,
        )

    # -- observations -----------------------------------------------------
    def _get_observations(self) -> dict:
        gyro = self.robot.data.root_ang_vel_b.torch
        proj_g = self.robot.data.projected_gravity_b.torch
        # accelerometer: specific force, i.e. linear acceleration minus gravity,
        # expressed in the body frame -- what an SH3001 actually reports
        accel = self.robot.data.body_lin_acc_w.torch[:, self._base_id[0], :]
        accel = quat_apply_inverse(self.robot.data.root_quat_w.torch, accel)

        gyro = gyro + torch.randn_like(gyro) * self.cfg.gyro_noise_std
        accel = accel + torch.randn_like(accel) * self.cfg.accel_noise_std
        proj_g = proj_g + torch.randn_like(proj_g) * self.cfg.gravity_noise_std

        # ---------------------------------------------------------------
        # POLICY OBSERVATION -- deploy-time observable quantities ONLY.
        #   projected gravity      3   (accelerometer tilt, as pidog.py derives
        #                               pitch/roll in _imu_thread)
        #   angular velocity       3   (gyro)
        #   linear acceleration    3   (accelerometer)
        #   velocity command       3   (what the user/joystick asks for)
        #   commanded joint angles 8   (what WE sent, not what the joints did)
        #   previous action        8
        #                         ---
        #                          28
        # Deliberately absent: joint_pos, joint_vel, joint torque, foot contacts,
        # base linear velocity, absolute yaw. See hw.NOT_OBSERVABLE.
        # ---------------------------------------------------------------
        obs = torch.cat([
            proj_g,
            gyro,
            accel * 0.1,
            self._commands,
            (self._commanded - self._stand) / self.cfg.action_scale,
            self.actions,
        ], dim=-1)

        # CRITIC OBSERVATION -- privileged. Only used to fit the value function
        # during training and thrown away at export, so it may cheat freely.
        joint_pos = self.robot.data.joint_pos.torch[:, self._leg_ids]
        joint_vel = self.robot.data.joint_vel.torch[:, self._leg_ids]
        critic = torch.cat([
            obs,
            self.robot.data.root_lin_vel_b.torch,
            joint_pos - self._stand,
            joint_vel * 0.05,
        ], dim=-1)

        return {"policy": obs, "critic": critic}

    # -- simulator-only gait data -----------------------------------------
    def foot_contacts(self):
        """(on ground, touched down this step, load in N), each (num_envs, 4)."""
        ids = self._feet_sensor_ids
        data = self._feet.data
        return (data.current_contact_time.torch[:, ids] > 0.0,
                self._feet.compute_first_contact(self.step_dt).torch[:, ids],
                data.net_normal_forces_w.torch[:, ids].norm(dim=-1))

    def _gait_penalties(self):
        """(idle legs 0-4, summed foot sliding speed), zero when told to stand."""
        c, ids = self.cfg, self._feet_sensor_ids
        stance = self._feet.data.current_contact_time.torch[:, ids]
        swing = self._feet.data.current_air_time.torch[:, ids]
        # ramps from 0 at the limit to 1 at twice the limit
        idle = torch.maximum(stance / c.max_stance_s, swing / c.max_swing_s)
        idle = (idle - 1.0).clamp(0.0, 1.0).sum(dim=1)

        d, b = self.robot.data, self._feet_body_ids
        arm = quat_apply(d.body_link_quat_w.torch[:, b], self._foot_offset)
        foot_vel = d.body_link_lin_vel_w.torch[:, b] + torch.linalg.cross(
            d.body_link_ang_vel_w.torch[:, b], arm)
        slip = (foot_vel[..., :2].norm(dim=-1).clamp(max=1.0) * (stance > 0.0)).sum(dim=1)

        moving = (self._commands[:, :2].norm(dim=1) + 0.1 * self._commands[:, 2].abs()) > 0.03
        return idle * moving, slip * moving

    # -- reward -----------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        lin_err = torch.sum(torch.square(
            self._commands[:, :2] - self.robot.data.root_lin_vel_b.torch[:, :2]), dim=1)
        ang_err = torch.square(
            self._commands[:, 2] - self.robot.data.root_ang_vel_b.torch[:, 2])

        joint_pos = self.robot.data.joint_pos.torch[:, self._leg_ids]
        over = (joint_pos - self._q_hi).clamp(min=0.0) + (self._q_lo - joint_pos).clamp(min=0.0)

        height = self.robot.data.root_pos_w.torch[:, 2]

        idle, slip = self._gait_penalties()
        self.extras["log"] = {"Gait/idle_legs": idle.mean(), "Gait/foot_slip": slip.mean()}

        rew = (
            c.rew_lin_vel_xy * torch.exp(-lin_err / c.lin_vel_tol)
            + c.rew_ang_vel_z * torch.exp(-ang_err / c.ang_vel_tol)
            + c.pen_lin_vel_z * torch.square(self.robot.data.root_lin_vel_b.torch[:, 2])
            + c.pen_ang_vel_xy * torch.sum(
                torch.square(self.robot.data.root_ang_vel_b.torch[:, :2]), dim=1)
            + c.pen_orientation * torch.sum(
                torch.square(self.robot.data.projected_gravity_b.torch[:, :2]), dim=1)
            + c.pen_action_rate * torch.sum(
                torch.square(self.actions - self._prev_action), dim=1)
            + c.pen_joint_limit * torch.sum(over, dim=1)
            + c.pen_base_height * torch.square(height - c.base_height_target)
            + c.pen_idle_leg * idle
            + c.pen_foot_slip * slip
            + c.rew_alive
        )
        return rew * self.step_dt

    # -- termination ------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        # projected_gravity_b[:, 2] is -1 upright, 0 on its side
        tipped = self.robot.data.projected_gravity_b.torch[:, 2] > -math.cos(
            math.radians(self.cfg.tip_over_deg))
        return tipped, timeout

    # -- reset ------------------------------------------------------------
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)

        n = len(env_ids)
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_vel = self.robot.data.default_root_vel.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        self._commands[env_ids, 0] = _rand(self.cfg.lin_vel_x_range, n, self.device)
        self._commands[env_ids, 1] = _rand(self.cfg.lin_vel_y_range, n, self.device)
        self._commands[env_ids, 2] = _rand(self.cfg.ang_vel_z_range, n, self.device)

        self._commanded[env_ids] = self._stand[env_ids]
        self._prev_action[env_ids] = 0.0
        if hasattr(self, "actions"):
            self.actions[env_ids] = 0.0

        # fresh servo characteristics for the new episode
        self._servo.reset(env_ids, position=self._stand[env_ids])


def _rand(rng, n, device):
    lo, hi = rng
    return torch.rand(n, device=device) * (hi - lo) + lo
