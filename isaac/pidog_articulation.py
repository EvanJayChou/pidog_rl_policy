#!/usr/bin/env python3
"""
Isaac Lab articulation config for PiDog.

Everything numeric here traces back to pidog_rl.hardware, which in turn cites
pidog.py / robot_hat. Nothing is invented at this layer.
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from pidog_rl import hardware as hw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Written by convert_urdf_to_usd.py; the importer picks the <name>/<name>.usda layout.
PIDOG_USD = os.path.join(REPO, "assets", "pidog", "pidog.usda")

#: Neutral standing pose in URDF joint values (rad), keyed by joint name.
#: 80 mm body height is comfortably inside the 34-118 mm reachable band.
_STAND_SERVO = hw.stand_pose_servo_deg(height_mm=80.0)
STAND_JOINT_POS = {
    name: q for name, q in zip(hw.JOINT_NAMES, hw.servo_to_urdf_rad(_STAND_SERVO))
}

PIDOG_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PIDOG_USD,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=PhysxArticulationCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # PiDog is small: hips sit ~85 mm up when standing at an 80 mm body
        # height. Spawning higher than that just wastes the first half-second
        # of every episode on a drop.
        pos=(0.0, 0.0, 0.095),
        joint_pos={
            **STAND_JOINT_POS,
            "head_yaw_joint": 0.0,
            "head_roll_joint": 0.0,
            "head_pitch_joint": 0.0,
            "tail_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # The 8 leg servos: the only joints the policy drives.
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_knee_joint"],
            # From robot_hat's 60deg/0.14s @4.8V class. ESTIMATED until the
            # servo model number is read off the hardware -- MEASUREMENTS.md #11.
            actuator_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            joint_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            actuator_velocity_limit=math.radians(hw.LEGS_MAX_DPS),
            # A hobby servo is a position source with a stiff internal P loop.
            # These are the nominal values; PidogEnv randomizes them per episode
            # because they are not measured.
            stiffness=2.0,
            damping=0.05,
        ),
        # Head and tail exist in the articulation (they carry real mass that
        # affects the dynamics) but are held at their neutral pose rather than
        # being actions. Add them to the action space later if you want the
        # policy to use the head as a counterweight.
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_.*"],
            actuator_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            joint_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            actuator_velocity_limit=math.radians(hw.HEAD_MAX_DPS),
            stiffness=2.0,
            damping=0.05,
        ),
        "tail": ImplicitActuatorCfg(
            joint_names_expr=["tail_joint"],
            actuator_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            joint_effort_limit=hw.SERVO_STALL_TORQUE_NM,
            actuator_velocity_limit=math.radians(hw.TAIL_MAX_DPS),
            stiffness=1.0,
            damping=0.02,
        ),
    },
)
