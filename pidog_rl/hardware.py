#!/usr/bin/env python3
"""
The single place where "what the real PiDog does" is written down.

Everything here is sourced from sunfounder/pidog and sunfounder/robot-hat, with
the source cited per constant. Both the Isaac Lab training env and the on-robot
deployment bridge import from this module, so the sim action space and the real
`Pidog.legs_move()` call signature cannot drift apart.

Angle conventions
-----------------
"servo angle" = the number you hand to `Pidog.legs_move()`, degrees.
"urdf angle"  = the joint value in urdf/pidog.urdf, radians.

They are the same quantity for LEFT legs and negated for RIGHT legs, because
pidog.py applies `if i % 2 != 0: leg_angle = -leg_angle` in
`legs_angle_calculation`. That sign flip lives here and nowhere else.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Kinematics -- pidog.py, class Pidog structure constants
# ---------------------------------------------------------------------------
LEG_MM = 42.0
FOOT_MM = 76.0
BODY_LENGTH_MM = 117.0
BODY_WIDTH_MM = 98.0

#: hip->foot distance is confined to this band by the triangle inequality;
#: outside it pidog.py's `min(max(cos, -1), 1)` silently saturates.
REACH_MM = (abs(FOOT_MM - LEG_MM), FOOT_MM + LEG_MM)  # (34, 118)

# ---------------------------------------------------------------------------
# Actuation -- robot_hat/robot.py Robot.servo_move, robot_hat/servo.py Servo.angle
# ---------------------------------------------------------------------------
#: Hard clamp inside Servo.angle() before the pulse width is computed. Nothing
#: outside this range can physically be commanded, so it is the joint limit.
SERVO_LIMIT_DEG = (-90.0, 90.0)

#: Robot.max_dps. Commanded moves are slew-rate limited to this.
LEGS_MAX_DPS = 428.0
HEAD_MAX_DPS = 300.0
TAIL_MAX_DPS = 500.0

#: Robot.servo_move interpolates linearly toward the target in 10 ms ticks,
#: writing every servo each tick. So the real command path is a 100 Hz
#: rate-limited ramp, NOT an instantaneous setpoint.
SERVO_INTERP_HZ = 100.0
SERVO_STEP_TIME_S = 0.010

#: Robot.servo_move: total_time_ms = -9.9 * speed + 1000, further stretched if
#: that would exceed max_dps. `speed` is the 0-100 argument to legs_move().
def servo_move_duration_s(speed: float, max_delta_deg: float,
                          max_dps: float = LEGS_MAX_DPS) -> float:
    """How long `Pidog.legs_move(..., speed=speed)` will block, in seconds.

    Reproduces robot_hat.Robot.servo_move's timing exactly. This is the quantity
    that sets the real robot's control period: the leg action thread pops one
    setpoint at a time and this call blocks until the ramp finishes.
    """
    speed = min(100.0, max(0.0, speed))
    total_ms = -9.9 * speed + 1000.0
    if max_delta_deg <= 0:
        return SERVO_STEP_TIME_S
    if (max_delta_deg / total_ms * 1000.0) > max_dps:
        total_ms = max_delta_deg / max_dps * 1000.0
    return total_ms / 1000.0


#: Stall torque. NOT measured -- inferred from robot_hat's "60des/0.14s @4.8V"
#: comment on max_dps, which is the 9g micro-servo class (SG90/MG90S and
#: clones, ~1.8-2.2 kg*cm). See urdf_description/MEASUREMENTS.md row 11.
SERVO_STALL_TORQUE_NM = 0.20

# ---------------------------------------------------------------------------
# Sensing -- pidog.py _imu_thread
# ---------------------------------------------------------------------------
#: The IMU thread sleeps 0.05 s between SH3001 reads. You can read `accData` at
#: any time but it only becomes *fresh* at 20 Hz, which caps the useful policy
#: rate. There is no magnetometer, so absolute yaw is not observable.
IMU_HZ = 20.0

#: SH3001 raw accelerometer counts per g, from the calibration in _imu_thread
#: (`imu_acc_offset[0] = -16384 - mean(ax)` pins 1g to 16384 counts).
IMU_ACC_COUNTS_PER_G = 16384.0

#: What the robot can actually sense. Deliberately short: there are no joint
#: encoders and no torque sensing on PiDog, so a policy may not observe joint
#: positions or velocities -- only the angles it *asked* for.
OBSERVABLE = ("accelerometer", "gyroscope", "commanded_joint_angles", "ultrasonic_range")
NOT_OBSERVABLE = ("joint_position", "joint_velocity", "joint_torque",
                  "foot_contact", "base_linear_velocity", "absolute_yaw")

# ---------------------------------------------------------------------------
# Joint ordering and the left/right sign flip
# ---------------------------------------------------------------------------
#: pidog.py DEFAULT_LEGS_PINS = [2, 3, 7, 8, 0, 1, 10, 11], commented
#: "Left Front, Left Front, Right Front, Right Front, Left Hind, Left Hind,
#:  Right Hind, Right Hind" -- i.e. (hip, knee) pairs in this leg order.
LEGS_PINS = (2, 3, 7, 8, 0, 1, 10, 11)
HEAD_PINS = (4, 6, 5)   # yaw, roll, pitch
TAIL_PIN = (9,)

#: Canonical action/observation ordering. Identical to the list `legs_move()`
#: expects, so a policy output vector can be passed straight through.
JOINT_NAMES = (
    "fl_hip_joint", "fl_knee_joint",
    "fr_hip_joint", "fr_knee_joint",
    "hl_hip_joint", "hl_knee_joint",
    "hr_hip_joint", "hr_knee_joint",
)

#: +1 for left legs, -1 for right. Applied by `legs_angle_calculation` as
#: `if i % 2 != 0` over leg index (0=LF, 1=RF, 2=LH, 3=RH).
LEG_SIGN = (1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0)

HEAD_LIMITS_DEG = {"yaw": (-90.0, 90.0), "roll": (-70.0, 70.0), "pitch": (-45.0, 30.0)}
HEAD_PITCH_OFFSET_DEG = 45.0


def urdf_to_servo_deg(urdf_rad):
    """URDF joint values (rad, 8-vector in JOINT_NAMES order) -> servo angles
    (deg) ready for `Pidog.legs_move()`."""
    return [math.degrees(q) * s for q, s in zip(urdf_rad, LEG_SIGN)]


def servo_to_urdf_rad(servo_deg):
    """Inverse of :func:`urdf_to_servo_deg`."""
    return [math.radians(a) * s for a, s in zip(servo_deg, LEG_SIGN)]


def clamp_servo_deg(servo_deg):
    """Apply the driver's own clamp, so sim and robot agree on what a
    saturated command does."""
    lo, hi = SERVO_LIMIT_DEG
    return [min(hi, max(lo, a)) for a in servo_deg]


# ---------------------------------------------------------------------------
# The IK, for generating reference poses / a scripted baseline to beat
# ---------------------------------------------------------------------------
def coord_to_servo(y_rear_mm: float, z_down_mm: float, right: bool = False):
    """pidog.py's coord2polar + legs_angle_calculation for a single leg.

    y_rear_mm: foot offset REARWARD of the hip (see README on why +y is rear)
    z_down_mm: hip height above the foot
    Returns (hip_deg, knee_deg) as servo angles.
    """
    u = math.hypot(y_rear_mm, z_down_mm)
    c1 = min(max((FOOT_MM**2 + LEG_MM**2 - u**2) / (2 * FOOT_MM * LEG_MM), -1), 1)
    beta = math.acos(c1)
    c2 = min(max((LEG_MM**2 + u**2 - FOOT_MM**2) / (2 * LEG_MM * u), -1), 1)
    alpha = math.acos(c2) + math.atan2(y_rear_mm, z_down_mm)
    hip, knee = math.degrees(alpha), math.degrees(beta) - 90.0
    return (-hip, -knee) if right else (hip, knee)


def stand_pose_servo_deg(height_mm: float = 80.0, barycenter_mm: float = 0.0):
    """A neutral standing pose, in the same shape as actions_dictionary.stand.

    Useful as the episode reset pose and as the offset the policy's actions are
    added to. Heights below REACH_MM[0] are unreachable -- see README.
    """
    if not REACH_MM[0] < height_mm < REACH_MM[1]:
        raise ValueError(
            f"body height {height_mm} mm is outside the reachable band {REACH_MM}; "
            "pidog.py would silently return a saturated pose here"
        )
    out = []
    for i, (y, z) in enumerate([(barycenter_mm, height_mm), (barycenter_mm, height_mm),
                                (barycenter_mm + 20, height_mm - 5),
                                (barycenter_mm + 20, height_mm - 5)]):
        out.extend(coord_to_servo(y, z, right=(i % 2 != 0)))
    return out
