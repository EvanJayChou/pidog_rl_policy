#!/usr/bin/env python3
"""
Generates pidog.urdf from parametric dimensions.

Source of truth for LEG, FOOT, BODY_LENGTH, BODY_WIDTH:
  sunfounder/pidog, pidog/pidog.py, class Pidog structure constants.
All other dimensions (body box size, link thickness/radius, masses) are
ESTIMATES marked clearly below -- replace with real measurements/weights
before trusting sim-to-real transfer.

Convention: ROS standard, x-forward, y-left, z-up. Meters (URDF native unit).
"""

import math

# ---------------------------------------------------------------------------
# GROUND-TRUTH constants (from pidog.py, converted mm -> m)
# ---------------------------------------------------------------------------
LEG = 0.042          # upper leg link length (hip -> knee), was `LEG` in pidog.py
FOOT = 0.076         # lower leg link length (knee -> foot), was `FOOT` in pidog.py
BODY_LENGTH = 0.117  # front-back hip spread
BODY_WIDTH = 0.098   # left-right hip spread

HEAD_PITCH_OFFSET_DEG = 45
HEAD_YAW_LIMIT = (-90, 90)
HEAD_ROLL_LIMIT = (-70, 70)
HEAD_PITCH_LIMIT = (-45, 30)

# Servo speed ceilings, degrees/sec, from pidog.py (HEAD_DPS/LEGS_DPS/TAIL_DPS).
LEGS_DPS = 428
HEAD_DPS = 300
TAIL_DPS = 500

# ---------------------------------------------------------------------------
# DERIVED constants -- not guessed, not literally in pidog.py either.
# Produced by derive_joint_limits.py; re-run it to reproduce the derivation.
# ---------------------------------------------------------------------------
# KNEE: the triangle inequality on LEG/FOOT bounds the hip->foot distance u to
# [|FOOT-LEG|, FOOT+LEG] = [34, 118] mm. Over that band the knee's interior
# angle beta = acos((FOOT^2+LEG^2-u^2)/(2*FOOT*LEG)) sweeps exactly [0, 180]
# deg, and acos's [0, pi] codomain pins the IK to one knee-bend branch. The
# servo command is foot_angle = beta - 90, hence:
KNEE_LIMIT_DEG = (-90, 90)

# HIP: NOT bounded by the triangle inequality at all. alpha = angle2 +
# atan2(y, z); angle2 is bounded but atan2 is the free direction to the foot,
# so every alpha is IK-reachable. The binding constraint is the driver:
# robot_hat.Servo.angle() hard-clamps every command to [-90, 90] deg before
# converting it to a pulse width. (The old +-70 placeholder would have clipped
# the shipped `sit` pose, which commands +-80 deg hips.)
HIP_LIMIT_DEG = (-90, 90)

# TAIL: no geometry constants exist upstream; the same driver clamp applies.
TAIL_LIMIT_DEG = (-90, 90)

# Mechanical zero offset of the knee. Servo foot_angle 0 corresponds to
# beta = 90 deg, i.e. shin perpendicular to thigh -- NOT to a straight leg.
# Folded into knee_joint's origin rotation exactly the way HEAD_PITCH_OFFSET
# is folded into head_pitch_joint's, so URDF angle 0 == Python API angle 0.
KNEE_ZERO_OFFSET_DEG = -90

# Leg joint axis +Y: rotating about +Y pitches the limb REARWARD (-x) out of
# its parent's -z, which is the direction a positive servo angle actually
# moves the limb. (pidog's IK measures alpha positive toward +y in its own
# frame, and +y there is REARWARD: in walk.py, every stance leg advances by
# `+step_down_length * fb` with fb=+1 for FORWARD, so a planted foot slides
# rearward-relative-to-hip while the body goes forward. Cross-checked against
# BODY_STRUCT, whose front-leg rows sit at -BODY_LENGTH/2.)
# With this axis and the knee offset above, the URDF joint value equals the
# pidog servo angle 1:1 for LEFT legs -- verified to 4e-14 mm by the FK
# round-trip in derive_joint_limits.py. Right legs take the sign flip in the
# controller, matching pidog.py's `if i % 2 != 0: leg_angle = -leg_angle`.
LEG_JOINT_AXIS = "0 1 0"

# ---------------------------------------------------------------------------
# ESTIMATED constants -- REPLACE THESE with real measurements/weights.
# Flagged with "# EST" on every line that uses a guessed number.
# ---------------------------------------------------------------------------
BODY_BOX = (0.145, 0.100, 0.045)   # EST: (x, y, z) main chassis box, meters
BODY_MASS = 0.320                    # EST: kg, guessed from acrylic + HAT + battery + Pi
BODY_COM = (0.0, 0.0, 0.0)           # EST: m, COM offset from body-box centre. The
                                     # battery and Pi are NOT centred on the real
                                     # robot, so this is the single most wrong-by-
                                     # default number in the file. See MEASUREMENTS.md.
LEG_LINK_RADIUS = 0.006              # EST: m, visual/collision cylinder radius for leg links
LEG_LINK_MASS = 0.020                # EST: kg, per leg link (servo horn + bracket + acrylic)
FOOT_RADIUS = 0.008                  # EST: m, foot contact sphere
FOOT_MASS = 0.005                    # EST: kg, rubber foot cap
HEAD_LINK_LEN = 0.035                # EST: m, neck->head segment offset per axis
HEAD_MASS = 0.060                    # EST: kg, includes camera + ultrasonic + servos
TAIL_LEN = 0.040                     # EST: m
TAIL_MASS = 0.010                    # EST: kg

# EST, but no longer arbitrary. robot_hat's Robot.max_dps carries the comment
# "genally in 4.8V : 60des/0.14s" -- that is the standard spec line of a 9g-class
# micro servo (SG90 / MG90S and clones), whose stall torque at 4.8 V is roughly
# 1.8-2.2 kg*cm = 0.18-0.22 N*m. The previous 1.0 N*m placeholder was ~5x too
# strong, which would let a sim policy learn moves the real servos cannot hold.
# Confirm by reading the model number off a physical servo -- see MEASUREMENTS.md.
JOINT_EFFORT = 0.20  # EST: N*m stall torque, inferred from the 60deg/0.14s @4.8V class
LEG_VELOCITY = math.radians(LEGS_DPS)    # rad/s, from pidog.py LEGS_DPS
HEAD_VELOCITY = math.radians(HEAD_DPS)   # rad/s, from pidog.py HEAD_DPS
TAIL_VELOCITY = math.radians(TAIL_DPS)   # rad/s, from pidog.py TAIL_DPS

LEGS = [
    ("fl", BODY_LENGTH / 2, BODY_WIDTH / 2, "left"),
    ("fr", BODY_LENGTH / 2, -BODY_WIDTH / 2, "right"),
    ("hl", -BODY_LENGTH / 2, BODY_WIDTH / 2, "left"),
    ("hr", -BODY_LENGTH / 2, -BODY_WIDTH / 2, "right"),
]


def _inertial(mass, ixx, iyy, izz, com=(0, 0, 0)):
    """Emit an <inertial> block.

    The <origin> is NOT optional here. A URDF <inertial> with no origin puts the
    link's centre of mass at the LINK FRAME origin, which for every link in this
    robot is its parent joint -- not where the geometry actually is. Leaving it
    out silently models each leg segment as a point mass at its own pivot, which
    zeroes out the swing inertia the policy has to learn to fight.
    """
    cx, cy, cz = com
    return f'''<inertial>
        <origin xyz="{cx:.6f} {cy:.6f} {cz:.6f}" rpy="0 0 0"/>
        <mass value="{mass}"/>
        <inertia ixx="{ixx:.8f}" ixy="0" ixz="0" iyy="{iyy:.8f}" iyz="0" izz="{izz:.8f}"/>
      </inertial>'''


def inertial_box(mass, x, y, z, com=(0, 0, 0)):
    ixx = (1 / 12) * mass * (y**2 + z**2)
    iyy = (1 / 12) * mass * (x**2 + z**2)
    izz = (1 / 12) * mass * (x**2 + y**2)
    return _inertial(mass, ixx, iyy, izz, com)


def inertial_cylinder(mass, radius, length, com=(0, 0, 0)):
    """Cylinder inertia about its own centre, symmetry axis along local Z
    (URDF's <cylinder> convention)."""
    ixx = (1 / 12) * mass * (3 * radius**2 + length**2)
    izz = 0.5 * mass * radius**2
    return _inertial(mass, ixx, ixx, izz, com)


def inertial_sphere(mass, radius, com=(0, 0, 0)):
    i = (2 / 5) * mass * radius**2
    return _inertial(mass, i, i, i, com)


def leg_links_joints(name, hip_x, hip_y, side):
    """
    name: 'fl','fr','hl','hr'
    hip_x, hip_y: hip mount position relative to base_link origin
    side: 'left' or 'right' (affects nothing in geometry, kept for clarity/labels)

    Chain: base_link -> {name}_hip_joint -> {name}_upper_link
                      -> {name}_knee_joint -> {name}_lower_link -> {name}_foot_link (fixed)
    Both hip and knee rotate about local +Y (pitch, +q = rearward), consistent
    across all 4 legs. Limits and the knee's 90 deg zero offset come from
    derive_joint_limits.py; with them, URDF joint value == pidog servo angle
    1:1 for LEFT legs. Left/right servo-command sign flip is a CONTROLLER
    concern (matches pidog.py's `if i % 2 != 0: leg_angle = -leg_angle`), not
    a URDF joint-axis difference.
    """
    hip_lo, hip_hi = [math.radians(x) for x in HIP_LIMIT_DEG]
    knee_lo, knee_hi = [math.radians(x) for x in KNEE_LIMIT_DEG]
    xml = []

    # hip joint: base_link -> upper_link, positioned at hip mount point, hangs down -Z
    xml.append(f'''
  <joint name="{name}_hip_joint" type="revolute">
    <parent link="base_link"/>
    <child link="{name}_upper_link"/>
    <origin xyz="{hip_x} {hip_y} 0" rpy="0 0 0"/>
    <axis xyz="{LEG_JOINT_AXIS}"/>
    <limit lower="{hip_lo:.4f}" upper="{hip_hi:.4f}" effort="{JOINT_EFFORT}" velocity="{LEG_VELOCITY:.4f}"/>
  </joint>

  <link name="{name}_upper_link">
    <visual>
      <origin xyz="0 0 {-LEG/2}" rpy="0 0 0"/>
      <geometry><cylinder radius="{LEG_LINK_RADIUS}" length="{LEG}"/></geometry>
      <material name="dark_grey"/>
    </visual>
    <collision>
      <origin xyz="0 0 {-LEG/2}" rpy="0 0 0"/>
      <geometry><cylinder radius="{LEG_LINK_RADIUS}" length="{LEG}"/></geometry>
    </collision>
    {inertial_cylinder(LEG_LINK_MASS, LEG_LINK_RADIUS, LEG, com=(0, 0, -LEG/2))}
  </link>''')

    # knee joint: upper_link -> lower_link, at bottom of upper link.
    # KNEE_ZERO_OFFSET_DEG in the origin rpy puts the shin perpendicular to the
    # thigh at joint value 0, which is where servo foot_angle 0 actually sits
    # (beta = 90 deg), NOT at a straight leg.
    xml.append(f'''
  <joint name="{name}_knee_joint" type="revolute">
    <parent link="{name}_upper_link"/>
    <child link="{name}_lower_link"/>
    <origin xyz="0 0 {-LEG}" rpy="0 {math.radians(KNEE_ZERO_OFFSET_DEG):.9f} 0"/>
    <axis xyz="{LEG_JOINT_AXIS}"/>
    <limit lower="{knee_lo:.4f}" upper="{knee_hi:.4f}" effort="{JOINT_EFFORT}" velocity="{LEG_VELOCITY:.4f}"/>
  </joint>

  <link name="{name}_lower_link">
    <visual>
      <origin xyz="0 0 {-FOOT/2}" rpy="0 0 0"/>
      <geometry><cylinder radius="{LEG_LINK_RADIUS*0.8}" length="{FOOT}"/></geometry>
      <material name="light_grey"/>
    </visual>
    <collision>
      <origin xyz="0 0 {-FOOT/2}" rpy="0 0 0"/>
      <geometry><cylinder radius="{LEG_LINK_RADIUS*0.8}" length="{FOOT}"/></geometry>
    </collision>
    {inertial_cylinder(LEG_LINK_MASS, LEG_LINK_RADIUS*0.8, FOOT, com=(0, 0, -FOOT/2))}
  </link>''')

    # foot: fixed joint, contact point at bottom of lower link
    xml.append(f'''
  <joint name="{name}_foot_joint" type="fixed">
    <parent link="{name}_lower_link"/>
    <child link="{name}_foot_link"/>
    <origin xyz="0 0 {-FOOT}" rpy="0 0 0"/>
  </joint>

  <link name="{name}_foot_link">
    <visual>
      <geometry><sphere radius="{FOOT_RADIUS}"/></geometry>
      <material name="black"/>
    </visual>
    <collision>
      <geometry><sphere radius="{FOOT_RADIUS}"/></geometry>
    </collision>
    {inertial_sphere(FOOT_MASS, FOOT_RADIUS)}
  </link>''')

    return "\n".join(xml)


def head_chain():
    """
    neck_base -> head_yaw_joint -> yaw_link -> head_roll_joint -> roll_link
              -> head_pitch_joint -> head_link

    HEAD_PITCH_OFFSET_DEG (45) is the mechanical zero offset baked into the
    Python driver (`_angles[2] += self.HEAD_PITCH_OFFSET`). Represented here
    as a fixed joint origin rotation so that URDF joint angle 0 == Python API
    angle 0 (i.e. "looking level"), matching the driver's convention.
    """
    yaw_lo, yaw_hi = [math.radians(x) for x in HEAD_YAW_LIMIT]
    roll_lo, roll_hi = [math.radians(x) for x in HEAD_ROLL_LIMIT]
    pitch_lo, pitch_hi = [math.radians(x) for x in HEAD_PITCH_LIMIT]

    return f'''
  <joint name="neck_fixed_joint" type="fixed">
    <parent link="base_link"/>
    <child link="neck_base_link"/>
    <origin xyz="{BODY_LENGTH/2 + 0.01} 0 0.015" rpy="0 0 0"/>
  </joint>

  <link name="neck_base_link">
    <inertial><mass value="0.001"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7"/></inertial>
  </link>

  <joint name="head_yaw_joint" type="revolute">
    <parent link="neck_base_link"/>
    <child link="head_yaw_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="{yaw_lo:.4f}" upper="{yaw_hi:.4f}" effort="{JOINT_EFFORT}" velocity="{HEAD_VELOCITY:.4f}"/>
  </joint>
  <link name="head_yaw_link">
    <inertial><mass value="0.005"/><inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>
  </link>

  <joint name="head_roll_joint" type="revolute">
    <parent link="head_yaw_link"/>
    <child link="head_roll_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="{roll_lo:.4f}" upper="{roll_hi:.4f}" effort="{JOINT_EFFORT}" velocity="{HEAD_VELOCITY:.4f}"/>
  </joint>
  <link name="head_roll_link">
    <inertial><mass value="0.005"/><inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>
  </link>

  <!-- HEAD_PITCH_OFFSET_DEG ({HEAD_PITCH_OFFSET_DEG} deg) folded in here so joint angle 0 = level -->
  <joint name="head_pitch_joint" type="revolute">
    <parent link="head_roll_link"/>
    <child link="head_link"/>
    <origin xyz="0 0 0" rpy="0 {math.radians(HEAD_PITCH_OFFSET_DEG):.4f} 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="{pitch_lo:.4f}" upper="{pitch_hi:.4f}" effort="{JOINT_EFFORT}" velocity="{HEAD_VELOCITY:.4f}"/>
  </joint>

  <link name="head_link">
    <visual>
      <origin xyz="{HEAD_LINK_LEN/2} 0 0" rpy="0 0 0"/>
      <geometry><box size="{HEAD_LINK_LEN} 0.05 0.04"/></geometry>
      <material name="dark_grey"/>
    </visual>
    <collision>
      <origin xyz="{HEAD_LINK_LEN/2} 0 0" rpy="0 0 0"/>
      <geometry><box size="{HEAD_LINK_LEN} 0.05 0.04"/></geometry>
    </collision>
    {inertial_box(HEAD_MASS, HEAD_LINK_LEN, 0.05, 0.04, com=(HEAD_LINK_LEN/2, 0, 0))}
  </link>'''


def tail_chain():
    return f'''
  <joint name="tail_joint" type="revolute">
    <parent link="base_link"/>
    <child link="tail_link"/>
    <origin xyz="{-BODY_LENGTH/2 - 0.01} 0 0.02" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="{math.radians(TAIL_LIMIT_DEG[0]):.4f}" upper="{math.radians(TAIL_LIMIT_DEG[1]):.4f}" effort="{JOINT_EFFORT}" velocity="{TAIL_VELOCITY:.4f}"/>
  </joint>

  <link name="tail_link">
    <visual>
      <origin xyz="{-TAIL_LEN/2} 0 0" rpy="0 0 0"/>
      <geometry><cylinder radius="0.004" length="{TAIL_LEN}"/></geometry>
      <material name="black"/>
    </visual>
    <collision>
      <origin xyz="{-TAIL_LEN/2} 0 0" rpy="0 0 0"/>
      <geometry><cylinder radius="0.004" length="{TAIL_LEN}"/></geometry>
    </collision>
    {inertial_cylinder(TAIL_MASS, 0.004, TAIL_LEN, com=(-TAIL_LEN/2, 0, 0))}
  </link>'''


def build_urdf():
    parts = []
    parts.append('<?xml version="1.0"?>')
    parts.append('<robot name="pidog">')

    parts.append('''
  <material name="dark_grey"><color rgba="0.2 0.2 0.2 1"/></material>
  <material name="light_grey"><color rgba="0.6 0.6 0.6 1"/></material>
  <material name="black"><color rgba="0.05 0.05 0.05 1"/></material>
  <material name="body_blue"><color rgba="0.1 0.3 0.6 1"/></material>
''')

    # base_link (floating base) -- x=forward, y=left, z=up, origin at body center
    parts.append(f'''
  <link name="base_link">
    <visual>
      <geometry><box size="{BODY_BOX[0]} {BODY_BOX[1]} {BODY_BOX[2]}"/></geometry>
      <material name="body_blue"/>
    </visual>
    <collision>
      <geometry><box size="{BODY_BOX[0]} {BODY_BOX[1]} {BODY_BOX[2]}"/></geometry>
    </collision>
    {inertial_box(BODY_MASS, *BODY_BOX, com=BODY_COM)}
  </link>''')

    for name, hip_x, hip_y, side in LEGS:
        parts.append(leg_links_joints(name, hip_x, hip_y, side))

    parts.append(head_chain())
    parts.append(tail_chain())

    parts.append('\n</robot>')
    return "\n".join(parts)


if __name__ == "__main__":
    urdf = build_urdf()
    out_path = "urdf/pidog.urdf"
    with open(out_path, "w") as f:
        f.write(urdf)
    print(f"Wrote {out_path} ({len(urdf)} bytes)")