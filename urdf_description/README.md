# pidog_description — status

## Files
- `generate_urdf.py` — single source of truth. Edit the constants block, re-run,
  never hand-edit `urdf/pidog.urdf`.
- `derive_joint_limits.py` — reproduces pidog.py's IK math and derives the
  hip/knee limits + the URDF joint convention. Run it to reproduce the
  derivation; it self-checks with an FK round-trip.
- `validate_urdf.py` — loads the URDF in MuJoCo, checks counts and limits,
  cross-checks MuJoCo's FK against pidog.py's IK, and renders
  `urdf/pidog_pose.png`.

## Verified against pidog.py source (ground truth)
- LEG = 42mm, FOOT = 76mm (leg link lengths)
- BODY_LENGTH = 117mm, BODY_WIDTH = 98mm (hip mount rectangle)
- Leg topology: 2 DOF/leg, both revolute about local Y (hip pitch, knee pitch),
  planar sagittal-only — no hip abduction axis exists in hardware
- Head: 3 DOF serial yaw->roll->pitch, HEAD_PITCH_OFFSET=45deg baked into
  joint origin so URDF angle 0 == Python API angle 0
- Head joint limits: yaw +-90, roll +-70, pitch -45/+30 (software limits from
  pidog.py; NOT verified as hard mechanical stops)
- Servo velocity ceilings: LEGS_DPS=428, HEAD_DPS=300, TAIL_DPS=500 deg/s,
  converted to rad/s for the URDF `velocity` fields
- Tail: 1 DOF revolute
- Total: 12 revolute joints = 12 physical servos. Matches spec.

## DERIVED — not in pidog.py verbatim, but not guessed either
Run `derive_joint_limits.py` to reproduce all of this.

- **Knee limit = +-90 deg.** The triangle inequality on LEG/FOOT confines the
  hip->foot distance u to [34, 118] mm. Over that band the knee's interior angle
  beta = acos((FOOT^2+LEG^2-u^2)/(2*FOOT*LEG)) sweeps exactly [0, 180] deg, and
  acos's [0, pi] codomain pins the IK to one knee-bend branch (the knee never
  inverts). The servo command is foot_angle = beta - 90, so the envelope is
  exactly +-90 deg. The old placeholder happened to be the same number, but for
  the wrong reason and against the wrong zero — see the knee offset below.
- **Hip limit = +-90 deg.** The triangle inequality does *not* bound the hip:
  alpha = angle2 + atan2(y, z), and atan2 is the free direction to the foot, so
  every alpha is IK-reachable. The binding constraint is the driver —
  `robot_hat.Servo.angle()` hard-clamps every command to [-90, 90] deg before
  converting it to a pulse width. The old +-70 placeholder was too tight: the
  shipped `sit` pose commands +-80 deg hips.
- **Knee zero offset = -90 deg**, folded into `*_knee_joint`'s origin rpy the
  same way HEAD_PITCH_OFFSET is folded into `head_pitch_joint`'s. Servo
  foot_angle 0 means beta = 90 deg, i.e. shin *perpendicular* to thigh, NOT a
  straight leg. Without this the URDF's +-90 knee range would have covered
  beta in [90, 270] — forbidding half the real fold range while permitting
  90 deg of impossible hyperextension.
- **Leg joint axis = +Y (positive q swings the limb rearward).** pidog measures
  alpha positive toward +y in its own frame, and +y there is REARWARD: in
  `walk.py`, every stance leg advances by `+step_down_length * fb` with fb=+1
  for FORWARD, so a planted foot slides rearward relative to its hip while the
  body moves forward. Cross-checked against BODY_STRUCT (front-leg rows sit at
  -BODY_LENGTH/2) and Walk.LEG_POSITION_OFFSETS. Getting this backwards would
  have made the sim robot walk the opposite way from the real one.
- **Consequence:** URDF joint value == pidog servo angle 1:1 for LEFT legs, to
  1.6e-8 mm through MuJoCo's own FK. Right legs take the sign flip in the
  controller, matching `if i % 2 != 0: leg_angle = -leg_angle`.
- **Tail limit = +-90 deg**, from the same driver clamp (no geometry constants
  exist upstream).

## Upstream quirk worth knowing
`actions_dictionary.set_height()` admits 20–95 mm, but any height below
u_min = 34 mm is outside the reachable band. pidog.py does not raise there — the
`min(max(cos_angle, -1), 1)` clamps make it silently return a saturated pose
(alpha = 233 deg at h=20), which the servo driver then clips to 90 deg. The sim
should simply never command body heights below ~40 mm.

## ESTIMATED — needs real measurement before trusting sim-to-real
- Body box dimensions (145x100x45mm) — eyeballed from assembly PDF, not measured
- All masses (body 320g, leg links 20g each, head 60g, tail 10g) — guessed,
  not weighed
- All inertia tensors — computed from estimated masses + estimated primitive
  shapes (box/cylinder/sphere formulas), not from real geometry
- Link visual radii — arbitrary, cosmetic only, don't affect physics much
  except through the (also estimated) mass distribution
- Joint effort limits — placeholder 1.0 N*m, not from a servo datasheet
- neck and tail mount offsets relative to body — estimated from assembly PDF
  layout, not measured

## Next steps to close the gap
1. Weigh the body assembly (Pi + HAT + battery + plates) on a kitchen scale
   -> replace BODY_MASS
2. Weigh one leg (2 acrylic links + 2 servos) -> replace LEG_LINK_MASS
3. Calipers on body box footprint -> replace BODY_BOX
4. Pull servo model number off the physical unit, get stall torque from
   datasheet -> replace JOINT_EFFORT
