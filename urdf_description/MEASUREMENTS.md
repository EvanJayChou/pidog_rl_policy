# Measurement worksheet — closing the Task 2 gap

Every row below is a number the URDF currently guesses. Fill in the "measured"
column, hand me the table, and I'll update the constants in `generate_urdf.py`
and regenerate. Ordered by how much each one actually moves the sim-to-real
needle, most important first.

Current estimated total mass: **581 g**. If your measured total lands far from
that, the inertia tensors are all off by the same ratio, so weigh things first.

---

## Tier 1 — these dominate the dynamics

| # | Measure | How | Feeds | Current guess |
|---|---------|-----|-------|---------------|
| 1 | Whole robot, assembled, battery in | kitchen scale | sanity check on the sum | 581 g |
| 2 | Body assembly alone (Pi + HAT + battery + plates, legs and head off if practical; otherwise #1 − 8×#3 − #5) | kitchen scale | `BODY_MASS` | 320 g |
| 3 | One upper leg link (thigh: acrylic + its servo + horn) | kitchen scale | `LEG_LINK_MASS` | 20 g |
| 4 | One lower leg link (shin + foot cap) | kitchen scale | `LEG_LINK_MASS` (currently one constant for both — give me both numbers and I'll split it) | 20 g |
| 5 | Head assembly (camera + ultrasonic + 3 servos) | kitchen scale | `HEAD_MASS` | 60 g |
| 6 | **Balance point of the body alone**, fore-aft: rest the chassis across a pencil/ruler edge and find where it balances; report the distance from the midpoint between the front and hind hip axes, `+` = toward the head | ruler | `BODY_COM` x | 0 mm (almost certainly wrong — the battery and Pi are not centred) |

Row 6 is the one I'd least like to keep guessing. A centre of mass that is 15 mm
off fore-aft changes which legs carry load, which changes the gait the policy
converges on, and it costs you thirty seconds with a pencil.

## Tier 2 — geometry

| # | Measure | How | Feeds | Current guess |
|---|---------|-----|-------|---------------|
| 7 | Chassis bounding box: length × width × height of the main body, excluding legs and head | calipers or ruler | `BODY_BOX` | 145 × 100 × 45 mm |
| 8 | Head pivot position: horizontal distance from the front hip axis forward to the neck yaw axis, and its height above the hip axis plane | ruler | `neck_fixed_joint` origin | +68.5 mm, +15 mm |
| 9 | Tail pivot position: same two numbers, rearward from the hind hip axis | ruler | `tail_joint` origin | −68.5 mm, +20 mm |
| 10 | Foot contact radius (rubber cap) | calipers | `FOOT_RADIUS` | 8 mm |

## Tier 3 — actuation

| # | Measure | How | Feeds | Current guess |
|---|---------|-----|-------|---------------|
| 11 | **Servo model number** — read the label off one leg servo | eyes | `JOINT_EFFORT` (stall torque from its datasheet) | 0.20 N·m, inferred from robot_hat's "60deg/0.14s @ 4.8V" comment, i.e. the 9g micro-servo class |
| 12 | Battery pack nominal voltage (6 V NiMH? 2S li-ion?) | label | scales the stall torque — servo torque specs are quoted per voltage | assumed 4.8 V |

Row 11 matters more than it looks. The URDF shipped with a 1.0 N·m effort limit,
which is roughly five times what a 9 g servo can hold. A policy trained against
that will learn to hold poses the real robot collapses out of.

---

## What is already sourced and does NOT need measuring

Don't spend time on these — they come from `pidog.py` / `robot_hat` and are exact:

- link lengths (LEG 42 mm, FOOT 76 mm), hip mount rectangle (117 × 98 mm)
- all 12 joint limits (see README's DERIVED section)
- servo slew rate 428 °/s, head 300 °/s, tail 500 °/s
- the 45° head-pitch offset and the 90° knee zero offset
- IMU update rate (20 Hz) and the servo command interpolation rate (100 Hz)
