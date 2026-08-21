# Isaac Lab training environment — PiDog flat-terrain locomotion

> **This machine cannot run any of this.** Isaac Sim requires an NVIDIA RTX GPU
> (RT cores, driver ≥ 535). This box reports *Intel Iris Xe Graphics* and a
> Parsec virtual display adapter — no NVIDIA hardware — and Isaac Sim / Isaac Lab
> are not installed in any of the conda envs. Everything below is written to run
> on an RTX box or a cloud instance (AWS `g5`/`g6`, Lambda, Nvidia OVX). The
> sim-agnostic layer in `pidog_rl/` and the MuJoCo URDF validation *do* run
> locally, and are tested. Nothing in this directory has been executed against a
> live Isaac Lab install, so treat the API surface as unverified — see
> "Version drift" at the bottom.

## Layout

| File | What it is |
|---|---|
| `convert_urdf_to_usd.py` | one-off `urdf/pidog.urdf` → `assets/pidog.usd` |
| `pidog_articulation.py` | `ArticulationCfg`: actuators, limits, spawn pose |
| `pidog_env.py` | `DirectRLEnv` — observations, actions, rewards, DR |
| `agents/rsl_rl_ppo_cfg.py` | PPO hyperparameters |
| `__init__.py` | registers `Pidog-Flat-Direct-v0` |

## Running

```bash
# 1. put this repo on the path Isaac Lab's python can see
export PYTHONPATH=/path/to/pidog_rl_policy:$PYTHONPATH

# 2. convert the URDF once (re-run after any generate_urdf.py change)
./isaaclab.sh -p /path/to/pidog_rl_policy/isaac/convert_urdf_to_usd.py

# 3. train
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Pidog-Flat-Direct-v0 --headless --num_envs 4096

# 4. watch it
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Pidog-Flat-Direct-v0 --num_envs 16
```

## The two decisions that matter

### 1. The policy is blind to its own joints

PiDog has **no joint encoders and no torque sensing**. The only proprioception
available at deploy time is the SH3001 IMU and the angles the policy itself
asked for. Stock Isaac Lab quadruped envs feed `joint_pos` and `joint_vel`
straight into the policy; doing that here produces a policy that cannot be
deployed at all, and the failure is silent — it trains beautifully and then does
nothing sensible on the robot.

So the policy observation is exactly 28 numbers:

| Term | Dim | Where it comes from on the real robot |
|---|---|---|
| projected gravity | 3 | accelerometer tilt (`pidog.py` derives pitch/roll this way) |
| angular velocity | 3 | gyro |
| linear acceleration | 3 | accelerometer |
| velocity command | 3 | whatever is driving it |
| commanded joint angles | 8 | what we last sent to `legs_move()` |
| previous action | 8 | policy's own memory |

The **critic** gets 47 — the above plus true base linear velocity, joint
positions and joint velocities. Asymmetric actor-critic: the value function is
allowed to cheat because it is discarded at export. This buys back most of the
sample efficiency lost to the restricted actor observation.

`tests/test_hardware_and_servo.py` parses this file and fails if a banned term
ever appears in the policy observation. That guard runs locally without Isaac.

### 2. Control runs at 20 Hz because the IMU does

`pidog.py`'s `_imu_thread` sleeps 0.05 s between SH3001 reads. You can read
`accData` whenever you like, but it only becomes *fresh* at 20 Hz. Training at
200 Hz and deploying at 20 Hz is a classic silent sim-to-real gap, so the env
pins `decimation` so that the policy steps at exactly `hw.IMU_HZ`.

## Domain randomization

Two groups, and the split is deliberate.

**Actuator** (`pidog_rl/servo_model.py`, unit-tested locally):

| Effect | Range | Source |
|---|---|---|
| command latency | 20–60 ms | 50 Hz PWM frame + servo internal update |
| slew ceiling | 340–470 °/s | `robot_hat.Robot.max_dps` = 428 nominal |
| gear backlash | 0–3° | unmeasured; cheap plastic gearboxes |
| zero offset | ±4° | horn spline misalignment / stale calibration |

Latency is configured in **seconds, not steps**, so changing the control rate
does not silently change the physical assumption.

**Physical** (`EventCfg` in `pidog_env.py`): body mass ×0.7–1.4, fore-aft COM
±20 mm, foot friction 0.4–1.2, actuator gains ×0.6–1.6. Every one of these
corresponds to a row in `urdf_description/MEASUREMENTS.md` that is still a
guess. **Narrow these once the measurements land** — wide randomization costs
real sample efficiency, and it is currently wide because we genuinely do not
know the numbers, not because robustness demands it.

## Command ranges are deliberately modest

`lin_vel_x ∈ [-0.10, 0.20] m/s`. PiDog is 145 mm long with 42/76 mm links and
9 g servos. Asking for 1 m/s the way a Unitree env does just teaches it to
launch itself over.

## Version drift

Written against **Isaac Lab 2.x** (`isaaclab.*`). On 1.x everything moves to
`omni.isaac.lab.*`, and `UrdfConverterCfg` takes flat `default_drive_type` /
`default_drive_stiffness` arguments instead of the nested `joint_drive` config.
If the converter is the only thing that breaks, that is the reason.

## Not done yet

- **Task 4 (ONNX export + on-robot bridge).** The action space is already
  `hw.JOINT_NAMES`-ordered, i.e. exactly `legs_move()`'s argument order, and
  `hw.urdf_to_servo_deg()` applies the left/right flip, so the bridge is mostly
  written already — but the export script and the RPi-side runner are not.
- The URDF's masses are still guesses; see `MEASUREMENTS.md`.
- Rough terrain, gait/phase rewards, and a scripted-gait baseline to beat.
