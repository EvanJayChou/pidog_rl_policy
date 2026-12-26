# Isaac Lab training environment — PiDog flat-terrain locomotion

Runs on **Isaac Lab 3.1.0 + Isaac Sim 6.3** (PhysX backend) on Windows 11 with an
NVIDIA RTX GPU.

## Layout

| File | What it is |
|---|---|
| `convert_urdf_to_usd.py` | one-off `urdf/pidog.urdf` → `assets/pidog/pidog.usda` |
| `pidog_articulation.py` | `ArticulationCfg`: actuators, limits, spawn pose |
| `pidog_env.py` | `DirectRLEnv` — observations, actions, rewards, DR |
| `agents/rsl_rl_ppo_cfg.py` | PPO hyperparameters |
| `__init__.py` | registers `Pidog-Flat-Direct-v0` |

## Setup (once)

Isaac Lab 3.1 is the release that supports Isaac Sim 6.3; 2.3.x stops at Isaac Sim
5.1. A downloaded Isaac Sim package only works with a venv built on **its own**
Python, plus a link named `_isaac_sim` in the Isaac Lab checkout:

```powershell
git clone --depth 1 --branch v3.1.0 https://github.com/isaac-sim/IsaacLab.git D:\echou\IsaacLab
cd D:\echou\IsaacLab
New-Item -ItemType Junction -Path _isaac_sim -Target D:\echou\isaacsim
uv venv --python D:\echou\isaacsim\kit\python\python.exe .venv
uv sync --frozen --python .venv\Scripts\python.exe

# register this repo's task with Isaac Lab
uv pip install --python .venv\Scripts\python.exe --no-deps -e D:\echou\Documents\pidog_rl_policy
```

If Isaac Lab lives elsewhere, set `ISAACLAB_PATH` before using `run.ps1`.

## Running

From the repo root:

```powershell
.\run.ps1 convert                      # URDF -> USD; re-run after any generate_urdf.py change
.\run.ps1 train                        # train with the Isaac Sim window open (1024 robots)
.\run.ps1 train -NumEnvs 4096 -NoGui   # fastest: no window
.\run.ps1 play                         # watch the latest checkpoint
```

Checkpoints and TensorBoard logs go to `logs/rsl_rl/pidog_flat/`.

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

Written against **Isaac Lab 3.1**. It will not run on 2.x: asset data is read
through `.torch`, quaternions are `(x, y, z, w)`, targets are set through
`robot.actuators`, and the scene is declared in the config rather than built in
`_setup_scene`. Isaac Lab 3.x defaults to the Newton physics engine, so the env
selects PhysX explicitly.

## Not done yet

- **Task 4 (ONNX export + on-robot bridge).** The action space is already
  `hw.JOINT_NAMES`-ordered, i.e. exactly `legs_move()`'s argument order, and
  `hw.urdf_to_servo_deg()` applies the left/right flip, so the bridge is mostly
  written already — but the export script and the RPi-side runner are not.
- The URDF's masses are still guesses; see `MEASUREMENTS.md`.
- Rough terrain, gait/phase rewards, and a scripted-gait baseline to beat.
