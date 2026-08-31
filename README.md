# PiDog RL policy

A reinforcement-learning locomotion stack for the [Sunfounder PiDog](https://github.com/sunfounder/pidog), designed for sim-to-real transfer and deployment on the robot's Raspberry Pi 4.

This repo combines:

- a sourced and derived robot description
- a sim-agnostic hardware model for the real robot's constraints
- an Isaac Lab training task for flat-terrain locomotion
- local validation tests that do not require Isaac Sim or a GPU

## Repo status

| Area | Status |
|---|---|
| URDF + joint limits derived from `pidog.py` | Done; validated in MuJoCo |
| Real mass/inertia measurements | Still incomplete; many values are estimated |
| Isaac Lab training stack | Scaffolded and ready to run on a CUDA-enabled RTX machine |
| ONNX export + RPi bridge | Not started |

## Repository layout

```text
.
├── README.md                     # repo overview and training instructions
├── isaac/                        # Isaac Lab task registration and environment
│   ├── README.md                 # Isaac-specific setup and run commands
│   ├── __init__.py               # registers Pidog-Flat-Direct-v0
│   ├── pidog_env.py             # direct RL environment
│   ├── pidog_articulation.py    # articulation config / robot spawn setup
│   ├── convert_urdf_to_usd.py   # URDF -> USD for Isaac Lab
│   └── agents/
│       └── rsl_rl_ppo_cfg.py    # PPO hyperparameters
├── pidog_rl/                     # sim-agnostic robot constants and servo model
│   ├── hardware.py               # real robot constraints, sourced from the upstream code
│   └── servo_model.py           # latency, slew, and backlash modeling
├── urdf_description/             # source-of-truth robot description and provenance docs
│   ├── README.md                # kinematic provenance, limits, and measurement notes
│   ├── MEASUREMENTS.md          # still-unknown physical values and what to measure
│   ├── generate_urdf.py        # generate urdf/pidog.urdf from constants
│   ├── derive_joint_limits.py  # reproduces pidog.py IK and derives joint limits
│   └── validate_urdf.py        # load the URDF in MuJoCo and check the FK/IK match
├── urdf/
│   └── pidog.urdf               # generated model; do not hand-edit
├── tests/
│   └── test_hardware_and_servo.py  # local checks for the sim-agnostic layer
└── .gitignore
```

## Is this ready for Isaac Lab training?

Short answer: the repo is scaffolded for Isaac Lab training, but it is not ready to execute on this machine or any machine without an NVIDIA RTX GPU and the Isaac Lab runtime installed.

The current codebase does show the ingredients required for a real training run:

- the task is registered in [isaac/__init__.py](isaac/__init__.py)
- the environment exists in [isaac/pidog_env.py](isaac/pidog_env.py)
- the articulation setup is defined in [isaac/pidog_articulation.py](isaac/pidog_articulation.py)
- PPO settings are defined in [isaac/agents/rsl_rl_ppo_cfg.py](isaac/agents/rsl_rl_ppo_cfg.py)
- the repo already contains the generated robot model at [urdf/pidog.urdf](urdf/pidog.urdf)

What is not yet verified here is an actual Isaac Sim / Isaac Lab run. This machine reports no NVIDIA GPU and the repo has no Isaac Lab installation in its active environment, so training has not been executed here. The repo is therefore in a "ready-to-run on an RTX workstation or cloud VM" state, not a "verified locally trained" state.

## Required environment

Use a Conda environment on a GPU-enabled machine or a cloud instance with Isaac Lab installed.

Recommended flow:

```bash
# create the base local conda environment for repo validation
conda env create -f environment.yml
conda activate pidog-rl

# install Isaac Lab + Isaac Sim separately on the GPU machine using the
# official Isaac Lab setup guide for your OS / driver / CUDA stack.
# This repo assumes Isaac Lab 2.x (`isaaclab.*` imports).

# make the repo importable in the Isaac Lab Python environment
export PYTHONPATH=/path/to/pidog_rl_policy:$PYTHONPATH
```

The repo itself is intentionally organized so that the training code can live outside the Isaac Lab source tree while still being discovered by the Isaac Lab launcher.

## Local validation before training

These checks do not need Isaac Sim or a GPU:

```bash
# generate the URDF from the source constants
python urdf_description/generate_urdf.py

# reproduce the derived joint limits from pidog.py's IK and ensure consistency
python urdf_description/derive_joint_limits.py

# test the URDF in MuJoCo and save a rendered pose
python urdf_description/validate_urdf.py

# run the sim-agnostic RL/hardware tests
python tests/test_hardware_and_servo.py
```

If the local runtime is missing `mujoco` or `torch`, install them into the same Conda environment before running the validation scripts.

## Isaac Lab training

The environment is already registered as `Pidog-Flat-Direct-v0`.

From the Isaac Lab install directory, run:

```bash
# convert the generated URDF into a USD asset once, and again after any URDF changes
./isaaclab.sh -p /path/to/pidog_rl_policy/isaac/convert_urdf_to_usd.py

# train the policy
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Pidog-Flat-Direct-v0 --headless --num_envs 4096
```

To watch the trained policy in inference mode:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Pidog-Flat-Direct-v0 --num_envs 16
```

The environment in [isaac/pidog_env.py](isaac/pidog_env.py) is intentionally designed around the real robot constraints:

- the actor only sees what the real robot can observe
- control is pinned to the IMU refresh rate of 20 Hz
- hobby-servo latency, slew, and backlash are randomized per episode

This is the key sim-to-real guardrail in the repo.

## Documentation by topic

- [urdf_description/README.md](urdf_description/README.md) — provenance, derived limits, and robot-description details
- [urdf_description/MEASUREMENTS.md](urdf_description/MEASUREMENTS.md) — missing measurements and calibration tasks
- [isaac/README.md](isaac/README.md) — Isaac-specific setup, assumptions, and version notes

## Credits

Kinematic constants, inverse-kinematics logic, gait tables, and servo timing were reverse-engineered from [sunfounder/pidog](https://github.com/sunfounder/pidog) and [sunfounder/robot-hat](https://github.com/sunfounder/robot-hat).

The repo is intentionally explicit about provenance: sourced values are cited, derived values are reproducible, and estimated values are labeled as such until measured.
