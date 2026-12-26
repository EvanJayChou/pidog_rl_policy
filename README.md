# <div align="center">PiDog RL Policy</div>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-RL%20%26%20control-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Isaac Sim" src="https://img.shields.io/badge/Isaac%20Sim-6.3-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Isaac Lab" src="https://img.shields.io/badge/Isaac%20Lab-3.1-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Raspberry Pi" src="https://img.shields.io/badge/Raspberry%20Pi%204-onboard%20compute-A22846?style=flat-square&logo=raspberrypi&logoColor=white">
</p>

![image](docs/IsaacLab_Screenshot.png)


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
| Isaac Lab training stack | Runs on Isaac Lab 3.1 + Isaac Sim 6.3, with GUI; no full-length policy trained yet |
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

## Required environment

Training runs on **Isaac Lab 3.1.0 with Isaac Sim 6.3** on an NVIDIA RTX GPU. One-time
setup is in [isaac/README.md](isaac/README.md#setup-once).

The Conda environment below is only for the local validation scripts; Isaac Lab has its
own Python environment:

```bash
conda env create -f environment.yml
conda activate pidog-rl
```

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

The environment is registered as `Pidog-Flat-Direct-v0`. From the repo root, in PowerShell:

```powershell
.\run.ps1 convert                      # URDF -> USD, once and after any URDF change
.\run.ps1 train                        # train with the Isaac Sim window open
.\run.ps1 train -NumEnvs 4096 -NoGui   # fastest: no window
.\run.ps1 play                         # watch the latest checkpoint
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
