#!/usr/bin/env python3
"""
Convert urdf/pidog.urdf into a USD asset Isaac Lab can spawn.

Run once (and again whenever generate_urdf.py's output changes):

    # from your Isaac Lab install
    ./isaaclab.sh -p /path/to/pidog_rl_policy/isaac/convert_urdf_to_usd.py

Targets Isaac Lab 2.x (`isaaclab.*` package names). On 1.x the same classes live
under `omni.isaac.lab.*` and UrdfConverterCfg takes flat `default_drive_type` /
`default_drive_stiffness` / `default_drive_damping` arguments instead of the
nested `joint_drive` config used below.
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert pidog.urdf to USD.")
parser.add_argument("--urdf", default=None, help="path to pidog.urdf")
parser.add_argument("--output", default=None, help="path to write pidog.usd")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# isort: split
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = args.urdf or os.path.join(REPO, "urdf", "pidog.urdf")
OUTPUT = args.output or os.path.join(REPO, "assets", "pidog.usd")


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

    cfg = UrdfConverterCfg(
        asset_path=URDF,
        usd_dir=os.path.dirname(OUTPUT),
        usd_file_name=os.path.basename(OUTPUT),
        force_usd_conversion=True,
        # PiDog is a free-floating quadruped: the chassis must NOT be pinned.
        # MuJoCo's URDF importer welds the root to the world, which is why the
        # local validation script reports 13 bodies rather than 18 -- do not
        # carry that assumption over to training.
        fix_base=False,
        merge_fixed_joints=True,
        # Hobby servos hold position; they do not free-spin. Self-collision off:
        # the primitive cylinders are fatter than the real acrylic links and
        # would otherwise report contacts the real robot never has.
        self_collision=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                # Placeholders. The env config overrides these per-actuator, and
                # they are domain-randomized during training, so the values baked
                # into the USD only matter for a static spawn preview.
                stiffness=None,
                damping=None,
            ),
        ),
    )

    converter = UrdfConverter(cfg)
    print(f"[pidog] URDF  : {URDF}")
    print(f"[pidog] USD   : {converter.usd_path}")
    print("[pidog] conversion complete")


if __name__ == "__main__":
    main()
    simulation_app.close()
