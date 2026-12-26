#!/usr/bin/env python3
"""
Convert urdf/pidog.urdf into a USD asset Isaac Lab can spawn.

Run once (and again whenever generate_urdf.py's output changes), from the repo root:

    .\\run.ps1 convert

Targets Isaac Lab 3.1 / Isaac Sim 6.3. The importer names the output after the
robot, so the result is always <output>/pidog/pidog.usda.
"""

import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Convert pidog.urdf to USD.")
parser.add_argument("--urdf", default=None, help="path to pidog.urdf")
parser.add_argument("--output", default=None, help="directory to write pidog/pidog.usda into")
add_launcher_args(parser)
args = parser.parse_args()
args.require_kit = True  # the URDF importer is an Isaac Sim extension

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.abspath(args.urdf or os.path.join(REPO, "urdf", "pidog.urdf"))
OUTPUT = os.path.abspath(args.output or os.path.join(REPO, "assets"))


def main():
    os.makedirs(OUTPUT, exist_ok=True)

    cfg = UrdfConverterCfg(
        asset_path=URDF,
        usd_dir=OUTPUT,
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
    with launch_simulation(sim_utils.SimulationCfg(), args):
        main()
