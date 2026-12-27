#!/usr/bin/env python3
"""Checks for pidog_rl.symmetry. Needs torch only: python tests/test_symmetry.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pidog_rl import hardware as hw  # noqa: E402
from pidog_rl.symmetry import mirror_actions, mirror_obs  # noqa: E402

for group, n in (("policy", 28), ("critic", 47)):
    x = torch.randn(5, n)
    assert torch.equal(mirror_obs(mirror_obs(x, group), group), x), "mirroring twice must undo itself"
    assert not torch.equal(mirror_obs(x, group), x)

swap = {"fl": "fr", "fr": "fl", "hl": "hr", "hr": "hl"}
got = mirror_actions(torch.arange(8.0)).long().tolist()
assert [hw.JOINT_NAMES[i] for i in got] == [swap[n[:2]] + n[2:] for n in hw.JOINT_NAMES]

stand = torch.tensor(hw.servo_to_urdf_rad(hw.stand_pose_servo_deg(80.0)))
assert torch.allclose(mirror_actions(stand), stand), "the stand pose must be its own mirror image"

# turn left <-> turn right, forward stays forward
x = torch.zeros(1, 28); x[0, 9:12] = torch.tensor([0.2, 0.05, 0.8])
assert torch.allclose(mirror_obs(x, "policy")[0, 9:12], torch.tensor([0.2, -0.05, -0.8]))
print("ALL TESTS PASSED")
