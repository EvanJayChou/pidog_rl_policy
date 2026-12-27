#!/usr/bin/env python3
"""
Left/right mirroring of PiDog's observations and actions, for PPO data augmentation.

PiDog is mirror-symmetric about its x-z plane, so any experience is equally valid
with left and right swapped. Training on both stops the policy settling into a
one-sided gait such as a three-legged limp. Nothing here runs on the robot.

In URDF joint values (what the policy uses) a mirrored leg has the SAME angle:
every hip and knee axis is +y. The left/right negation in hardware.LEG_SIGN only
applies to servo angles.
"""

from __future__ import annotations

import torch

# fl <-> fr, hl <-> hr, in hardware.JOINT_NAMES order
_LEGS = [2, 3, 0, 1, 6, 7, 4, 5]
_VEC = [1.0, -1.0, 1.0]     # polar vector: gravity, acceleration, velocity
_AXIAL = [-1.0, 1.0, -1.0]  # axial vector: angular velocity

# Must follow PidogEnv._get_observations: a sign triple is a 3-vector, "j" is 8 joints.
_POLICY = [_VEC, _AXIAL, _VEC, [1.0, -1.0, -1.0], "j", "j"]
_CRITIC = _POLICY + [_VEC, "j", "j"]


def _build(layout):
    index, sign = [], []
    for term in layout:
        start = len(index)
        if term == "j":
            index += [start + i for i in _LEGS]
            sign += [1.0] * 8
        else:
            index += [start, start + 1, start + 2]
            sign += term
    return index, sign


_MAPS = {"policy": _build(_POLICY), "critic": _build(_CRITIC)}


def mirror_obs(x: torch.Tensor, group: str) -> torch.Tensor:
    index, sign = _MAPS[group]
    if x.shape[-1] != len(index):
        raise ValueError(f"{group} observation has {x.shape[-1]} terms, mirror map has {len(index)}")
    return x[..., index] * torch.tensor(sign, device=x.device, dtype=x.dtype)


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    return a[..., _LEGS]


@torch.no_grad()
def augment(env=None, obs=None, actions=None):
    """rsl_rl data_augmentation_func: originals first, mirrored copies second."""
    obs_aug = act_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in _MAPS:
            obs_aug[group][n:] = mirror_obs(obs[group], group)
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, act_aug
