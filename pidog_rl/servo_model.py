#!/usr/bin/env python3
"""
A batched model of PiDog's servo command path, for domain randomization.

PiDog's servos are open-loop hobby PWM units with no encoder feedback. The gap
between "the angle the policy asked for" and "the angle the output shaft
reaches" is the dominant sim-to-real risk on this robot -- much more than raw
compute, since an RPi 4 runs a small MLP at inference speed without trouble.

Three effects are modelled, each randomized per-environment so the policy has to
be robust to the whole family rather than to one calibration:

1. LATENCY. Commands cross an I2C write, a PWM period, and the servo's own
   internal update before the shaft responds. Modelled as an integer delay of
   whole policy steps.
2. SLEW RATE. robot_hat.Robot.servo_move ramps linearly toward the target in
   10 ms ticks and refuses to exceed Robot.max_dps (428 deg/s). A step command
   is therefore never a step -- it is a bounded-rate ramp.
3. BACKLASH. Gear lash means small reversals move the output not at all. Modelled
   as a hysteresis deadband: the shaft only follows once the command has moved
   more than the lash width past the last engagement point.

The output of :meth:`ServoChain.step` is the position TARGET to feed the
simulator's PD drive -- not a torque. The physics engine still resolves whether
the servo can actually reach it against the load.

Torch-only so it runs batched on GPU inside Isaac Lab, but it has no Isaac
dependency and is unit-tested standalone by tests/test_servo_model.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ServoRandomizationCfg:
    """Ranges are (min, max), sampled uniformly per environment on reset."""

    #: Delay between issuing a command and the shaft responding, in SECONDS --
    #: not steps, so that changing the control rate does not silently change the
    #: physical assumption. Quantized to whole policy steps internally.
    #: Floor is the 50 Hz PWM frame (20 ms); the rest is the servo's own
    #: internal update plus I2C write latency.
    latency_s: tuple[float, float] = (0.02, 0.06)
    #: Slew ceiling, deg/s. Nominal 428 from robot_hat; a tired battery or a
    #: loaded joint is slower, a fresh one marginally faster.
    max_dps: tuple[float, float] = (340.0, 470.0)
    #: Gear lash width, degrees, per joint.
    backlash_deg: tuple[float, float] = (0.0, 3.0)
    #: Constant angular offset per joint -- horn spline misalignment plus
    #: whatever `set_leg_offsets()` calibration is stale. Degrees.
    zero_offset_deg: tuple[float, float] = (-4.0, 4.0)


class ServoChain:
    """Batched servo command path: (num_envs, num_joints) throughout.

    Angles are in RADIANS at this layer (the simulator's unit); the deg-based
    config values are converted on sample.
    """

    def __init__(self, num_envs: int, num_joints: int, dt: float,
                 cfg: ServoRandomizationCfg, device: torch.device | str = "cpu"):
        self.num_envs = num_envs
        self.num_joints = num_joints
        self.dt = float(dt)
        self.cfg = cfg
        self.device = torch.device(device)

        # quantize the seconds-valued latency range onto this control rate
        self._lat_lo = int(round(cfg.latency_s[0] / self.dt))
        self._lat_hi = int(round(cfg.latency_s[1] / self.dt))
        if self._lat_hi < self._lat_lo:
            self._lat_hi = self._lat_lo
        self.max_latency = self._lat_hi
        # ring of past commands, [max_latency + 1, num_envs, num_joints]
        self._buf = torch.zeros((self.max_latency + 1, num_envs, num_joints),
                                device=self.device)
        self._head = 0

        self._latency = torch.zeros((num_envs, 1), dtype=torch.long, device=self.device)
        self._max_rate = torch.zeros((num_envs, 1), device=self.device)
        self._lash = torch.zeros((num_envs, num_joints), device=self.device)
        self._offset = torch.zeros((num_envs, num_joints), device=self.device)

        #: last target actually emitted (the shaft's commanded position)
        self._shaft = torch.zeros((num_envs, num_joints), device=self.device)
        #: centre of the current backlash deadband
        self._engaged = torch.zeros((num_envs, num_joints), device=self.device)

        self.randomize()

    # -- randomization ----------------------------------------------------
    def randomize(self, env_ids: torch.Tensor | None = None) -> None:
        """Resample the servo parameters for the given envs (all if None)."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = env_ids.numel()
        c = self.cfg

        self._latency[env_ids, 0] = torch.randint(self._lat_lo, self._lat_hi + 1,
                                                  (n,), device=self.device)

        self._max_rate[env_ids, 0] = _uniform(c.max_dps, (n,), self.device).deg2rad()
        self._lash[env_ids] = _uniform(c.backlash_deg, (n, self.num_joints),
                                       self.device).deg2rad()
        self._offset[env_ids] = _uniform(c.zero_offset_deg, (n, self.num_joints),
                                         self.device).deg2rad()

    def reset(self, env_ids: torch.Tensor | None = None,
              position: torch.Tensor | None = None) -> None:
        """Clear the delay buffer and park the shaft at `position`."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        pos = (torch.zeros((env_ids.numel(), self.num_joints), device=self.device)
               if position is None else position)
        self._buf[:, env_ids, :] = pos.unsqueeze(0)
        self._shaft[env_ids] = pos
        self._engaged[env_ids] = pos
        self.randomize(env_ids)

    # -- the model --------------------------------------------------------
    def step(self, command: torch.Tensor) -> torch.Tensor:
        """Push one commanded position (rad) and return the shaft target (rad)."""
        # 1. latency: write now, read from `latency` steps ago
        self._buf[self._head] = command
        idx = (self._head - self._latency.squeeze(-1)) % self._buf.shape[0]
        delayed = self._buf[idx, torch.arange(self.num_envs, device=self.device)]
        self._head = (self._head + 1) % self._buf.shape[0]

        # 2. calibration offset -- the shaft's idea of zero is not ours
        delayed = delayed + self._offset

        # 3. backlash: the deadband centre only moves when the command pushes
        #    past its edge, and the shaft tracks the centre
        half = 0.5 * self._lash
        self._engaged = torch.clamp(self._engaged, delayed - half, delayed + half)

        # 4. slew limit: robot_hat refuses to exceed max_dps
        max_step = self._max_rate * self.dt
        delta = torch.clamp(self._engaged - self._shaft, -max_step, max_step)
        self._shaft = self._shaft + delta
        return self._shaft

    @property
    def shaft_position(self) -> torch.Tensor:
        return self._shaft


def _uniform(rng: tuple[float, float], shape, device) -> torch.Tensor:
    lo, hi = rng
    return torch.rand(shape, device=device) * (hi - lo) + lo
