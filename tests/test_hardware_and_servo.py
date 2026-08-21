#!/usr/bin/env python3
"""
Local tests for the sim-agnostic layer. No Isaac Sim, no MuJoCo needed.

Run:  python tests/test_hardware_and_servo.py
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pidog_rl import hardware as hw                                   # noqa: E402
from pidog_rl.servo_model import ServoChain, ServoRandomizationCfg    # noqa: E402

failures = []


def check(ok, msg):
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def test_sign_convention():
    print("\n-- sign convention --")
    servo = [10.0, -20.0, 10.0, -20.0, 5.0, 5.0, 5.0, 5.0]
    urdf = hw.servo_to_urdf_rad(servo)
    back = hw.urdf_to_servo_deg(urdf)
    check(max(abs(a - b) for a, b in zip(servo, back)) < 1e-12,
          "servo -> urdf -> servo round-trips")

    # Left legs pass through; right legs negate.
    check(abs(math.degrees(urdf[0]) - 10.0) < 1e-12, "fl_hip: urdf == servo")
    check(abs(math.degrees(urdf[2]) + 10.0) < 1e-12, "fr_hip: urdf == -servo")
    check(abs(math.degrees(urdf[4]) - 5.0) < 1e-12, "hl_hip: urdf == servo")
    check(abs(math.degrees(urdf[6]) + 5.0) < 1e-12, "hr_hip: urdf == -servo")

    check(hw.clamp_servo_deg([200.0, -200.0] + [0.0] * 6)[:2] == [90.0, -90.0],
          "driver clamp matches robot_hat.Servo.angle")


def test_mirrored_stance_is_symmetric():
    """A left and a right leg commanded to the same physical pose must produce
    opposite servo numbers -- that is the whole point of the flip."""
    print("\n-- mirrored stance --")
    left = hw.coord_to_servo(10.0, 80.0, right=False)
    right = hw.coord_to_servo(10.0, 80.0, right=True)
    check(all(abs(a + b) < 1e-12 for a, b in zip(left, right)),
          f"same pose gives opposite servo angles: {left[0]:.2f} vs {right[0]:.2f}")

    pose = hw.stand_pose_servo_deg(80.0)
    check(len(pose) == 8, "stand pose has 8 entries")
    check(all(abs(a) <= 90.0 for a in pose),
          f"stand pose is inside the driver clamp (max |a| = {max(abs(a) for a in pose):.1f})")
    # front pair mirrored, hind pair mirrored
    check(abs(pose[0] + pose[2]) < 1e-12 and abs(pose[4] + pose[6]) < 1e-12,
          "front and hind pairs are left/right mirrored")


def test_unreachable_height_raises():
    print("\n-- reachability guard --")
    ok = False
    try:
        hw.stand_pose_servo_deg(20.0)
    except ValueError:
        ok = True
    check(ok, "a body height below the 34 mm reach floor raises instead of silently saturating")


def test_servo_move_timing():
    """Reproduces robot_hat.Robot.servo_move's own arithmetic."""
    print("\n-- servo_move timing --")
    # speed=50, small move: total_time = -9.9*50 + 1000 = 505 ms, under the dps cap
    check(abs(hw.servo_move_duration_s(50, 10.0) - 0.505) < 1e-9,
          "speed=50, 10 deg move blocks 505 ms")
    # speed=100 -> 10 ms nominal, but 90 deg at 428 dps needs 210 ms, so the cap wins
    check(abs(hw.servo_move_duration_s(100, 90.0) - 90.0 / 428.0) < 1e-9,
          "the 428 dps ceiling overrides the requested speed on a large move")
    check(hw.servo_move_duration_s(50, 0.0) == hw.SERVO_STEP_TIME_S,
          "a zero-delta move still costs one 10 ms tick")


def test_servo_latency():
    print("\n-- servo latency --")
    cfg = ServoRandomizationCfg(latency_s=(0.15, 0.15), max_dps=(1e6, 1e6),
                                backlash_deg=(0.0, 0.0), zero_offset_deg=(0.0, 0.0))
    chain = ServoChain(num_envs=4, num_joints=8, dt=0.05, cfg=cfg)
    chain.reset()
    cmd = torch.ones((4, 8))
    outs = [chain.step(cmd).clone() for _ in range(6)]
    # with a 3-step delay the first 3 outputs are still at the reset position
    check(all(float(o.abs().max()) == 0.0 for o in outs[:3]),
          "a 3-step latency holds the shaft for exactly 3 steps")
    check(float(outs[3].min()) == 1.0, "the command lands on step 4")


def test_servo_slew_limit():
    print("\n-- slew limit --")
    dps = 428.0
    cfg = ServoRandomizationCfg(latency_s=(0.0, 0.0), max_dps=(dps, dps),
                                backlash_deg=(0.0, 0.0), zero_offset_deg=(0.0, 0.0))
    dt = 0.05
    chain = ServoChain(num_envs=2, num_joints=8, dt=dt, cfg=cfg)
    chain.reset()
    target = torch.full((2, 8), math.radians(90.0))
    first = chain.step(target)
    expected = math.radians(dps) * dt  # 21.4 deg in one 50 ms step
    check(abs(float(first.max()) - expected) < 1e-6,
          f"one step moves at most {math.degrees(expected):.1f} deg, not the full 90")
    for _ in range(20):
        out = chain.step(target)
    check(abs(float(out.max()) - math.radians(90.0)) < 1e-6,
          "the ramp does converge on the target")


def test_backlash_deadband():
    print("\n-- backlash --")
    lash = 4.0
    cfg = ServoRandomizationCfg(latency_s=(0.0, 0.0), max_dps=(1e6, 1e6),
                                backlash_deg=(lash, lash), zero_offset_deg=(0.0, 0.0))
    chain = ServoChain(num_envs=1, num_joints=1, dt=0.05, cfg=cfg)
    chain.reset()
    # settle at a large positive angle so the deadband is engaged on that side
    big = torch.full((1, 1), math.radians(30.0))
    for _ in range(5):
        chain.step(big)
    settled = float(chain.shaft_position)

    # a reversal smaller than the lash width must not move the shaft
    small_reversal = torch.full((1, 1), math.radians(30.0 - lash / 2 + 0.1))
    out = float(chain.step(small_reversal))
    check(abs(out - settled) < 1e-9, f"a {lash/2 - 0.1:.1f} deg reversal is swallowed by lash")

    # a reversal past the lash width does move it
    big_reversal = torch.full((1, 1), math.radians(30.0 - 3 * lash))
    out = float(chain.step(big_reversal))
    check(out < settled - 1e-6, "a reversal wider than the lash does move the shaft")


def test_randomization_spreads():
    print("\n-- randomization --")
    chain = ServoChain(num_envs=512, num_joints=8, dt=0.05, cfg=ServoRandomizationCfg())
    chain.reset()
    check(int(chain._latency.unique().numel()) > 1, "latency varies across envs")
    check(float(chain._max_rate.std()) > 0, "slew ceiling varies across envs")
    check(float(chain._lash.std()) > 0, "backlash varies across joints and envs")


def test_policy_observation_is_deployable():
    """The whole premise of this project is that the policy only sees what the
    real PiDog can measure. Nothing on the robot reports joint angles, joint
    velocities, contacts or base linear velocity, so if any of those ever
    appear in the POLICY observation tensor the trained policy is undeployable.

    Checked statically by parsing isaac/pidog_env.py, so it runs on this machine
    without Isaac Sim installed.
    """
    print("\n-- policy observation is deployable --")
    import ast

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "isaac", "pidog_env.py")
    tree = ast.parse(open(path).read())

    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_get_observations")
    # the statement `obs = torch.cat([...])`
    obs_assign = next(
        n for n in fn.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "obs" for t in n.targets)
    )
    referenced = {n.attr for n in ast.walk(obs_assign) if isinstance(n, ast.Attribute)}
    banned = {"joint_pos", "joint_vel", "applied_torque", "root_lin_vel_b",
              "root_lin_vel_w", "net_forces_w", "heading_w"}
    leaked = referenced & banned
    check(not leaked, f"policy obs excludes unobservable state (leaked: {leaked or 'none'})")

    # and the critic SHOULD have the privileged terms, else the asymmetry is
    # pointless
    critic_assign = next(
        n for n in fn.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "critic" for t in n.targets)
    )
    crit_ref = {n.attr for n in ast.walk(critic_assign) if isinstance(n, ast.Attribute)}
    check("root_lin_vel_b" in crit_ref,
          "critic does get privileged base linear velocity")


def test_env_declared_dims_match_obs_terms():
    """observation_space / state_space in the cfg must match what
    _get_observations actually concatenates."""
    print("\n-- declared obs dims --")
    import re

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "isaac", "pidog_env.py")
    src = open(path).read()
    obs_dim = int(re.search(r"observation_space\s*=\s*(\d+)", src).group(1))
    state_dim = int(re.search(r"state_space\s*=\s*(\d+)", src).group(1))
    act_dim = int(re.search(r"action_space\s*=\s*(\d+)", src).group(1))

    # proj_g 3 + gyro 3 + accel 3 + command 3 + commanded angles 8 + prev action 8
    expected_obs = 3 + 3 + 3 + 3 + len(hw.JOINT_NAMES) + len(hw.JOINT_NAMES)
    # + base lin vel 3 + joint pos 8 + joint vel 8
    expected_state = expected_obs + 3 + 2 * len(hw.JOINT_NAMES)

    check(obs_dim == expected_obs, f"observation_space {obs_dim} == {expected_obs}")
    check(state_dim == expected_state, f"state_space {state_dim} == {expected_state}")
    check(act_dim == len(hw.JOINT_NAMES),
          f"action_space {act_dim} == {len(hw.JOINT_NAMES)} leg servos")


if __name__ == "__main__":
    print("=" * 66)
    print("pidog_rl sim-agnostic layer")
    print("=" * 66)
    test_sign_convention()
    test_mirrored_stance_is_symmetric()
    test_unreachable_height_raises()
    test_servo_move_timing()
    test_servo_latency()
    test_servo_slew_limit()
    test_backlash_deadband()
    test_randomization_spreads()
    test_policy_observation_is_deployable()
    test_env_declared_dims_match_obs_terms()
    print("\n" + "=" * 66)
    if failures:
        print(f"FAILED: {len(failures)}")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL TESTS PASSED")
