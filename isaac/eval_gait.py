#!/usr/bin/env python3
"""
Score a trained policy's gait at fixed commands: speed error, falls, and how much
each leg is really used. Contact data is read from the simulator for this report
only; the policy never sees it (PiDog has no foot sensors).

    .\\run.ps1 eval                       newest checkpoint
    .\\run.ps1 eval --checkpoint <path>   a specific model_*.pt
"""

import argparse
import glob
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--num_envs", type=int, default=896)
parser.add_argument("--seconds", type=float, default=10.0)
add_launcher_args(parser)
args = parser.parse_args()

import torch  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (  # noqa: E402
    configure_rsl_rl_env_cfg, create_rsl_rl_runner, wrap_rsl_rl_env)

from isaac import PidogEnv, PidogEnvCfg, PidogPPORunnerCfg  # noqa: E402

COMMANDS = {  # vx, vy, yaw rate
    "forward 0.20": (0.20, 0.0, 0.0),
    "forward 0.10": (0.10, 0.0, 0.0),
    "back 0.10": (-0.10, 0.0, 0.0),
    "turn left": (0.0, 0.0, 0.8),
    "turn right": (0.0, 0.0, -0.8),
    "fwd + left": (0.15, 0.0, 0.5),
    "fwd + right": (0.15, 0.0, -0.5),
}
LEGS = ("front-left", "front-right", "hind-left", "hind-right")
SETTLE_S = 1.0


def newest():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "rsl_rl", "pidog_flat")
    found = glob.glob(os.path.join(root, "*", "model_*.pt"))
    if not found:
        raise SystemExit(f"no checkpoints under {root}")
    return max(found, key=os.path.getmtime)


def main(cfg, agent_cfg):
    path = args.checkpoint or newest()
    env = PidogEnv(cfg)
    names = list(COMMANDS)
    group = torch.arange(env.num_envs, device=env.device) % len(names)
    fixed = torch.tensor([COMMANDS[n] for n in names], device=env.device)[group]

    # resets draw random commands; put the fixed ones back every time
    reset_idx = env._reset_idx

    def reset_fixed(ids):
        reset_idx(ids)
        env._commands[:] = fixed

    env._reset_idx = reset_fixed
    wrapped = wrap_rsl_rl_env(env, agent_cfg)
    runner = create_rsl_rl_runner(wrapped, agent_cfg, inference=True)
    runner.load(path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=env.device)

    n_steps, settle = int(args.seconds / env.step_dt), int(SETTLE_S / env.step_dt)
    shape = (env.num_envs, 4)
    touch, down, load = (torch.zeros(shape, device=env.device) for _ in range(3))
    vel = torch.zeros(env.num_envs, 3, device=env.device)
    falls = torch.zeros(env.num_envs, device=env.device)
    with torch.inference_mode():
        obs, _ = wrapped.reset()
        for i in range(n_steps + settle):
            obs, _, _, _ = wrapped.step(policy(obs))
            if i < settle:
                continue
            falls += env.reset_terminated
            contact, first, force = env.foot_contacts()
            touch += first
            down += contact
            load += force
            vel[:, :2] += env.robot.data.root_lin_vel_b.torch[:, :2]
            vel[:, 2] += env.robot.data.root_ang_vel_b.torch[:, 2]

    secs = n_steps * env.step_dt
    steps_s, duty, vel = touch / secs, down / n_steps, vel / n_steps
    share = load / load.sum(1, keepdim=True).clamp(min=1e-6)
    lines = [f"checkpoint: {path}", f"{env.num_envs} robots, {secs:.0f} s each", "",
             "command        mean vx / vy / yaw      falls/min | per leg FL FR HL HR:  steps/s            | % time on ground  | % of load"]
    for g, name in enumerate(names):
        m = group == g
        v, s, d, w = vel[m].mean(0), steps_s[m].mean(0), duty[m].mean(0) * 100, share[m].mean(0) * 100
        lines.append(f"{name:13s} {v[0]:+.3f} {v[1]:+.3f} {v[2]:+.2f}   {falls[m].mean() * 60 / secs:9.2f} | "
                     + " ".join(f"{x:5.2f}" for x in s) + " | " + " ".join(f"{x:4.0f}" for x in d)
                     + " | " + " ".join(f"{x:4.0f}" for x in w))
    idle = (steps_s < 0.5).float().mean(0) * 100
    lines += ["", "robots with an idle leg (under 1 step per 2 s): "
              + ", ".join(f"{leg} {x:.0f}%" for leg, x in zip(LEGS, idle))]
    err = (vel - fixed).abs().mean(0)
    lines.append(f"mean speed error: vx {err[0]:.3f} m/s, vy {err[1]:.3f} m/s, yaw {err[2]:.2f} rad/s")
    report = "\n".join(lines)
    print("\n" + report + "\n", flush=True)
    out = os.path.splitext(path)[0].replace("model_", "gait_") + ".txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    env.close()


if __name__ == "__main__":
    env_cfg, agent_cfg = PidogEnvCfg(), PidogPPORunnerCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = 42
    configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
    with launch_simulation(env_cfg, args):
        main(env_cfg, agent_cfg)
