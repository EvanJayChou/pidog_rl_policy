"""Isaac Lab task registration for PiDog.

Import this package (or pass it via --task) before calling Isaac Lab's train.py:

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
        --task Pidog-Flat-Direct-v0 --headless
"""

import gymnasium as gym

from .agents.rsl_rl_ppo_cfg import PidogPPORunnerCfg
from .pidog_env import PidogEnv, PidogEnvCfg

gym.register(
    id="Pidog-Flat-Direct-v0",
    entry_point="isaac.pidog_env:PidogEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": PidogEnvCfg,
        "rsl_rl_cfg_entry_point": PidogPPORunnerCfg,
    },
)

__all__ = ["PidogEnv", "PidogEnvCfg", "PidogPPORunnerCfg"]
