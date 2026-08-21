#!/usr/bin/env python3
"""PPO hyperparameters for PiDog, for rsl_rl."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PidogPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "pidog_flat"
    empirical_normalization = True

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.8,
        # Small on purpose. The deployment target is an RPi 4 running
        # onnxruntime on the CPU; [128, 128, 64] is roughly 25k parameters and
        # evaluates in well under the 50 ms control period with room to spare.
        # It is also all the capacity a 28-dim observation warrants.
        actor_hidden_dims=[128, 128, 64],
        # The critic is never deployed, so it can afford to be larger and it
        # sees the privileged state (true joint angles, base linear velocity).
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
