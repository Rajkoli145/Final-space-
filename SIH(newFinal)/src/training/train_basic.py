#!/usr/bin/env python3
"""
Basic Training Script for Autonomous Spacecraft Docking AI

This script implements PPO training with deep space optimized reward functions
for autonomous spacecraft docking. It provides the foundation for Phase 2
training implementation.

Features:
- PPO agent training using Stable-Baselines3
- Deep space reward function optimization
- Progress monitoring and logging
- Model checkpointing
- Curriculum learning support
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed

from src.environments.spacecraft_docking_env import SpacecraftDockingEnv
from src.agents.spacecraft_agent import AgentConfig
from src.interfaces.mock_simulator import MockSimulatorInterface
from src.utils.training_callbacks import DeepSpaceTrainingCallback
from src.utils.reward_functions import DeepSpaceRewardCalculator
from src.utils.logging_utils import setup_training_logger


class TrainingConfig:
    """Training configuration for spacecraft docking AI."""

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        # Default configuration
        self.total_timesteps = 1_000_000
        self.n_envs = 4
        self.learning_rate = 3e-4
        self.batch_size = 64
        self.n_steps = 2048
        self.n_epochs = 10
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_range = 0.2
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5

        # Deep space specific parameters
        self.fuel_efficiency_weight = 0.3
        self.safety_margin_weight = 0.4
        self.time_efficiency_weight = 0.2
        self.communication_delay_penalty = 0.1

        # Training parameters
        self.eval_freq = 10000
        self.save_freq = 50000
        self.log_interval = 100
        self.curriculum_learning = True
        self.difficulty_progression = [0.1, 0.3, 0.5, 0.7, 1.0]

        # Environment parameters
        self.max_episode_steps = 1000
        self.initial_distance_range = (50.0, 100.0)  # meters
        self.target_docking_tolerance = 0.5  # meters
        self.fuel_capacity = 1000.0  # kg

        # Update with provided config
        if config_dict:
            self.__dict__.update(config_dict)


class SpacecraftTrainer:
    """Main trainer class for spacecraft docking AI."""

    def __init__(self, config: TrainingConfig, experiment_name: str = None):
        self.config = config
        self.experiment_name = experiment_name or f"spacecraft_docking_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Setup directories
        self.experiment_dir = Path("experiments") / self.experiment_name
        self.log_dir = self.experiment_dir / "logs"
        self.model_dir = self.experiment_dir / "models"
        self.eval_dir = self.experiment_dir / "eval"

        # Create directories
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
        self.eval_dir.mkdir(exist_ok=True)

        # Setup logging
        self.logger = setup_training_logger(
            name="spacecraft_trainer",
            log_file=self.log_dir / "training.log"
        )

        # Initialize reward calculator
        self.reward_calculator = DeepSpaceRewardCalculator(
            fuel_weight=config.fuel_efficiency_weight,
            safety_weight=config.safety_margin_weight,
            time_weight=config.time_efficiency_weight,
            comm_delay_penalty=config.communication_delay_penalty
        )

        self.model = None
        self.env = None
        self.eval_env = None

    def create_environment(self, difficulty: float = 1.0, eval_mode: bool = False) -> SpacecraftDockingEnv:
        """Create training or evaluation environment."""

        # Create simulator interface
        from src.interfaces.base_interface import SimulationConfig
        sim_config = SimulationConfig(
            timestep=0.1,
            max_simulation_time=1800.0,
            real_time_factor=1.0
        )
        simulator = MockSimulatorInterface(sim_config)

        env = SpacecraftDockingEnv(
            simulator_type='mock',
            max_episode_steps=self.config.max_episode_steps
        )

        return env

    def create_vectorized_env(self, difficulty: float = 1.0) -> DummyVecEnv:
        """Create vectorized training environment."""

        def make_env(rank: int):
            def _init():
                env = self.create_environment(difficulty=difficulty)
                env = Monitor(env, str(self.log_dir / f"train_env_{rank}"))
                return env
            set_random_seed(42 + rank)
            return _init

        if self.config.n_envs == 1:
            return DummyVecEnv([make_env(0)])
        else:
            return DummyVecEnv([make_env(i) for i in range(self.config.n_envs)])

    def create_model(self, env) -> PPO:
        """Create PPO model with deep space optimized parameters."""

        policy_kwargs = {
            'net_arch': [
                dict(pi=[256, 256, 128], vf=[256, 256, 128])
            ],
            'activation_fn': torch.nn.ReLU
        }

        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=str(self.log_dir)
        )

        return model

    def setup_callbacks(self):
        """Setup training callbacks for monitoring and checkpointing."""

        callbacks = []

        # Evaluation callback
        if self.eval_env is not None:
            eval_callback = EvalCallback(
                self.eval_env,
                best_model_save_path=str(self.model_dir / "best_model"),
                log_path=str(self.eval_dir),
                eval_freq=self.config.eval_freq,
                deterministic=True,
                render=False,
                n_eval_episodes=10
            )
            callbacks.append(eval_callback)

        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config.save_freq,
            save_path=str(self.model_dir),
            name_prefix="spacecraft_model"
        )
        callbacks.append(checkpoint_callback)

        # Deep space training callback
        deep_space_callback = DeepSpaceTrainingCallback(
            log_dir=self.log_dir,
            reward_calculator=self.reward_calculator,
            verbose=1
        )
        callbacks.append(deep_space_callback)

        return CallbackList(callbacks)

    def train_with_curriculum(self):
        """Train with curriculum learning (progressive difficulty)."""

        if not self.config.curriculum_learning:
            return self.train_single_difficulty(difficulty=1.0)

        total_steps_per_stage = self.config.total_timesteps // len(self.config.difficulty_progression)

        for stage, difficulty in enumerate(self.config.difficulty_progression):
            self.logger.info(f"Starting curriculum stage {stage + 1}/{len(self.config.difficulty_progression)}")
            self.logger.info(f"Difficulty level: {difficulty}")

            # Create environment for this difficulty
            self.env = self.create_vectorized_env(difficulty=difficulty)
            self.eval_env = self.create_environment(difficulty=difficulty, eval_mode=True)

            # Create or update model
            if self.model is None:
                self.model = self.create_model(self.env)
            else:
                # Update environment for existing model
                self.model.set_env(self.env)

            # Setup callbacks
            callbacks = self.setup_callbacks()

            # Train for this stage
            self.model.learn(
                total_timesteps=total_steps_per_stage,
                callback=callbacks,
                log_interval=self.config.log_interval,
                reset_num_timesteps=False
            )

            # Save model after each stage
            model_path = self.model_dir / f"curriculum_stage_{stage + 1}_difficulty_{difficulty}.zip"
            self.model.save(str(model_path))
            self.logger.info(f"Saved model for stage {stage + 1}: {model_path}")

    def train_single_difficulty(self, difficulty: float = 1.0):
        """Train with single difficulty level."""

        self.logger.info(f"Starting training with difficulty: {difficulty}")

        # Create environments
        self.env = self.create_vectorized_env(difficulty=difficulty)
        self.eval_env = self.create_environment(difficulty=difficulty, eval_mode=True)

        # Create model
        self.model = self.create_model(self.env)

        # Setup callbacks
        callbacks = self.setup_callbacks()

        # Train
        self.model.learn(
            total_timesteps=self.config.total_timesteps,
            callback=callbacks,
            log_interval=self.config.log_interval
        )

        # Save final model
        final_model_path = self.model_dir / "final_model.zip"
        self.model.save(str(final_model_path))
        self.logger.info(f"Saved final model: {final_model_path}")

    def train(self):
        """Main training method."""

        self.logger.info("="*60)
        self.logger.info("🚀 AUTONOMOUS SPACECRAFT DOCKING AI TRAINING")
        self.logger.info("="*60)
        self.logger.info(f"Experiment: {self.experiment_name}")
        self.logger.info(f"Total timesteps: {self.config.total_timesteps:,}")
        self.logger.info(f"Number of environments: {self.config.n_envs}")
        self.logger.info(f"Curriculum learning: {self.config.curriculum_learning}")

        # Save configuration
        config_path = self.experiment_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False)

        try:
            # Start training
            start_time = datetime.now()

            if self.config.curriculum_learning:
                self.train_with_curriculum()
            else:
                self.train_single_difficulty()

            # Training complete
            end_time = datetime.now()
            training_time = end_time - start_time

            self.logger.info("="*60)
            self.logger.info("🎉 TRAINING COMPLETED SUCCESSFULLY!")
            self.logger.info(f"Training time: {training_time}")
            self.logger.info(f"Models saved in: {self.model_dir}")
            self.logger.info(f"Logs saved in: {self.log_dir}")
            self.logger.info("="*60)

        except Exception as e:
            self.logger.error(f"Training failed: {str(e)}")
            raise

        finally:
            # Cleanup
            if self.env:
                self.env.close()
            if self.eval_env:
                self.eval_env.close()


def load_config(config_path: str) -> TrainingConfig:
    """Load training configuration from YAML file."""

    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        print("Using default configuration")
        return TrainingConfig()

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    return TrainingConfig(config_dict)


def main():
    """Main training script entry point."""

    parser = argparse.ArgumentParser(description="Train Autonomous Spacecraft Docking AI")
    parser.add_argument("--config", type=str, default="configs/basic_training.yaml",
                      help="Path to training configuration file")
    parser.add_argument("--experiment-name", type=str, default=None,
                      help="Name for this training experiment")
    parser.add_argument("--total-timesteps", type=int, default=None,
                      help="Total training timesteps (overrides config)")
    parser.add_argument("--n-envs", type=int, default=None,
                      help="Number of parallel environments (overrides config)")
    parser.add_argument("--learning-rate", type=float, default=None,
                      help="Learning rate (overrides config)")
    parser.add_argument("--no-curriculum", action="store_true",
                      help="Disable curriculum learning")
    parser.add_argument("--seed", type=int, default=42,
                      help="Random seed for reproducibility")

    args = parser.parse_args()

    # Set random seed
    set_random_seed(args.seed)

    # Load configuration
    config = load_config(args.config)

    # Override config with command line arguments
    if args.total_timesteps is not None:
        config.total_timesteps = args.total_timesteps
    if args.n_envs is not None:
        config.n_envs = args.n_envs
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.no_curriculum:
        config.curriculum_learning = False

    # Create trainer and start training
    trainer = SpacecraftTrainer(config, args.experiment_name)
    trainer.train()


if __name__ == "__main__":
    main()
