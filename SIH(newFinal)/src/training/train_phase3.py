#!/usr/bin/env python3
"""
Phase 3 Advanced Training Script for Autonomous Spacecraft Docking AI

This script implements Phase 3 training with enhanced architecture features:
- Hierarchical neural networks (strategic + tactical + safety layers)
- Advanced sensor processing and fusion
- Comprehensive safety constraint systems
- Predictive safety and emergency protocols
- Multi-objective optimization with safety-aware rewards
- Uncertainty quantification and robust decision making

The training system is designed for production deployment in deep space
missions where autonomous operation is critical due to communication delays.
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Core ML imports
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed

# Project imports
from src.environments.spacecraft_docking_env import SpacecraftDockingEnv
from src.interfaces.base_interface import SimulationConfig
from src.interfaces.mock_simulator import MockSimulatorInterface
from src.networks.hierarchical_networks import (
    HierarchicalSpacecraftNetwork,
    HierarchicalConfig,
    create_hierarchical_network
)
from src.networks.sensor_processing import (
    ComprehensiveSensorProcessor,
    SensorConfig,
    create_sensor_processor
)
from src.networks.safety_constraints import (
    ComprehensiveSafetySystem,
    SafetyConfig,
    create_safety_system
)
from src.utils.reward_functions import DeepSpaceRewardCalculator
from src.utils.training_callbacks import (
    DeepSpaceTrainingCallback,
    CurriculumLearningCallback,
    EarlyStoppingCallback
)
from src.utils.logging_utils import setup_training_logger


class Phase3Config:
    """Advanced configuration for Phase 3 training."""

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        # Basic training parameters
        self.total_timesteps = 5_000_000  # Longer training for complex architecture
        self.n_envs = 8  # More environments for better sampling
        self.learning_rate = 1e-4  # Lower learning rate for stability
        self.batch_size = 256  # Larger batches for complex networks
        self.n_steps = 4096  # Longer rollouts for hierarchical planning
        self.n_epochs = 20  # More epochs for complex loss landscape
        self.gamma = 0.995  # Higher discount for long-term planning
        self.gae_lambda = 0.98
        self.clip_range = 0.15  # Tighter clipping for stability

        # Advanced RL parameters
        self.ent_coef = 0.005  # Lower entropy for more deterministic behavior
        self.vf_coef = 0.25  # Lower value function weight
        self.max_grad_norm = 0.3  # Tighter gradient clipping

        # Phase 3 specific parameters
        self.use_hierarchical_networks = True
        self.use_advanced_sensors = True
        self.use_safety_constraints = True
        self.use_uncertainty_estimation = True

        # Hierarchical network configuration
        self.hierarchical_config = HierarchicalConfig(
            strategic_hidden_dim=512,
            strategic_lstm_layers=3,
            tactical_hidden_dim=256,
            tactical_lstm_layers=2,
            enable_uncertainty=True,
            max_comm_delay=24.0
        )

        # Sensor processing configuration
        self.sensor_config = SensorConfig(
            fusion_hidden_dim=384,
            fusion_layers=4,
            attention_heads=12
        )

        # Safety system configuration
        self.safety_config = SafetyConfig(
            max_thrust=100.0,
            max_torque=10.0,
            min_fuel_reserve=0.15,
            prediction_horizon=100,
            safety_probability_threshold=0.98
        )

        # Multi-objective reward weights
        self.fuel_efficiency_weight = 0.35
        self.safety_margin_weight = 0.45  # Higher safety weight
        self.time_efficiency_weight = 0.15
        self.communication_delay_penalty = 0.05

        # Advanced training features
        self.curriculum_learning = True
        self.difficulty_stages = [0.1, 0.25, 0.4, 0.6, 0.8, 1.0]  # More stages
        self.progressive_complexity = True
        self.adaptive_safety_margins = True

        # Evaluation and logging
        self.eval_freq = 25000
        self.save_freq = 100000
        self.log_interval = 500
        self.seed = 42

        # Mission readiness criteria (stricter for Phase 3)
        self.target_success_rate = 0.98
        self.target_fuel_efficiency = 0.85
        self.max_safety_violations = 0.02

        # Update with provided config
        if config_dict:
            self.__dict__.update(config_dict)


class Phase3SpacecraftPolicy(ActorCriticPolicy):
    """
    Advanced spacecraft policy integrating hierarchical networks,
    sensor processing, and safety constraints.
    """

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        # Extract configurations from kwargs
        self.phase3_config = kwargs.pop('phase3_config', Phase3Config())

        # Initialize parent policy
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        # Initialize Phase 3 components
        self._init_phase3_components()

    def _init_phase3_components(self):
        """Initialize Phase 3 neural network components."""
        obs_dim = self.observation_space.shape[0]
        action_dim = self.action_space.shape[0]

        # Calculate effective observation dimension after sensor processing
        effective_obs_dim = obs_dim
        if self.phase3_config.use_advanced_sensors:
            # Add sensor output dimension (estimated_state is 12-dimensional)
            effective_obs_dim += self.phase3_config.sensor_config.state_dim

        # Hierarchical network
        if self.phase3_config.use_hierarchical_networks:
            self.hierarchical_net = create_hierarchical_network(
                effective_obs_dim, action_dim, self.phase3_config.hierarchical_config
            )

        # Sensor processor
        if self.phase3_config.use_advanced_sensors:
            self.sensor_processor = create_sensor_processor(
                self.phase3_config.sensor_config
            )

        # Safety system
        if self.phase3_config.use_safety_constraints:
            self.safety_system = create_safety_system(
                self.phase3_config.safety_config
            )

    def forward(self, obs, deterministic=False):
        """Forward pass with Phase 3 enhancements."""
        batch_size = obs.shape[0]
        device = obs.device

        # Process observations through sensor system (if enabled)
        if self.phase3_config.use_advanced_sensors:
            # Mock sensor data (in real implementation, this would come from environment)
            sensor_data = self._create_mock_sensor_data(obs, device)
            control_input = torch.zeros(batch_size, 6, device=device)
            radiation_level = torch.rand(batch_size, 1, device=device) * 0.1

            sensor_output = self.sensor_processor(
                sensor_data, control_input, radiation_level
            )
            processed_obs = torch.cat([obs, sensor_output['estimated_state']], dim=-1)
        else:
            processed_obs = obs

        # Get actions from hierarchical network (if enabled)
        if self.phase3_config.use_hierarchical_networks:
            # Prepare inputs for hierarchical network
            obs_sequence = processed_obs.unsqueeze(1)  # Add sequence dimension
            comm_delay = torch.rand(batch_size, 1, device=device) * 24.0

            hierarchical_output = self.hierarchical_net(
                obs_sequence, comm_delay,
                return_uncertainty=self.phase3_config.use_uncertainty_estimation
            )

            proposed_actions = hierarchical_output['actions']
            action_confidence = hierarchical_output['action_confidence']
        else:
            # Fallback to standard policy
            latent_pi, latent_vf, _ = self._get_latent(processed_obs)
            proposed_actions = self.action_net(latent_pi)
            action_confidence = torch.ones(batch_size, 1, device=device)

        # Apply safety constraints (if enabled)
        if self.phase3_config.use_safety_constraints:
            # Mock additional safety inputs
            sensor_health = torch.rand(batch_size, 5, device=device) * 0.5 + 0.5
            radiation_level = torch.rand(batch_size, 1, device=device) * 0.1

            safety_output = self.safety_system(
                proposed_actions, obs, sensor_health, radiation_level
            )

            final_actions = safety_output['safe_actions']
            safety_score = safety_output['safety_score']
        else:
            final_actions = proposed_actions
            safety_score = torch.ones(batch_size, device=device)

        # Value estimation
        if hasattr(self, 'hierarchical_net') and self.phase3_config.use_hierarchical_networks:
            values = hierarchical_output['value']
        else:
            latent_pi, latent_vf, _ = self._get_latent(processed_obs)
            values = self.value_net(latent_vf)

        # Log probabilities (simplified for demonstration)
        log_prob = torch.zeros(batch_size, device=device)

        return final_actions, values, log_prob

    def _create_mock_sensor_data(self, obs: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
        """Create mock sensor data for testing (replace with real sensor interface)."""
        batch_size = obs.shape[0]
        config = self.phase3_config.sensor_config

        return {
            'camera': torch.randn(batch_size, config.camera_features, device=device),
            'lidar': torch.randn(batch_size, config.lidar_points, device=device),
            'radar': torch.randn(batch_size, config.radar_features, device=device),
            'imu': torch.randn(batch_size, config.imu_dim, device=device),
            'star_tracker': torch.randn(batch_size, config.star_tracker_dim, device=device)
        }


class Phase3Trainer:
    """Advanced trainer for Phase 3 spacecraft docking AI."""

    def __init__(self, config: Phase3Config, experiment_name: str = None):
        self.config = config
        self.experiment_name = experiment_name or f"phase3_spacecraft_docking_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Setup directories
        self.experiment_dir = Path("experiments") / self.experiment_name
        self.log_dir = self.experiment_dir / "logs"
        self.model_dir = self.experiment_dir / "models"
        self.eval_dir = self.experiment_dir / "eval"

        # Create directories
        for directory in [self.experiment_dir, self.log_dir, self.model_dir, self.eval_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = setup_training_logger(
            name="phase3_trainer",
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
        """Create Phase 3 training environment."""

        # Create enhanced simulator configuration
        sim_config = SimulationConfig(
            timestep=0.05,  # Higher frequency for better control
            max_simulation_time=3600.0,
            real_time_factor=0.0  # Run as fast as possible
        )

        env = SpacecraftDockingEnv(
            simulator_type='mock',
            max_episode_steps=2000,  # Longer episodes for complex scenarios
            normalize_observations=True,
            normalize_actions=True
        )

        return env

    def create_vectorized_env(self, difficulty: float = 1.0) -> DummyVecEnv:
        """Create vectorized training environment."""

        def make_env(rank: int):
            def _init():
                env = self.create_environment(difficulty=difficulty)
                # Use VecMonitor for better logging
                return env
            set_random_seed(self.config.seed + rank)
            return _init

        env_fns = [make_env(i) for i in range(self.config.n_envs)]
        vec_env = DummyVecEnv(env_fns)
        vec_env = VecMonitor(vec_env, str(self.log_dir))

        return vec_env

    def create_model(self, env) -> PPO:
        """Create Phase 3 PPO model with enhanced architecture."""

        # Custom policy kwargs for Phase 3
        policy_kwargs = {
            'net_arch': {
                'pi': [512, 512, 256],  # Larger policy network
                'vf': [512, 512, 256]   # Larger value network
            },
            'activation_fn': nn.ReLU,
            'ortho_init': True,
            'phase3_config': self.config  # Pass Phase 3 configuration
        }

        model = PPO(
            policy=Phase3SpacecraftPolicy,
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
            tensorboard_log=str(self.log_dir),
            device="auto"
        )

        return model

    def setup_callbacks(self):
        """Setup Phase 3 training callbacks."""

        callbacks = []

        # Deep space training callback with Phase 3 metrics
        deep_space_callback = DeepSpaceTrainingCallback(
            log_dir=self.log_dir,
            reward_calculator=self.reward_calculator,
            log_freq=self.config.log_interval,
            plot_freq=50000,
            verbose=1
        )
        callbacks.append(deep_space_callback)

        # Enhanced curriculum learning
        if self.config.curriculum_learning:
            curriculum_callback = CurriculumLearningCallback(
                difficulty_stages=self.config.difficulty_stages,
                progression_threshold=0.85,  # Higher threshold for Phase 3
                stability_window=50000,  # Longer stability requirement
                min_episodes_per_stage=200,
                verbose=1
            )
            callbacks.append(curriculum_callback)

        # Stricter early stopping for mission readiness
        early_stopping_callback = EarlyStoppingCallback(
            min_success_rate=self.config.target_success_rate,
            min_fuel_efficiency=self.config.target_fuel_efficiency,
            max_safety_violations=self.config.max_safety_violations,
            patience_steps=200000,  # Longer patience for complex training
            evaluation_window=100,
            verbose=1
        )
        callbacks.append(early_stopping_callback)

        return CallbackList(callbacks)

    def train(self):
        """Execute Phase 3 training."""

        self.logger.info("="*80)
        self.logger.info("🚀 AUTONOMOUS SPACECRAFT DOCKING AI - PHASE 3 TRAINING")
        self.logger.info("="*80)
        self.logger.info(f"Experiment: {self.experiment_name}")
        self.logger.info(f"Total timesteps: {self.config.total_timesteps:,}")
        self.logger.info(f"Parallel environments: {self.config.n_envs}")
        self.logger.info(f"Hierarchical networks: {self.config.use_hierarchical_networks}")
        self.logger.info(f"Advanced sensors: {self.config.use_advanced_sensors}")
        self.logger.info(f"Safety constraints: {self.config.use_safety_constraints}")
        self.logger.info(f"Uncertainty estimation: {self.config.use_uncertainty_estimation}")

        # Save configuration
        config_path = self.experiment_dir / "phase3_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False)

        try:
            start_time = datetime.now()

            # Create training environment
            self.logger.info("🌍 Creating Phase 3 training environment...")
            if self.config.curriculum_learning:
                initial_difficulty = self.config.difficulty_stages[0]
            else:
                initial_difficulty = 1.0

            self.env = self.create_vectorized_env(difficulty=initial_difficulty)
            self.logger.info(f"✅ Environment created with {self.config.n_envs} parallel instances")

            # Create evaluation environment
            self.eval_env = self.create_environment(difficulty=1.0, eval_mode=True)

            # Create Phase 3 model
            self.logger.info("🧠 Creating Phase 3 neural network architecture...")
            self.model = self.create_model(self.env)

            # Calculate model parameters
            total_params = sum(p.numel() for p in self.model.policy.parameters() if p.requires_grad)
            self.logger.info(f"✅ Model created with {total_params:,} trainable parameters")

            # Setup callbacks
            callbacks = self.setup_callbacks()

            # Execute training
            self.logger.info("🎯 Starting Phase 3 training...")
            self.model.learn(
                total_timesteps=self.config.total_timesteps,
                callback=callbacks,
                log_interval=self.config.log_interval,
                progress_bar=True
            )

            # Save final model
            final_model_path = self.model_dir / "phase3_final_model.zip"
            self.model.save(str(final_model_path))

            # Training complete
            end_time = datetime.now()
            training_duration = end_time - start_time

            self.logger.info("="*80)
            self.logger.info("🎉 PHASE 3 TRAINING COMPLETED SUCCESSFULLY!")
            self.logger.info(f"⏱️  Total training time: {training_duration}")
            self.logger.info(f"💾 Final model saved: {final_model_path}")
            self.logger.info(f"📊 Experiment logs: {self.log_dir}")
            self.logger.info("="*80)

            # Generate training summary
            self._generate_training_summary(training_duration)

        except Exception as e:
            self.logger.error(f"❌ Phase 3 training failed: {str(e)}")
            raise

        finally:
            # Cleanup
            if self.env:
                self.env.close()
            if self.eval_env:
                self.eval_env.close()

    def _generate_training_summary(self, training_duration):
        """Generate comprehensive training summary."""

        summary_path = self.experiment_dir / "training_summary.md"

        with open(summary_path, 'w') as f:
            f.write("# Phase 3 Training Summary\n\n")
            f.write(f"## Experiment: {self.experiment_name}\n\n")
            f.write(f"**Training Duration:** {training_duration}\n")
            f.write(f"**Total Timesteps:** {self.config.total_timesteps:,}\n")
            f.write(f"**Parallel Environments:** {self.config.n_envs}\n\n")

            f.write("## Phase 3 Features\n\n")
            f.write(f"- **Hierarchical Networks:** {'✅' if self.config.use_hierarchical_networks else '❌'}\n")
            f.write(f"- **Advanced Sensor Processing:** {'✅' if self.config.use_advanced_sensors else '❌'}\n")
            f.write(f"- **Safety Constraint System:** {'✅' if self.config.use_safety_constraints else '❌'}\n")
            f.write(f"- **Uncertainty Estimation:** {'✅' if self.config.use_uncertainty_estimation else '❌'}\n\n")

            f.write("## Training Configuration\n\n")
            f.write(f"- Learning Rate: {self.config.learning_rate}\n")
            f.write(f"- Batch Size: {self.config.batch_size}\n")
            f.write(f"- Rollout Length: {self.config.n_steps}\n")
            f.write(f"- Training Epochs: {self.config.n_epochs}\n")
            f.write(f"- Discount Factor: {self.config.gamma}\n\n")

            f.write("## Mission Readiness Targets\n\n")
            f.write(f"- Success Rate: {self.config.target_success_rate:.1%}\n")
            f.write(f"- Fuel Efficiency: {self.config.target_fuel_efficiency:.1%}\n")
            f.write(f"- Max Safety Violations: {self.config.max_safety_violations:.1%}\n\n")


def load_phase3_config(config_path: str) -> Phase3Config:
    """Load Phase 3 configuration from YAML file."""

    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        print("Using default Phase 3 configuration")
        return Phase3Config()

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    return Phase3Config(config_dict)


def main():
    """Main Phase 3 training script entry point."""

    parser = argparse.ArgumentParser(description="Train Phase 3 Autonomous Spacecraft Docking AI")
    parser.add_argument("--config", type=str, default="configs/phase3_training.yaml",
                       help="Path to Phase 3 training configuration")
    parser.add_argument("--experiment-name", type=str, default=None,
                       help="Name for this training experiment")
    parser.add_argument("--total-timesteps", type=int, default=None,
                       help="Total training timesteps (overrides config)")
    parser.add_argument("--n-envs", type=int, default=None,
                       help="Number of parallel environments")
    parser.add_argument("--learning-rate", type=float, default=None,
                       help="Learning rate (overrides config)")
    parser.add_argument("--disable-hierarchical", action="store_true",
                       help="Disable hierarchical networks")
    parser.add_argument("--disable-sensors", action="store_true",
                       help="Disable advanced sensor processing")
    parser.add_argument("--disable-safety", action="store_true",
                       help="Disable safety constraint system")
    parser.add_argument("--no-curriculum", action="store_true",
                       help="Disable curriculum learning")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")

    args = parser.parse_args()

    # Set random seed
    set_random_seed(args.seed)

    # Load configuration
    config = load_phase3_config(args.config)

    # Override config with command line arguments
    if args.total_timesteps is not None:
        config.total_timesteps = args.total_timesteps
    if args.n_envs is not None:
        config.n_envs = args.n_envs
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.disable_hierarchical:
        config.use_hierarchical_networks = False
    if args.disable_sensors:
        config.use_advanced_sensors = False
    if args.disable_safety:
        config.use_safety_constraints = False
    if args.no_curriculum:
        config.curriculum_learning = False

    # Update seed
    config.seed = args.seed

    print("="*80)
    print("🚀 PHASE 3: ENHANCED ARCHITECTURE TRAINING")
    print("="*80)
    print(f"Configuration loaded from: {args.config}")
    print(f"Total timesteps: {config.total_timesteps:,}")
    print(f"Parallel environments: {config.n_envs}")
    print(f"Enhanced features enabled:")
    print(f"  - Hierarchical Networks: {'✅' if config.use_hierarchical_networks else '❌'}")
    print(f"  - Advanced Sensors: {'✅' if config.use_advanced_sensors else '❌'}")
    print(f"  - Safety Constraints: {'✅' if config.use_safety_constraints else '❌'}")
    print(f"  - Uncertainty Estimation: {'✅' if config.use_uncertainty_estimation else '❌'}")
    print("="*80)

    try:
        # Create and run Phase 3 trainer
        trainer = Phase3Trainer(config, args.experiment_name)
        trainer.train()

        print("\n🎉 Phase 3 training completed successfully!")
        print(f"Experiment results saved in: {trainer.experiment_dir}")

    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
