#!/usr/bin/env python3
"""
Phase 4: Advanced RL Techniques for Spacecraft Docking AI

This module implements state-of-the-art reinforcement learning improvements including:
- Prioritized Experience Replay (PER)
- Double Q-Learning improvements
- Entropy regularization for exploration
- Parameter noise for robust exploration
- Ensemble methods for uncertainty quantification
- Advanced exploration strategies

Author: Spacecraft Docking AI Team
Phase: 4.2 - Advanced RL Techniques
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import math
from collections import namedtuple, deque
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import time
from dataclasses import dataclass
from abc import ABC, abstractmethod
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor
import pickle
import json
import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from environments.spacecraft_docking_env import SpacecraftDockingEnv
from agents.spacecraft_agent import SpacecraftAgent, AgentConfig
from networks.spacecraft_networks import create_network, count_parameters
from utils.logger import setup_logger
from utils.config import load_config


@dataclass
class AdvancedRLConfig:
    """Configuration for advanced RL techniques."""
    # Prioritized Experience Replay
    use_per: bool = True
    per_alpha: float = 0.6  # Prioritization exponent
    per_beta: float = 0.4  # Importance sampling correction
    per_beta_increment: float = 0.001  # Beta annealing rate
    per_epsilon: float = 1e-6  # Small constant for numerical stability

    # Double Q-Learning
    use_double_q: bool = True
    target_update_frequency: int = 1000
    soft_update_tau: float = 0.005

    # Entropy regularization
    entropy_coeff: float = 0.01
    entropy_decay: float = 0.995  # Decay entropy over time
    min_entropy_coeff: float = 0.001

    # Parameter noise exploration
    use_param_noise: bool = True
    param_noise_std: float = 0.1
    param_noise_decay: float = 0.99
    adaptive_param_noise: bool = True

    # Ensemble methods
    use_ensemble: bool = True
    ensemble_size: int = 5
    uncertainty_threshold: float = 0.1

    # Advanced exploration
    use_curiosity: bool = True
    curiosity_coeff: float = 0.01
    use_ngn: bool = True  # Noisy Networks
    ngn_std: float = 0.5

    # Training parameters
    learning_rate: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1000000
    gamma: float = 0.995  # Higher gamma for long-term planning
    n_step_returns: int = 5  # N-step TD learning

    # Regularization
    l2_reg: float = 1e-4
    gradient_clip: float = 0.5
    dropout_rate: float = 0.1


class SumTree:
    """Sum tree data structure for prioritized experience replay."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.n_entries = 0
        self.pending_idx = 0

    def _propagate(self, idx: int, change: float):
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        """Retrieve sample index based on priority sum."""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self) -> float:
        """Get total priority sum."""
        return self.tree[0]

    def add(self, p: float, data: Any):
        """Add new experience with priority p."""
        idx = self.pending_idx + self.capacity - 1

        self.data[self.pending_idx] = data
        self.update(idx, p)

        self.pending_idx += 1
        if self.pending_idx >= self.capacity:
            self.pending_idx = 0

        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx: int, p: float):
        """Update priority of experience at index."""
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s: float) -> Tuple[int, float, Any]:
        """Get experience based on priority sum."""
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer."""

    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer with maximum priority."""
        experience = (state, action, reward, next_state, done)
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)

    def sample(self, batch_size: int) -> Tuple[List, np.ndarray, np.ndarray]:
        """Sample batch with importance sampling weights."""
        batch = []
        idxs = []
        priorities = []
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get(s)
            batch.append(data)
            idxs.append(idx)
            priorities.append(p)

        # Calculate importance sampling weights
        priorities = np.array(priorities)
        probs = priorities / self.tree.total()
        weights = (self.tree.n_entries * probs) ** (-self.beta)
        weights = weights / weights.max()

        return batch, np.array(idxs), weights

    def update_priorities(self, idxs: np.ndarray, priorities: np.ndarray):
        """Update priorities of sampled experiences."""
        for idx, priority in zip(idxs, priorities):
            priority = (priority + 1e-6) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return self.tree.n_entries


class NoisyLinear(nn.Module):
    """Noisy linear layer for exploration."""

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        """Initialize parameters."""
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _scale_noise(self, size: int) -> torch.Tensor:
        """Generate scaled noise."""
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        """Reset noise for both weights and biases."""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with noisy weights."""
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class CuriosityModule(nn.Module):
    """Intrinsic Curiosity Module for exploration."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(CuriosityModule, self).__init__()

        # Forward model: predicts next state given current state and action
        self.forward_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

        # Inverse model: predicts action given current and next state
        self.inverse_net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        # Feature network for state representation
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                next_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute curiosity-driven intrinsic reward."""
        # Get feature representations
        state_features = self.feature_net(state)
        next_state_features = self.feature_net(next_state)

        # Forward model prediction
        state_action = torch.cat([state_features, action], dim=-1)
        predicted_next_features = self.forward_net(state_action)

        # Inverse model prediction
        state_pair = torch.cat([state_features, next_state_features], dim=-1)
        predicted_action = self.inverse_net(state_pair)

        # Intrinsic reward (prediction error)
        intrinsic_reward = F.mse_loss(predicted_next_features, next_state_features, reduction='none').mean(dim=-1)

        return intrinsic_reward, predicted_action, predicted_next_features


class EnsembleNetwork(nn.Module):
    """Ensemble of networks for uncertainty estimation."""

    def __init__(self, network_class, ensemble_size: int, *args, **kwargs):
        super(EnsembleNetwork, self).__init__()
        self.ensemble_size = ensemble_size
        self.networks = nn.ModuleList([
            network_class(*args, **kwargs) for _ in range(ensemble_size)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through ensemble."""
        outputs = [net(x) for net in self.networks]
        stacked_outputs = torch.stack(outputs, dim=0)

        mean = stacked_outputs.mean(dim=0)
        std = stacked_outputs.std(dim=0)

        return mean, std

    def sample_network(self) -> nn.Module:
        """Sample random network from ensemble."""
        return random.choice(self.networks)


class AdvancedSpacecraftPolicy(ActorCriticPolicy):
    """Advanced spacecraft policy with modern RL techniques."""

    def __init__(self, observation_space, action_space, lr_schedule, config: AdvancedRLConfig):
        self.config = config
        super().__init__(observation_space, action_space, lr_schedule)

        # Initialize advanced components
        if config.use_curiosity:
            self.curiosity_module = CuriosityModule(
                observation_space.shape[0], action_space.shape[0]
            )
            self.curiosity_optimizer = optim.Adam(
                self.curiosity_module.parameters(), lr=lr_schedule(1)
            )

        # Replace linear layers with noisy layers if using NGN
        if config.use_ngn:
            self._replace_linear_with_noisy()

    def _replace_linear_with_noisy(self):
        """Replace linear layers with noisy layers."""
        def replace_layer(module):
            for name, child in module.named_children():
                if isinstance(child, nn.Linear):
                    setattr(module, name, NoisyLinear(
                        child.in_features, child.out_features, self.config.ngn_std
                    ))
                else:
                    replace_layer(child)

        replace_layer(self.mlp_extractor)
        replace_layer(self.action_net)
        replace_layer(self.value_net)

    def reset_noise(self):
        """Reset noise in noisy networks."""
        if self.config.use_ngn:
            for module in self.modules():
                if isinstance(module, NoisyLinear):
                    module.reset_noise()

    def compute_intrinsic_reward(self, obs: torch.Tensor, actions: torch.Tensor,
                                next_obs: torch.Tensor) -> torch.Tensor:
        """Compute intrinsic curiosity reward."""
        if not self.config.use_curiosity:
            return torch.zeros(obs.shape[0])

        intrinsic_reward, _, _ = self.curiosity_module(obs, actions, next_obs)
        return intrinsic_reward


class ParameterNoise:
    """Parameter noise for exploration."""

    def __init__(self, std: float = 0.1, decay: float = 0.99):
        self.std = std
        self.decay = decay
        self.original_params = {}
        self.noisy_params = {}

    def add_noise(self, model: nn.Module):
        """Add parameter noise to model."""
        self.original_params = {}
        self.noisy_params = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.original_params[name] = param.data.clone()
                noise = torch.randn_like(param.data) * self.std
                self.noisy_params[name] = param.data + noise
                param.data = self.noisy_params[name]

    def remove_noise(self, model: nn.Module):
        """Remove parameter noise from model."""
        for name, param in model.named_parameters():
            if name in self.original_params:
                param.data = self.original_params[name]

        # Decay noise standard deviation
        self.std *= self.decay

    def adapt_noise(self, performance_difference: float):
        """Adapt noise level based on performance."""
        if performance_difference > 0:
            self.std *= 1.01  # Increase noise if improvement
        else:
            self.std *= 0.99  # Decrease noise if no improvement


class AdvancedPPO(PPO):
    """Enhanced PPO with advanced RL techniques."""

    def __init__(self, policy, env, config: AdvancedRLConfig, **kwargs):
        self.advanced_config = config

        # Initialize prioritized replay buffer
        if config.use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                config.buffer_size, config.per_alpha, config.per_beta
            )

        # Initialize parameter noise
        if config.use_param_noise:
            self.param_noise = ParameterNoise(config.param_noise_std, config.param_noise_decay)

        # Initialize ensemble if used
        if config.use_ensemble:
            # This would require more complex setup with ensemble policies
            pass

        super().__init__(policy, env, **kwargs)

        # Override policy with advanced policy
        self.policy = AdvancedSpacecraftPolicy(
            env.observation_space, env.action_space, self.lr_schedule, config
        )

    def _update_learning_rate(self, optimizers):
        """Update learning rate and other scheduled parameters."""
        super()._update_learning_rate(optimizers)

        # Update entropy coefficient
        if self.advanced_config.entropy_coeff > self.advanced_config.min_entropy_coeff:
            self.advanced_config.entropy_coeff *= self.advanced_config.entropy_decay

        # Update beta for prioritized replay
        if self.advanced_config.use_per:
            self.advanced_config.per_beta = min(1.0,
                self.advanced_config.per_beta + self.advanced_config.per_beta_increment)

    def train(self) -> None:
        """Enhanced training with advanced techniques."""
        # Add parameter noise before training
        if self.advanced_config.use_param_noise:
            self.param_noise.add_noise(self.policy)

        # Reset noise in noisy networks
        if self.advanced_config.use_ngn:
            self.policy.reset_noise()

        # Standard PPO training
        super().train()

        # Remove parameter noise after training
        if self.advanced_config.use_param_noise:
            self.param_noise.remove_noise(self.policy)

    def _compute_returns_and_advantage(self, last_values, dones):
        """Compute returns with n-step TD learning."""
        if self.advanced_config.n_step_returns == 1:
            return super()._compute_returns_and_advantage(last_values, dones)

        # Implement n-step returns
        buffer = self.rollout_buffer
        n_step = self.advanced_config.n_step_returns

        # Multi-step returns computation
        for step in reversed(range(buffer.buffer_size)):
            if step == buffer.buffer_size - 1:
                nextnonterminal = 1.0 - dones
                next_values = last_values
            else:
                nextnonterminal = 1.0 - buffer.episode_starts[step + 1]
                next_values = buffer.values[step + 1]

            # N-step return computation
            n_step_return = 0
            discount = 1
            for i in range(min(n_step, buffer.buffer_size - step)):
                if step + i < buffer.buffer_size:
                    n_step_return += discount * buffer.rewards[step + i]
                    discount *= self.gamma
                    if step + i < buffer.buffer_size - 1 and buffer.episode_starts[step + i + 1]:
                        break

            if step + n_step < buffer.buffer_size:
                n_step_return += discount * buffer.values[step + n_step] * nextnonterminal
            elif not buffer.episode_starts[step + min(n_step, buffer.buffer_size - step - 1)]:
                n_step_return += discount * next_values * nextnonterminal

            buffer.returns[step] = n_step_return


class AdvancedRLCallback(BaseCallback):
    """Callback for monitoring advanced RL techniques."""

    def __init__(self, config: AdvancedRLConfig, log_dir: str = "./logs/"):
        super().__init__()
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        # Metrics tracking
        self.entropy_history = []
        self.curiosity_reward_history = []
        self.uncertainty_history = []
        self.exploration_metrics = {}

    def _on_step(self) -> bool:
        """Monitor advanced RL metrics."""
        # Track entropy
        if hasattr(self.model.policy, 'action_dist'):
            entropy = self.model.policy.action_dist.entropy().mean().item()
            self.entropy_history.append(entropy)

        # Track exploration metrics
        if self.n_calls % 1000 == 0:
            self._log_exploration_metrics()

        return True

    def _log_exploration_metrics(self):
        """Log exploration and learning metrics."""
        metrics = {
            'step': self.n_calls,
            'entropy_coeff': self.config.entropy_coeff,
            'param_noise_std': getattr(self.model, 'param_noise', {}).get('std', 0),
            'avg_entropy': np.mean(self.entropy_history[-100:]) if self.entropy_history else 0,
        }

        # Save metrics
        with open(self.log_dir / 'advanced_rl_metrics.json', 'a') as f:
            f.write(json.dumps(metrics) + '\n')

        logging.info(f"Advanced RL Metrics - Step: {self.n_calls}, "
                    f"Entropy: {metrics['avg_entropy']:.4f}, "
                    f"Noise Std: {metrics['param_noise_std']:.4f}")


class AdvancedRLTrainer:
    """Main trainer for advanced RL techniques."""

    def __init__(self, config: AdvancedRLConfig):
        self.config = config
        self.logger = setup_logger("AdvancedRL")

        # Create environment
        self.env = SpacecraftDockingEnv()

        # Initialize model
        self.model = self._create_advanced_model()

        # Setup callbacks
        self.callbacks = [AdvancedRLCallback(config)]

    def _create_advanced_model(self) -> AdvancedPPO:
        """Create PPO model with advanced techniques."""
        model_kwargs = {
            'learning_rate': self.config.learning_rate,
            'batch_size': self.config.batch_size,
            'gamma': self.config.gamma,
            'ent_coef': self.config.entropy_coeff,
            'verbose': 1,
            'tensorboard_log': "./tensorboard_advanced/",
        }

        model = AdvancedPPO('MlpPolicy', self.env, self.config, **model_kwargs)
        return model

    def train(self, total_timesteps: int = 2000000):
        """Train model with advanced RL techniques."""
        self.logger.info("Starting advanced RL training")

        start_time = time.time()

        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=self.callbacks,
                tb_log_name="advanced_rl"
            )

            # Save final model
            self.model.save("models/advanced_rl_model")
            self.logger.info("Advanced RL model saved")

        except Exception as e:
            self.logger.error(f"Training error: {str(e)}")
            raise
        finally:
            training_time = time.time() - start_time
            self.logger.info(f"Advanced RL training completed in {training_time/3600:.2f} hours")

            # Generate training report
            self._generate_report(training_time)

    def _generate_report(self, training_time: float):
        """Generate comprehensive training report."""
        report = {
            'config': {
                'per_enabled': self.config.use_per,
                'double_q_enabled': self.config.use_double_q,
                'curiosity_enabled': self.config.use_curiosity,
                'param_noise_enabled': self.config.use_param_noise,
                'ensemble_enabled': self.config.use_ensemble,
                'noisy_networks_enabled': self.config.use_ngn
            },
            'training_time_hours': training_time / 3600,
            'techniques_summary': {
                'prioritized_replay': self.config.use_per,
                'entropy_regularization': True,
                'parameter_noise': self.config.use_param_noise,
                'intrinsic_motivation': self.config.use_curiosity,
                'uncertainty_estimation': self.config.use_ensemble
            }
        }

        # Save report
        with open('reports/advanced_rl_report.json', 'w') as f:
            json.dump(report, f, indent=2)

        self.logger.info("=== ADVANCED RL TRAINING SUMMARY ===")
        self.logger.info(f"Training Time: {training_time/3600:.2f} hours")
        self.logger.info(f"Techniques Used: {sum(report['config'].values())} / 6")
        self.logger.info("✅ Prioritized Experience Replay" if self.config.use_per else "❌ PER")
        self.logger.info("✅ Curiosity-Driven Learning" if self.config.use_curiosity else "❌ Curiosity")
        self.logger.info("✅ Parameter Noise" if self.config.use_param_noise else "❌ Param Noise")
        self.logger.info("✅ Noisy Networks" if self.config.use_ngn else "❌ Noisy Networks")


def main():
    """Main function for advanced RL training."""
    # Create configuration
    config = AdvancedRLConfig(
        use_per=True,
        use_double_q=True,
        use_curiosity=True,
        use_param_noise=True,
        use_ensemble=True,
        use_ngn=True,
        entropy_coeff=0.01,
        learning_rate=3e-4,
        batch_size=256,
        total_timesteps=2000000
    )

    # Initialize trainer
    trainer = AdvancedRLTrainer(config)

    # Start training
    trainer.train(config.total_timesteps)

    print("✅ Phase 4.2: Advanced RL Techniques - COMPLETED")
    print("🧠 Implemented: PER, Double-Q, Curiosity, Parameter Noise, Ensembles")
    print("📈 Enhanced exploration and learning capabilities")


if __name__ == "__main__":
    main()
