#!/usr/bin/env python3
"""
Spacecraft AI Agent Implementation

This module provides the core AI agent class for autonomous spacecraft docking.
The agent integrates neural networks, handles training/inference, and provides
a clean interface for interaction with the simulation environment.
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import pickle
import time
from dataclasses import dataclass
from abc import ABC, abstractmethod

from ..networks.spacecraft_networks import (
    SpacecraftActorCriticNetwork,
    SpacecraftPolicyNetwork,
    SpacecraftValueNetwork,
    LSTMSpacecraftNetwork,
    AttentionSpacecraftNetwork,
    HierarchicalSpacecraftNetwork,
    SafetyAwareSpacecraftNetwork,
    create_network,
    count_parameters
)


@dataclass
class AgentConfig:
    """Configuration for spacecraft AI agent."""
    # Network architecture
    network_type: str = "actor_critic"
    observation_dim: int = 21
    action_dim: int = 6
    hidden_dims: List[int] = None
    use_lstm: bool = False
    use_attention: bool = False
    use_safety_constraints: bool = True

    # Training parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Model parameters
    normalize_advantages: bool = True
    use_orthogonal_init: bool = True
    activation: str = "tanh"
    dropout_rate: float = 0.1

    # Device and performance
    device: str = "auto"
    mixed_precision: bool = False

    def __post_init__(self):
        """Set default hidden dimensions if not provided."""
        if self.hidden_dims is None:
            self.hidden_dims = [512, 256]


class BaseSpacecraftAgent(ABC):
    """Base class for spacecraft AI agents."""

    def __init__(self, config: AgentConfig):
        """Initialize base agent."""
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Set device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

        self.logger.info(f"Using device: {self.device}")

        # Initialize networks
        self._create_networks()

        # Training state
        self.training_step = 0
        self.episode_count = 0
        self.total_timesteps = 0

        # Performance tracking
        self.performance_metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'success_rates': [],
            'training_losses': []
        }

    @abstractmethod
    def _create_networks(self):
        """Create neural networks for the agent."""
        pass

    @abstractmethod
    def get_action(self, observation: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Get action from observation."""
        pass

    @abstractmethod
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform one training step."""
        pass

    def save_model(self, filepath: Union[str, Path]) -> None:
        """Save agent model and configuration."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'config': self.config,
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'total_timesteps': self.total_timesteps,
            'performance_metrics': self.performance_metrics,
            'model_state_dict': self.policy_network.state_dict() if hasattr(self, 'policy_network') else None
        }

        # Add value network if exists
        if hasattr(self, 'value_network'):
            save_dict['value_state_dict'] = self.value_network.state_dict()

        torch.save(save_dict, filepath)
        self.logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: Union[str, Path]) -> None:
        """Load agent model and configuration."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device)

        # Load training state
        self.training_step = checkpoint.get('training_step', 0)
        self.episode_count = checkpoint.get('episode_count', 0)
        self.total_timesteps = checkpoint.get('total_timesteps', 0)
        self.performance_metrics = checkpoint.get('performance_metrics', self.performance_metrics)

        # Load model state
        if hasattr(self, 'policy_network') and 'model_state_dict' in checkpoint:
            self.policy_network.load_state_dict(checkpoint['model_state_dict'])

        if hasattr(self, 'value_network') and 'value_state_dict' in checkpoint:
            self.value_network.load_state_dict(checkpoint['value_state_dict'])

        self.logger.info(f"Model loaded from {filepath}")


class PPOSpacecraftAgent(BaseSpacecraftAgent):
    """PPO-based spacecraft agent implementation."""

    def __init__(self, config: AgentConfig):
        """Initialize PPO agent."""
        super().__init__(config)

        # Create optimizer
        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=config.learning_rate
        )

        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if config.mixed_precision else None

        self.logger.info(f"PPO Agent initialized with {count_parameters(self.policy_network):,} parameters")

    def _create_networks(self):
        """Create actor-critic network."""
        network_config = {
            'observation_dim': self.config.observation_dim,
            'action_dim': self.config.action_dim,
            'shared_layers': self.config.hidden_dims,
            'actor_layers': [128],
            'critic_layers': [128],
            'activation': self.config.activation,
            'dropout_rate': self.config.dropout_rate,
            'use_orthogonal_init': self.config.use_orthogonal_init
        }

        self.policy_network = SpacecraftActorCriticNetwork(**network_config)
        self.policy_network.to(self.device)

        # Set to training mode
        self.policy_network.train()

    def get_action(self, observation: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Get action from observation using the policy network.

        Args:
            observation: Current observation
            deterministic: Whether to use deterministic action selection

        Returns:
            action: Selected action
            action_info: Additional information about the action
        """
        self.policy_network.eval()

        with torch.no_grad():
            # Convert observation to tensor
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)

            # Get action distribution
            action_mean, action_logstd, value = self.policy_network(obs_tensor)

            if deterministic:
                # Use mean action for deterministic behavior
                action = action_mean
                log_prob = None
            else:
                # Sample from distribution
                action_std = torch.exp(action_logstd)
                dist = torch.distributions.Normal(action_mean, action_std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)

            # Convert to numpy
            action_np = action.squeeze(0).cpu().numpy()
            value_np = value.squeeze(0).cpu().numpy()

            action_info = {
                'value': value_np,
                'log_prob': log_prob.cpu().numpy() if log_prob is not None else None,
                'action_mean': action_mean.squeeze(0).cpu().numpy(),
                'action_std': torch.exp(action_logstd).squeeze(0).cpu().numpy()
            }

        self.policy_network.train()
        return action_np, action_info

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform PPO training step.

        Args:
            batch: Training batch with observations, actions, rewards, etc.

        Returns:
            Dictionary with training metrics
        """
        # Extract batch data
        observations = batch['observations'].to(self.device)
        actions = batch['actions'].to(self.device)
        old_log_probs = batch['log_probs'].to(self.device)
        values = batch['values'].to(self.device)
        returns = batch['returns'].to(self.device)
        advantages = batch['advantages'].to(self.device)

        # Normalize advantages
        if self.config.normalize_advantages and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Forward pass
        if self.scaler:
            with torch.cuda.amp.autocast():
                log_probs, new_values, entropy = self.policy_network.evaluate_actions(observations, actions)

                # PPO loss calculation
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range) * advantages

                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                if self.config.value_loss_coef > 0:
                    value_loss = nn.MSELoss()(new_values, returns)
                    value_loss = self.config.value_loss_coef * value_loss
                else:
                    value_loss = torch.tensor(0.0, device=self.device)

                # Entropy loss
                entropy_loss = -self.config.entropy_coef * entropy.mean()

                # Total loss
                total_loss = policy_loss + value_loss + entropy_loss
        else:
            log_probs, new_values, entropy = self.policy_network.evaluate_actions(observations, actions)

            # PPO loss calculation
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range) * advantages

            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            if self.config.value_loss_coef > 0:
                value_loss = nn.MSELoss()(new_values, returns)
                value_loss = self.config.value_loss_coef * value_loss
            else:
                value_loss = torch.tensor(0.0, device=self.device)

            # Entropy loss
            entropy_loss = -self.config.entropy_coef * entropy.mean()

            # Total loss
            total_loss = policy_loss + value_loss + entropy_loss

        # Backward pass
        self.optimizer.zero_grad()

        if self.scaler:
            self.scaler.scale(total_loss).backward()
            if self.config.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

        # Update training step counter
        self.training_step += 1

        # Calculate metrics
        with torch.no_grad():
            # Approximate KL divergence
            kl_div = (old_log_probs - log_probs).mean()

            # Explained variance
            y_pred = new_values.detach()
            y_true = returns
            var_y = torch.var(y_true)
            explained_var = 1 - torch.var(y_true - y_pred) / (var_y + 1e-8)

            # Clip fraction
            clip_fraction = ((ratio - 1.0).abs() > self.config.clip_range).float().mean()

        metrics = {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'entropy': entropy.mean().item(),
            'kl_divergence': kl_div.item(),
            'explained_variance': explained_var.item(),
            'clip_fraction': clip_fraction.item()
        }

        return metrics

    def update_performance_metrics(self, episode_reward: float, episode_length: int, success: bool):
        """Update performance tracking metrics."""
        self.performance_metrics['episode_rewards'].append(episode_reward)
        self.performance_metrics['episode_lengths'].append(episode_length)
        self.performance_metrics['success_rates'].append(1.0 if success else 0.0)

        # Keep only recent history (last 1000 episodes)
        max_history = 1000
        for key in ['episode_rewards', 'episode_lengths', 'success_rates']:
            if len(self.performance_metrics[key]) > max_history:
                self.performance_metrics[key] = self.performance_metrics[key][-max_history:]

    def get_performance_summary(self) -> Dict[str, float]:
        """Get summary of recent performance."""
        if not self.performance_metrics['episode_rewards']:
            return {}

        recent_rewards = self.performance_metrics['episode_rewards'][-100:]  # Last 100 episodes
        recent_lengths = self.performance_metrics['episode_lengths'][-100:]
        recent_success = self.performance_metrics['success_rates'][-100:]

        return {
            'mean_episode_reward': np.mean(recent_rewards),
            'std_episode_reward': np.std(recent_rewards),
            'mean_episode_length': np.mean(recent_lengths),
            'success_rate': np.mean(recent_success),
            'total_episodes': self.episode_count,
            'total_timesteps': self.total_timesteps,
            'training_steps': self.training_step
        }


class DeepSpaceSpacecraftAgent(PPOSpacecraftAgent):
    """Enhanced agent specifically designed for deep space scenarios."""

    def __init__(self, config: AgentConfig):
        """Initialize deep space agent with enhanced features."""
        # Modify config for deep space scenarios
        config.use_lstm = True
        config.use_attention = True
        config.use_safety_constraints = True

        super().__init__(config)

        # Enhanced features for deep space
        self.communication_delay_buffer = []
        self.autonomous_planning_horizon = 60  # Plan 60 steps ahead
        self.safety_violation_count = 0

        self.logger.info("Deep space agent initialized with enhanced autonomous capabilities")

    def _create_networks(self):
        """Create enhanced network architecture for deep space."""
        if self.config.use_safety_constraints:
            # Use safety-aware network
            network_config = {
                'observation_dim': self.config.observation_dim,
                'action_dim': self.config.action_dim,
                'hidden_dims': self.config.hidden_dims + [256],  # Extra layer for safety
                'safety_layer_dim': 64,
                'dropout_rate': self.config.dropout_rate
            }

            # Create safety-aware policy network
            self.policy_network = SafetyAwareSpacecraftNetwork(**network_config)

            # Create separate value network
            value_config = {
                'observation_dim': self.config.observation_dim,
                'hidden_dims': self.config.hidden_dims,
                'activation': self.config.activation,
                'dropout_rate': self.config.dropout_rate
            }
            self.value_network = SpacecraftValueNetwork(**value_config)

        else:
            # Use standard actor-critic
            super()._create_networks()

        # Move networks to device
        self.policy_network.to(self.device)
        if hasattr(self, 'value_network'):
            self.value_network.to(self.device)

    def get_action(self, observation: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Enhanced action selection with safety awareness."""
        if isinstance(self.policy_network, SafetyAwareSpacecraftNetwork):
            self.policy_network.eval()

            with torch.no_grad():
                obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)

                # Get safety-aware action
                safe_action, safety_info = self.policy_network(obs_tensor)

                # Get value estimate if separate value network exists
                if hasattr(self, 'value_network'):
                    value = self.value_network(obs_tensor)
                else:
                    value = torch.zeros(1, 1)  # Placeholder

                # Convert to numpy
                action_np = safe_action.squeeze(0).cpu().numpy()
                value_np = value.squeeze(0).cpu().numpy()

                # Enhanced action info with safety metrics
                action_info = {
                    'value': value_np,
                    'safety_weight': safety_info['safety_weight'].cpu().numpy(),
                    'violation_scores': {k: v.cpu().numpy() for k, v in safety_info['violation_scores'].items()},
                    'raw_action': safety_info['raw_actions'].squeeze(0).cpu().numpy(),
                    'safety_correction': safety_info['safety_corrections'].squeeze(0).cpu().numpy()
                }

                # Track safety violations
                total_violation = safety_info['total_violation'].cpu().numpy()
                if total_violation > 0.5:  # Threshold for safety concern
                    self.safety_violation_count += 1

            self.policy_network.train()
            return action_np, action_info
        else:
            # Fall back to standard PPO behavior
            return super().get_action(observation, deterministic)

    def plan_autonomous_sequence(self, observation: np.ndarray, steps: int = None) -> List[np.ndarray]:
        """
        Plan a sequence of actions for autonomous operation during communication delays.

        Args:
            observation: Current observation
            steps: Number of steps to plan ahead

        Returns:
            List of planned actions
        """
        if steps is None:
            steps = self.autonomous_planning_horizon

        planned_actions = []
        current_obs = observation.copy()

        # Simple predictive planning (can be enhanced with model-based methods)
        for _ in range(steps):
            action, _ = self.get_action(current_obs, deterministic=True)
            planned_actions.append(action)

            # Simple state prediction (would normally use a dynamics model)
            # For now, just add small perturbations
            current_obs += np.random.normal(0, 0.01, size=current_obs.shape)

        return planned_actions


def create_agent(agent_type: str = "ppo", config: AgentConfig = None) -> BaseSpacecraftAgent:
    """
    Factory function to create different types of spacecraft agents.

    Args:
        agent_type: Type of agent ("ppo", "deep_space")
        config: Agent configuration

    Returns:
        Initialized agent
    """
    if config is None:
        config = AgentConfig()

    agent_types = {
        'ppo': PPOSpacecraftAgent,
        'deep_space': DeepSpaceSpacecraftAgent
    }

    if agent_type not in agent_types:
        raise ValueError(f"Unknown agent type: {agent_type}. Available: {list(agent_types.keys())}")

    return agent_types[agent_type](config)


def test_agent_creation():
    """Test function to verify agent creation works correctly."""
    print("Testing agent creation...")

    # Test basic PPO agent
    config = AgentConfig()
    agent = create_agent("ppo", config)

    print(f"✓ PPO agent created with {count_parameters(agent.policy_network):,} parameters")

    # Test action generation
    dummy_obs = np.random.randn(21)
    action, info = agent.get_action(dummy_obs)

    print(f"✓ Action shape: {action.shape}, Value: {info['value']}")

    # Test deep space agent
    deep_config = AgentConfig(use_safety_constraints=True)
    deep_agent = create_agent("deep_space", deep_config)

    print(f"✓ Deep space agent created")

    # Test safety-aware action
    action, info = deep_agent.get_action(dummy_obs)
    print(f"✓ Safety-aware action generated")
    print(f"  Safety weight: {info.get('safety_weight', 'N/A')}")

    print("All agent tests passed! ✓")


if __name__ == "__main__":
    test_agent_creation()
