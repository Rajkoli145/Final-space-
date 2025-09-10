#!/usr/bin/env python3
"""
Hierarchical Neural Networks for Deep Space Spacecraft Docking

This module implements hierarchical neural network architectures specifically
designed for autonomous spacecraft docking in deep space environments where
communication delays prevent real-time human intervention.

The hierarchical approach separates:
1. Strategic Planning: High-level trajectory planning and decision making
2. Tactical Control: Low-level control actions and immediate responses
3. Safety Monitoring: Continuous constraint checking and emergency protocols

Key Features:
- LSTM-based long-term planning for communication blackouts
- Attention mechanisms for multi-sensor fusion
- Uncertainty quantification for decision confidence
- Hierarchical action spaces for strategic/tactical separation
- Adaptive temporal horizons based on mission phase
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
import math


@dataclass
class HierarchicalConfig:
    """Configuration for hierarchical network architecture."""

    # Strategic planner configuration
    strategic_hidden_dim: int = 256
    strategic_lstm_layers: int = 2
    strategic_sequence_length: int = 50
    strategic_planning_horizon: int = 100

    # Tactical controller configuration
    tactical_hidden_dim: int = 128
    tactical_lstm_layers: int = 1
    tactical_sequence_length: int = 10
    tactical_control_frequency: int = 10

    # Attention mechanism configuration
    attention_dim: int = 256  # Match strategic_hidden_dim
    attention_heads: int = 8

    # Safety monitor configuration
    safety_hidden_dim: int = 64
    safety_threshold_learning: bool = True

    # Uncertainty quantification
    enable_uncertainty: bool = True
    uncertainty_samples: int = 10

    # Communication delay modeling
    max_comm_delay: float = 24.0  # minutes
    delay_embedding_dim: int = 32


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for sensor fusion."""

    def __init__(self, input_dim: int, attention_dim: int, num_heads: int):
        super().__init__()
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads

        assert attention_dim % num_heads == 0, "attention_dim must be divisible by num_heads"

        self.query_projection = nn.Linear(input_dim, attention_dim)
        self.key_projection = nn.Linear(input_dim, attention_dim)
        self.value_projection = nn.Linear(input_dim, attention_dim)
        self.output_projection = nn.Linear(attention_dim, input_dim)

        self.dropout = nn.Dropout(0.1)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = query.shape

        # Project inputs
        Q = self.query_projection(query)  # [batch_size, seq_len, attention_dim]
        K = self.key_projection(key)
        V = self.value_projection(value)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        context = torch.matmul(attention_weights, V)

        # Concatenate heads and project back to input dimension
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.attention_dim
        )
        output = self.output_projection(context)

        return output, attention_weights.mean(dim=1)  # Average attention across heads


class UncertaintyLayer(nn.Module):
    """Bayesian layer for uncertainty quantification."""

    def __init__(self, input_dim: int, output_dim: int, num_samples: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_samples = num_samples

        # Mean and variance parameters for weights
        self.weight_mu = nn.Parameter(torch.randn(output_dim, input_dim))
        self.weight_rho = nn.Parameter(torch.randn(output_dim, input_dim))

        # Mean and variance parameters for bias
        self.bias_mu = nn.Parameter(torch.randn(output_dim))
        self.bias_rho = nn.Parameter(torch.randn(output_dim))

        # Initialize parameters
        self._initialize_parameters()

    def _initialize_parameters(self):
        """Initialize parameters with reasonable values."""
        nn.init.xavier_normal_(self.weight_mu)
        nn.init.constant_(self.weight_rho, -3.0)  # Small initial variance
        nn.init.zeros_(self.bias_mu)
        nn.init.constant_(self.bias_rho, -3.0)

    def forward(self, x: torch.Tensor, return_uncertainty: bool = False) -> torch.Tensor:
        if self.training or return_uncertainty:
            # Sample weights and biases
            weight_sigma = torch.log1p(torch.exp(self.weight_rho))
            bias_sigma = torch.log1p(torch.exp(self.bias_rho))

            if return_uncertainty:
                # Monte Carlo sampling for uncertainty estimation
                outputs = []
                for _ in range(self.num_samples):
                    weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
                    bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
                    output = F.linear(x, weight, bias)
                    outputs.append(output)

                outputs = torch.stack(outputs, dim=0)  # [num_samples, batch_size, output_dim]
                mean = outputs.mean(dim=0)
                uncertainty = outputs.std(dim=0)

                return mean, uncertainty
            else:
                # Single forward pass during training
                weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
                bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
                return F.linear(x, weight, bias)
        else:
            # Deterministic forward pass during inference
            return F.linear(x, self.weight_mu, self.bias_mu)


class StrategicPlanner(nn.Module):
    """High-level strategic planning network for trajectory and mission planning."""

    def __init__(self, config: HierarchicalConfig, observation_dim: int):
        super().__init__()
        self.config = config
        self.observation_dim = observation_dim

        # State encoding
        self.state_encoder = nn.Sequential(
            nn.Linear(observation_dim, config.strategic_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.strategic_hidden_dim, config.strategic_hidden_dim),
            nn.ReLU()
        )

        # Communication delay embedding
        self.delay_encoder = nn.Sequential(
            nn.Linear(1, config.delay_embedding_dim),
            nn.ReLU(),
            nn.Linear(config.delay_embedding_dim, config.delay_embedding_dim)
        )

        # Long-term memory for planning
        self.planning_lstm = nn.LSTM(
            input_size=config.strategic_hidden_dim + config.delay_embedding_dim,
            hidden_size=config.strategic_hidden_dim,
            num_layers=config.strategic_lstm_layers,
            batch_first=True,
            dropout=0.1 if config.strategic_lstm_layers > 1 else 0
        )

        # Attention mechanism for multi-horizon planning
        self.planning_attention = MultiHeadAttention(
            input_dim=config.strategic_hidden_dim,
            attention_dim=config.strategic_hidden_dim,  # Match input dim to preserve dimensions
            num_heads=config.attention_heads
        )

        # Strategic action generation
        strategic_action_dim = 6  # High-level waypoints and preferences

        if config.enable_uncertainty:
            self.strategic_head = UncertaintyLayer(
                config.strategic_hidden_dim,
                strategic_action_dim,
                config.uncertainty_samples
            )
        else:
            self.strategic_head = nn.Linear(config.strategic_hidden_dim, strategic_action_dim)

        # Value estimation for strategic decisions
        self.strategic_value = nn.Sequential(
            nn.Linear(config.strategic_hidden_dim, config.strategic_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.strategic_hidden_dim // 2, 1)
        )

        # Planning horizon predictor
        self.horizon_predictor = nn.Sequential(
            nn.Linear(config.strategic_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0 and 1, scaled later
        )

    def forward(self, observations: torch.Tensor, comm_delay: torch.Tensor,
                hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                return_uncertainty: bool = False) -> Dict[str, torch.Tensor]:

        batch_size, seq_len, obs_dim = observations.shape

        # Encode observations
        encoded_obs = self.state_encoder(observations)  # [batch_size, seq_len, hidden_dim]

        # Encode communication delay
        delay_embedding = self.delay_encoder(comm_delay.unsqueeze(-1))  # [batch_size, seq_len, delay_dim]

        # Combine observation and delay information
        combined_input = torch.cat([encoded_obs, delay_embedding], dim=-1)

        # LSTM for temporal processing
        lstm_output, new_hidden_state = self.planning_lstm(combined_input, hidden_state)

        # Apply attention for multi-horizon planning
        attended_output, attention_weights = self.planning_attention(
            lstm_output, lstm_output, lstm_output
        )

        # Take the last timestep for decision making
        final_state = attended_output[:, -1, :]  # [batch_size, hidden_dim]

        # Generate strategic actions
        if self.config.enable_uncertainty and return_uncertainty:
            strategic_actions, action_uncertainty = self.strategic_head(
                final_state, return_uncertainty=True
            )
        else:
            strategic_actions = self.strategic_head(final_state)
            action_uncertainty = None

        # Strategic value estimation
        strategic_value = self.strategic_value(final_state)

        # Predict optimal planning horizon
        horizon_raw = self.horizon_predictor(final_state)
        planning_horizon = horizon_raw * self.config.strategic_planning_horizon

        results = {
            'strategic_actions': strategic_actions,
            'strategic_value': strategic_value,
            'planning_horizon': planning_horizon,
            'attention_weights': attention_weights,
            'hidden_state': new_hidden_state,
            'encoded_state': final_state
        }

        if action_uncertainty is not None:
            results['action_uncertainty'] = action_uncertainty

        return results


class TacticalController(nn.Module):
    """Low-level tactical control network for immediate actions."""

    def __init__(self, config: HierarchicalConfig, observation_dim: int, action_dim: int):
        super().__init__()
        self.config = config
        self.observation_dim = observation_dim
        self.action_dim = action_dim

        # State encoding for tactical control
        self.tactical_encoder = nn.Sequential(
            nn.Linear(observation_dim, config.tactical_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.tactical_hidden_dim, config.tactical_hidden_dim),
            nn.ReLU()
        )

        # Strategic guidance integration
        strategic_action_dim = 6
        self.guidance_processor = nn.Sequential(
            nn.Linear(strategic_action_dim, config.tactical_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.tactical_hidden_dim // 2, config.tactical_hidden_dim // 2)
        )

        # Tactical LSTM for short-term adaptation
        self.tactical_lstm = nn.LSTM(
            input_size=config.tactical_hidden_dim + config.tactical_hidden_dim // 2,
            hidden_size=config.tactical_hidden_dim,
            num_layers=config.tactical_lstm_layers,
            batch_first=True
        )

        # Action head
        if config.enable_uncertainty:
            self.action_head = UncertaintyLayer(
                config.tactical_hidden_dim,
                action_dim,
                config.uncertainty_samples
            )
        else:
            self.action_head = nn.Linear(config.tactical_hidden_dim, action_dim)

        # Tactical value estimation
        self.tactical_value = nn.Sequential(
            nn.Linear(config.tactical_hidden_dim, config.tactical_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.tactical_hidden_dim // 2, 1)
        )

        # Confidence predictor for action reliability
        self.confidence_head = nn.Sequential(
            nn.Linear(config.tactical_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, observations: torch.Tensor, strategic_guidance: torch.Tensor,
                hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                return_uncertainty: bool = False) -> Dict[str, torch.Tensor]:

        batch_size, seq_len, obs_dim = observations.shape

        # Encode tactical observations
        encoded_obs = self.tactical_encoder(observations)

        # Process strategic guidance
        processed_guidance = self.guidance_processor(strategic_guidance)

        # Expand guidance to match sequence length
        if len(processed_guidance.shape) == 2:  # [batch_size, guidance_dim]
            processed_guidance = processed_guidance.unsqueeze(1).expand(-1, seq_len, -1)

        # Combine observation and guidance
        combined_input = torch.cat([encoded_obs, processed_guidance], dim=-1)

        # LSTM processing
        lstm_output, new_hidden_state = self.tactical_lstm(combined_input, hidden_state)

        # Take last timestep for action generation
        final_state = lstm_output[:, -1, :]

        # Generate tactical actions
        if self.config.enable_uncertainty and return_uncertainty:
            actions, action_uncertainty = self.action_head(
                final_state, return_uncertainty=True
            )
        else:
            actions = self.action_head(final_state)
            action_uncertainty = None

        # Tactical value estimation
        tactical_value = self.tactical_value(final_state)

        # Action confidence
        action_confidence = self.confidence_head(final_state)

        results = {
            'actions': actions,
            'tactical_value': tactical_value,
            'action_confidence': action_confidence,
            'hidden_state': new_hidden_state,
            'encoded_state': final_state
        }

        if action_uncertainty is not None:
            results['action_uncertainty'] = action_uncertainty

        return results


class SafetyMonitor(nn.Module):
    """Safety monitoring and constraint enforcement network."""

    def __init__(self, config: HierarchicalConfig, observation_dim: int, action_dim: int):
        super().__init__()
        self.config = config
        self.observation_dim = observation_dim
        self.action_dim = action_dim

        # Safety state analysis
        self.safety_encoder = nn.Sequential(
            nn.Linear(observation_dim + action_dim, config.safety_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.safety_hidden_dim, config.safety_hidden_dim),
            nn.ReLU()
        )

        # Collision risk predictor
        self.collision_risk = nn.Sequential(
            nn.Linear(config.safety_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Fuel depletion predictor
        self.fuel_risk = nn.Sequential(
            nn.Linear(config.safety_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # System failure detector
        self.failure_detector = nn.Sequential(
            nn.Linear(config.safety_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 4),  # Different failure modes
            nn.Sigmoid()
        )

        # Safety constraint generator
        self.constraint_generator = nn.Sequential(
            nn.Linear(config.safety_hidden_dim, config.safety_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.safety_hidden_dim, action_dim * 2)  # min and max bounds
        )

        # Emergency action generator
        self.emergency_actions = nn.Sequential(
            nn.Linear(config.safety_hidden_dim, config.safety_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.safety_hidden_dim, action_dim)
        )

    def forward(self, observations: torch.Tensor, proposed_actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Combine observations and actions
        safety_input = torch.cat([observations, proposed_actions], dim=-1)

        # Encode safety state
        safety_features = self.safety_encoder(safety_input)

        # Predict various risks
        collision_risk = self.collision_risk(safety_features)
        fuel_risk = self.fuel_risk(safety_features)
        failure_risks = self.failure_detector(safety_features)

        # Generate safety constraints
        constraint_raw = self.constraint_generator(safety_features)
        constraint_bounds = constraint_raw.view(-1, self.action_dim, 2)  # [batch, action_dim, 2]

        action_min = torch.tanh(constraint_bounds[:, :, 0])  # Ensure in [-1, 1]
        action_max = torch.tanh(constraint_bounds[:, :, 1])

        # Ensure min <= max
        action_min, action_max = torch.minimum(action_min, action_max), torch.maximum(action_min, action_max)

        # Generate emergency actions if needed
        emergency_actions = torch.tanh(self.emergency_actions(safety_features))

        # Determine if emergency mode should be activated
        total_risk = collision_risk + fuel_risk + failure_risks.sum(dim=-1, keepdim=True)
        emergency_threshold = 0.7  # Configurable threshold
        emergency_mode = total_risk > emergency_threshold

        return {
            'collision_risk': collision_risk,
            'fuel_risk': fuel_risk,
            'failure_risks': failure_risks,
            'action_bounds': torch.stack([action_min, action_max], dim=-1),
            'emergency_actions': emergency_actions,
            'emergency_mode': emergency_mode,
            'total_risk': total_risk
        }


class HierarchicalSpacecraftNetwork(nn.Module):
    """
    Complete hierarchical network architecture for autonomous spacecraft docking.

    Integrates strategic planning, tactical control, and safety monitoring
    into a unified decision-making system optimized for deep space operations.
    """

    def __init__(self, config: HierarchicalConfig, observation_dim: int, action_dim: int):
        super().__init__()
        self.config = config
        self.observation_dim = observation_dim
        self.action_dim = action_dim

        # Initialize sub-networks
        self.strategic_planner = StrategicPlanner(config, observation_dim)
        self.tactical_controller = TacticalController(config, observation_dim, action_dim)
        self.safety_monitor = SafetyMonitor(config, observation_dim, action_dim)

        # Coordination weights
        self.coordination_weights = nn.Parameter(torch.tensor([0.7, 0.3]))  # [strategic, tactical]

        # Hidden states for recurrent networks
        self.strategic_hidden = None
        self.tactical_hidden = None

    def forward(self, observations: torch.Tensor, comm_delay: torch.Tensor,
                return_intermediate: bool = False, return_uncertainty: bool = False) -> Dict[str, torch.Tensor]:

        # Strategic planning
        strategic_output = self.strategic_planner(
            observations, comm_delay, self.strategic_hidden, return_uncertainty
        )
        self.strategic_hidden = strategic_output['hidden_state']

        # Tactical control
        tactical_output = self.tactical_controller(
            observations, strategic_output['strategic_actions'],
            self.tactical_hidden, return_uncertainty
        )
        self.tactical_hidden = tactical_output['hidden_state']

        # Safety monitoring
        safety_output = self.safety_monitor(
            observations[:, -1, :],  # Use most recent observation
            tactical_output['actions']
        )

        # Apply safety constraints
        constrained_actions = self._apply_safety_constraints(
            tactical_output['actions'],
            safety_output
        )

        # Combine strategic and tactical values
        coordination_weights_norm = F.softmax(self.coordination_weights, dim=0)
        combined_value = (
            coordination_weights_norm[0] * strategic_output['strategic_value'] +
            coordination_weights_norm[1] * tactical_output['tactical_value']
        )

        # Main outputs
        results = {
            'actions': constrained_actions,
            'value': combined_value,
            'strategic_actions': strategic_output['strategic_actions'],
            'planning_horizon': strategic_output['planning_horizon'],
            'action_confidence': tactical_output['action_confidence'],
            'safety_risks': {
                'collision': safety_output['collision_risk'],
                'fuel': safety_output['fuel_risk'],
                'failures': safety_output['failure_risks'],
                'total': safety_output['total_risk']
            },
            'emergency_mode': safety_output['emergency_mode']
        }

        # Include intermediate outputs if requested
        if return_intermediate:
            results.update({
                'strategic_output': strategic_output,
                'tactical_output': tactical_output,
                'safety_output': safety_output,
                'coordination_weights': coordination_weights_norm
            })

        # Include uncertainty estimates if requested
        if return_uncertainty:
            if 'action_uncertainty' in strategic_output:
                results['strategic_uncertainty'] = strategic_output['action_uncertainty']
            if 'action_uncertainty' in tactical_output:
                results['tactical_uncertainty'] = tactical_output['action_uncertainty']

        return results

    def _apply_safety_constraints(self, actions: torch.Tensor,
                                safety_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply safety constraints to proposed actions."""

        # Get action bounds
        action_bounds = safety_output['action_bounds']  # [batch, action_dim, 2]
        action_min = action_bounds[:, :, 0]
        action_max = action_bounds[:, :, 1]

        # Apply constraints
        constrained_actions = torch.clamp(actions, action_min, action_max)

        # Override with emergency actions if needed
        emergency_mask = safety_output['emergency_mode'].squeeze(-1)  # [batch]
        if emergency_mask.any():
            emergency_actions = safety_output['emergency_actions']
            constrained_actions[emergency_mask] = emergency_actions[emergency_mask]

        return constrained_actions

    def reset_hidden_states(self):
        """Reset hidden states for new episode."""
        self.strategic_hidden = None
        self.tactical_hidden = None

    def get_attention_maps(self, observations: torch.Tensor,
                          comm_delay: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get attention maps for interpretability."""
        strategic_output = self.strategic_planner(observations, comm_delay, self.strategic_hidden)

        return {
            'strategic_attention': strategic_output['attention_weights']
        }


def create_hierarchical_network(observation_dim: int, action_dim: int,
                              config: Optional[HierarchicalConfig] = None) -> HierarchicalSpacecraftNetwork:
    """
    Factory function to create hierarchical spacecraft network.

    Args:
        observation_dim: Dimension of observation space
        action_dim: Dimension of action space
        config: Optional configuration (uses default if None)

    Returns:
        Configured hierarchical network
    """
    if config is None:
        config = HierarchicalConfig()

    return HierarchicalSpacecraftNetwork(config, observation_dim, action_dim)


# Example usage and testing
if __name__ == "__main__":
    # Test the hierarchical network
    config = HierarchicalConfig()
    obs_dim = 21  # Typical spacecraft observation dimension
    action_dim = 6  # Thrust and torque commands

    network = create_hierarchical_network(obs_dim, action_dim, config)

    # Create test data
    batch_size = 4
    seq_len = config.strategic_sequence_length
    observations = torch.randn(batch_size, seq_len, obs_dim)
    comm_delay = torch.rand(batch_size, seq_len) * config.max_comm_delay

    # Forward pass
    with torch.no_grad():
        output = network(observations, comm_delay, return_intermediate=True, return_uncertainty=True)

    print("Hierarchical Network Test:")
    print(f"Actions shape: {output['actions'].shape}")
    print(f"Value shape: {output['value'].shape}")
    print(f"Strategic actions shape: {output['strategic_actions'].shape}")
    print(f"Safety risks keys: {list(output['safety_risks'].keys())}")
    print(f"Emergency mode: {output['emergency_mode'].sum().item()} out of {batch_size} episodes")

    if 'strategic_uncertainty' in output:
        print(f"Strategic uncertainty shape: {output['strategic_uncertainty'].shape}")
    if 'tactical_uncertainty' in output:
        print(f"Tactical uncertainty shape: {output['tactical_uncertainty'].shape}")

    print("✅ Hierarchical network test completed successfully!")
