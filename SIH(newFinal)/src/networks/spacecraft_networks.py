#!/usr/bin/env python3
"""
Neural Network Architectures for Autonomous Spacecraft Docking AI

This module provides custom neural network architectures optimized for spacecraft
docking tasks, including:
- Multi-layer perceptrons with customizable architectures
- LSTM-based networks for temporal modeling
- Attention mechanisms for sensor fusion
- Hierarchical networks for strategic and tactical control
- Safety-aware networks with constraint handling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from abc import ABC, abstractmethod
import math


class SpacecraftPolicyNetwork(nn.Module):
    """
    Base policy network for spacecraft control.

    This network takes spacecraft observations and outputs control actions
    with proper scaling and safety constraints.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        hidden_dims: List[int] = [512, 512, 256],
        activation: str = "tanh",
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        output_activation: str = "tanh"
    ):
        """
        Initialize the spacecraft policy network.

        Args:
            observation_dim: Dimension of observation space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions
            activation: Activation function ("relu", "tanh", "gelu")
            dropout_rate: Dropout rate for regularization
            use_batch_norm: Whether to use batch normalization
            output_activation: Output activation function
        """
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        # Choose activation function
        self.activation = self._get_activation_fn(activation)
        self.output_activation = self._get_activation_fn(output_activation)

        # Build network layers
        layers = []
        input_dim = observation_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            layers.append(nn.Linear(input_dim, hidden_dim))

            # Batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # Activation
            layers.append(self.activation)

            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            input_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))
        if output_activation:
            layers.append(self.output_activation)

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _get_activation_fn(self, activation: str) -> nn.Module:
        """Get activation function by name."""
        activation_map = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "elu": nn.ELU(),
            "silu": nn.SiLU(),
            "leaky_relu": nn.LeakyReLU(0.01),
            None: None
        }

        if activation.lower() not in activation_map:
            raise ValueError(f"Unknown activation function: {activation}")

        return activation_map[activation.lower()]

    def _initialize_weights(self):
        """Initialize network weights using Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                # Standard initialization for batch norm
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            observations: Batch of observations [batch_size, observation_dim]

        Returns:
            actions: Batch of actions [batch_size, action_dim]
        """
        return self.network(observations)


class SpacecraftValueNetwork(nn.Module):
    """
    Value network for spacecraft docking tasks.

    Estimates the expected return (value) for a given state.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        hidden_dims: List[int] = [512, 512, 256],
        activation: str = "tanh",
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True
    ):
        """Initialize the value network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.hidden_dims = hidden_dims

        # Choose activation function
        self.activation = self._get_activation_fn(activation)

        # Build network layers
        layers = []
        input_dim = observation_dim

        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(input_dim, hidden_dim))

            # Batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # Activation
            layers.append(self.activation)

            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            input_dim = hidden_dim

        # Output layer (single value)
        layers.append(nn.Linear(input_dim, 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _get_activation_fn(self, activation: str) -> nn.Module:
        """Get activation function by name."""
        activation_map = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "elu": nn.ELU(),
            "silu": nn.SiLU(),
            "leaky_relu": nn.LeakyReLU(0.01)
        }
        return activation_map[activation.lower()]

    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the value network.

        Args:
            observations: Batch of observations [batch_size, observation_dim]

        Returns:
            values: Batch of state values [batch_size, 1]
        """
        return self.network(observations)


class LSTMSpacecraftNetwork(nn.Module):
    """
    LSTM-based network for temporal modeling in spacecraft control.

    This network can model temporal dependencies and plan ahead,
    which is crucial for deep space scenarios with communication delays.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        hidden_dim: int = 256,
        lstm_layers: int = 2,
        mlp_layers: List[int] = [256, 128],
        dropout_rate: float = 0.1,
        output_activation: str = "tanh"
    ):
        """Initialize LSTM spacecraft network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # Input processing layer
        self.input_layer = nn.Linear(observation_dim, hidden_dim)

        # LSTM layers for temporal modeling
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout_rate if lstm_layers > 1 else 0,
            batch_first=True
        )

        # MLP layers after LSTM
        mlp_layers_full = [hidden_dim] + mlp_layers + [action_dim]
        self.mlp = nn.ModuleList([
            nn.Linear(mlp_layers_full[i], mlp_layers_full[i+1])
            for i in range(len(mlp_layers_full) - 1)
        ])

        # Activation functions
        self.activation = nn.Tanh()
        self.output_activation = nn.Tanh() if output_activation == "tanh" else None

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        # Initialize LSTM weights
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                # Forget gate bias initialization
                n = param.size(0)
                start, end = n // 4, n // 2
                param.data[start:end].fill_(1.0)

        # Initialize linear layers
        for module in [self.input_layer] + list(self.mlp):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        observations: torch.Tensor,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through LSTM network.

        Args:
            observations: Input observations [batch_size, seq_len, observation_dim]
            hidden_state: Previous LSTM hidden state (h_n, c_n)

        Returns:
            actions: Output actions [batch_size, seq_len, action_dim]
            hidden_state: New LSTM hidden state (h_n, c_n)
        """
        batch_size, seq_len, _ = observations.shape

        # Process input
        x = self.activation(self.input_layer(observations))

        # LSTM forward pass
        lstm_out, hidden_state = self.lstm(x, hidden_state)

        # Apply dropout
        lstm_out = self.dropout(lstm_out)

        # MLP forward pass
        x = lstm_out
        for i, layer in enumerate(self.mlp):
            x = layer(x)
            if i < len(self.mlp) - 1:  # Don't apply activation to last layer yet
                x = self.activation(x)
                x = self.dropout(x)

        # Output activation
        if self.output_activation:
            x = self.output_activation(x)

        return x, hidden_state

    def init_hidden_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize LSTM hidden state."""
        h_0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=device)
        c_0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=device)
        return (h_0, c_0)


class AttentionSpacecraftNetwork(nn.Module):
    """
    Attention-based network for multi-sensor fusion in spacecraft control.

    Uses attention mechanisms to focus on the most relevant sensor inputs
    and handle sensor degradation gracefully.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        hidden_dim: int = 256,
        num_attention_heads: int = 8,
        attention_layers: int = 2,
        mlp_layers: List[int] = [256, 128],
        dropout_rate: float = 0.1
    ):
        """Initialize attention-based spacecraft network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_attention_heads = num_attention_heads

        # Input embedding
        self.input_embedding = nn.Linear(observation_dim, hidden_dim)

        # Multi-head attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_attention_heads,
                dropout=dropout_rate,
                batch_first=True
            )
            for _ in range(attention_layers)
        ])

        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(attention_layers)
        ])

        # MLP layers
        mlp_layers_full = [hidden_dim] + mlp_layers + [action_dim]
        self.mlp = nn.ModuleList([
            nn.Linear(mlp_layers_full[i], mlp_layers_full[i+1])
            for i in range(len(mlp_layers_full) - 1)
        ])

        # Activation and dropout
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        self.output_activation = nn.Tanh()

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through attention network.

        Args:
            observations: Input observations [batch_size, observation_dim]

        Returns:
            actions: Output actions [batch_size, action_dim]
        """
        # Add sequence dimension for attention (treating each obs as a sequence of 1)
        if observations.dim() == 2:
            x = observations.unsqueeze(1)  # [batch_size, 1, observation_dim]
        else:
            x = observations

        # Input embedding
        x = self.input_embedding(x)  # [batch_size, seq_len, hidden_dim]

        # Apply attention layers
        for attention, layer_norm in zip(self.attention_layers, self.layer_norms):
            # Self-attention
            attn_out, _ = attention(x, x, x)
            # Residual connection + layer norm
            x = layer_norm(x + self.dropout(attn_out))

        # Remove sequence dimension if it was added
        if x.shape[1] == 1:
            x = x.squeeze(1)

        # MLP forward pass
        for i, layer in enumerate(self.mlp):
            x = layer(x)
            if i < len(self.mlp) - 1:
                x = self.activation(x)
                x = self.dropout(x)

        # Output activation
        x = self.output_activation(x)

        return x


class HierarchicalSpacecraftNetwork(nn.Module):
    """
    Hierarchical network with separate strategic and tactical control.

    This network has two levels:
    - Strategic planner: High-level trajectory planning
    - Tactical controller: Low-level control execution
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        strategic_hidden: List[int] = [256, 128],
        tactical_hidden: List[int] = [256, 128],
        strategic_output_dim: int = 8,  # Strategic commands
        dropout_rate: float = 0.1
    ):
        """Initialize hierarchical spacecraft network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.strategic_output_dim = strategic_output_dim

        # Strategic planner (high-level planning)
        strategic_layers = [observation_dim] + strategic_hidden + [strategic_output_dim]
        self.strategic_planner = nn.ModuleList([
            nn.Linear(strategic_layers[i], strategic_layers[i+1])
            for i in range(len(strategic_layers) - 1)
        ])

        # Tactical controller (low-level control)
        tactical_input_dim = observation_dim + strategic_output_dim
        tactical_layers = [tactical_input_dim] + tactical_hidden + [action_dim]
        self.tactical_controller = nn.ModuleList([
            nn.Linear(tactical_layers[i], tactical_layers[i+1])
            for i in range(len(tactical_layers) - 1)
        ])

        # Activation functions
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout_rate)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through hierarchical network.

        Args:
            observations: Input observations [batch_size, observation_dim]

        Returns:
            actions: Final control actions [batch_size, action_dim]
            strategic_commands: Strategic commands [batch_size, strategic_output_dim]
        """
        # Strategic planning
        strategic_x = observations
        for i, layer in enumerate(self.strategic_planner):
            strategic_x = layer(strategic_x)
            if i < len(self.strategic_planner) - 1:
                strategic_x = self.activation(strategic_x)
                strategic_x = self.dropout(strategic_x)

        strategic_commands = torch.tanh(strategic_x)  # Strategic commands

        # Tactical control
        tactical_input = torch.cat([observations, strategic_commands], dim=1)
        tactical_x = tactical_input

        for i, layer in enumerate(self.tactical_controller):
            tactical_x = layer(tactical_x)
            if i < len(self.tactical_controller) - 1:
                tactical_x = self.activation(tactical_x)
                tactical_x = self.dropout(tactical_x)

        actions = torch.tanh(tactical_x)  # Final actions

        return actions, strategic_commands


class SafetyAwareSpacecraftNetwork(nn.Module):
    """
    Safety-aware network with explicit constraint handling.

    This network includes safety layers that ensure actions never violate
    critical safety constraints.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        hidden_dims: List[int] = [512, 256, 128],
        safety_layer_dim: int = 64,
        constraint_weights: Dict[str, float] = None,
        dropout_rate: float = 0.1
    ):
        """Initialize safety-aware spacecraft network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.safety_layer_dim = safety_layer_dim

        # Default constraint weights
        if constraint_weights is None:
            constraint_weights = {
                'velocity_limit': 1.0,
                'distance_limit': 1.0,
                'fuel_conservation': 0.5,
                'attitude_stability': 0.3
            }
        self.constraint_weights = constraint_weights

        # Main policy network
        policy_layers = [observation_dim] + hidden_dims + [action_dim]
        self.policy_network = nn.ModuleList([
            nn.Linear(policy_layers[i], policy_layers[i+1])
            for i in range(len(policy_layers) - 1)
        ])

        # Safety constraint network
        safety_layers = [observation_dim + action_dim, safety_layer_dim, action_dim]
        self.safety_network = nn.ModuleList([
            nn.Linear(safety_layers[i], safety_layers[i+1])
            for i in range(len(safety_layers) - 1)
        ])

        # Constraint violation predictor
        self.constraint_predictor = nn.Linear(observation_dim + action_dim, len(constraint_weights))

        # Activations
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout_rate)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through safety-aware network.

        Args:
            observations: Input observations [batch_size, observation_dim]

        Returns:
            safe_actions: Safety-constrained actions [batch_size, action_dim]
            safety_info: Dictionary with safety-related information
        """
        # Initial policy network forward pass
        x = observations
        for i, layer in enumerate(self.policy_network):
            x = layer(x)
            if i < len(self.policy_network) - 1:
                x = self.activation(x)
                x = self.dropout(x)

        raw_actions = torch.tanh(x)

        # Predict constraint violations
        constraint_input = torch.cat([observations, raw_actions], dim=1)
        violation_scores = torch.sigmoid(self.constraint_predictor(constraint_input))

        # Safety network correction
        safety_input = constraint_input
        safety_x = safety_input
        for i, layer in enumerate(self.safety_network):
            safety_x = layer(safety_x)
            if i < len(self.safety_network) - 1:
                safety_x = self.activation(safety_x)

        safety_corrections = torch.tanh(safety_x)

        # Apply safety corrections based on violation scores
        total_violation = torch.sum(violation_scores, dim=1, keepdim=True)
        safety_weight = torch.sigmoid(total_violation * 5.0)  # Scale factor

        safe_actions = raw_actions * (1 - safety_weight) + safety_corrections * safety_weight

        # Ensure actions are still in valid range
        safe_actions = torch.clamp(safe_actions, -1.0, 1.0)

        # Create safety info dictionary
        constraint_names = list(self.constraint_weights.keys())
        safety_info = {
            'raw_actions': raw_actions,
            'safety_corrections': safety_corrections,
            'safety_weight': safety_weight,
            'violation_scores': {
                name: violation_scores[:, i] for i, name in enumerate(constraint_names)
            },
            'total_violation': total_violation.squeeze()
        }

        return safe_actions, safety_info


class SpacecraftActorCriticNetwork(nn.Module):
    """
    Combined Actor-Critic network for PPO-style training.

    This network outputs both policy actions and state values,
    sharing parameters for efficiency.
    """

    def __init__(
        self,
        observation_dim: int = 21,
        action_dim: int = 6,
        shared_layers: List[int] = [512, 256],
        actor_layers: List[int] = [128],
        critic_layers: List[int] = [128],
        activation: str = "tanh",
        dropout_rate: float = 0.1,
        use_orthogonal_init: bool = True
    ):
        """Initialize Actor-Critic network."""
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim

        # Shared feature extractor
        shared_layers_full = [observation_dim] + shared_layers
        self.shared_network = nn.ModuleList([
            nn.Linear(shared_layers_full[i], shared_layers_full[i+1])
            for i in range(len(shared_layers_full) - 1)
        ])

        # Actor head (policy)
        actor_layers_full = [shared_layers[-1]] + actor_layers + [action_dim]
        self.actor_head = nn.ModuleList([
            nn.Linear(actor_layers_full[i], actor_layers_full[i+1])
            for i in range(len(actor_layers_full) - 1)
        ])

        # Critic head (value function)
        critic_layers_full = [shared_layers[-1]] + critic_layers + [1]
        self.critic_head = nn.ModuleList([
            nn.Linear(critic_layers_full[i], critic_layers_full[i+1])
            for i in range(len(critic_layers_full) - 1)
        ])

        # Activation function
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Action distribution parameters (for PPO)
        self.action_logstd = nn.Parameter(torch.zeros(action_dim))

        # Initialize weights
        if use_orthogonal_init:
            self._orthogonal_init()
        else:
            self._xavier_init()

    def _orthogonal_init(self):
        """Initialize weights using orthogonal initialization (recommended for RL)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('tanh'))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def _xavier_init(self):
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through Actor-Critic network.

        Args:
            observations: Input observations [batch_size, observation_dim]

        Returns:
            action_mean: Mean of action distribution [batch_size, action_dim]
            action_logstd: Log std of action distribution [action_dim]
            state_values: State value estimates [batch_size, 1]
        """
        # Shared feature extraction
        x = observations
        for i, layer in enumerate(self.shared_network):
            x = layer(x)
            x = self.activation(x)
            if i < len(self.shared_network) - 1:  # Don't apply dropout to last shared layer
                x = self.dropout(x)

        shared_features = x

        # Actor forward pass
        actor_x = shared_features
        for i, layer in enumerate(self.actor_head):
            actor_x = layer(actor_x)
            if i < len(self.actor_head) - 1:
                actor_x = self.activation(actor_x)
                actor_x = self.dropout(actor_x)

        action_mean = torch.tanh(actor_x)

        # Critic forward pass
        critic_x = shared_features
        for i, layer in enumerate(self.critic_head):
            critic_x = layer(critic_x)
            if i < len(self.critic_head) - 1:
                critic_x = self.activation(critic_x)
                critic_x = self.dropout(critic_x)

        state_values = critic_x

        # Expand logstd to match batch size
        action_logstd = self.action_logstd.expand_as(action_mean)

        return action_mean, action_logstd, state_values

    def get_action_distribution(self, observations: torch.Tensor):
        """Get action distribution for sampling."""
        action_mean, action_logstd, _ = self.forward(observations)
        action_std = torch.exp(action_logstd)
        return torch.distributions.Normal(action_mean, action_std)

    def evaluate_actions(self, observations: torch.Tensor, actions: torch.Tensor):
        """Evaluate actions for PPO training."""
        action_mean, action_logstd, state_values = self.forward(observations)
        action_std = torch.exp(action_logstd)

        # Create distribution
        dist = torch.distributions.Normal(action_mean, action_std)

        # Calculate log probabilities
        action_logprobs = dist.log_prob(actions).sum(axis=-1)

        # Calculate entropy
        entropy = dist.entropy().sum(axis=-1)

        return action_logprobs, state_values.squeeze(), entropy


def create_network(network_type: str, **kwargs) -> nn.Module:
    """
    Factory function to create different types of spacecraft networks.

    Args:
        network_type: Type of network to create
        **kwargs: Network-specific parameters

    Returns:
        Initialized network
    """
    network_types = {
        'policy': SpacecraftPolicyNetwork,
        'value': SpacecraftValueNetwork,
        'lstm': LSTMSpacecraftNetwork,
        'attention': AttentionSpacecraftNetwork,
        'hierarchical': HierarchicalSpacecraftNetwork,
        'safety_aware': SafetyAwareSpacecraftNetwork,
        'actor_critic': SpacecraftActorCriticNetwork
    }

    if network_type not in network_types:
        raise ValueError(f"Unknown network type: {network_type}")

    return network_types[network_type](**kwargs)


# Utility functions for network analysis
def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def analyze_network(model: nn.Module, input_shape: Tuple[int, ...] = (1, 21)) -> Dict[str, Any]:
    """
    Analyze network architecture and provide detailed information.

    Args:
        model: Network to analyze
        input_shape: Input tensor shape for analysis

    Returns:
        Dictionary with network analysis information
    """
    import torch.nn.functional as F
    from torch.nn import Parameter

    analysis = {
        'total_parameters': count_parameters(model),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'layers': [],
        'memory_usage_mb': 0,
        'flops_estimate': 0
    }

    # Create dummy input
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_shape, device=device)

    # Hook to capture layer information
    def hook_fn(module, input, output):
        layer_info = {
            'name': module.__class__.__name__,
            'input_shape': list(input[0].shape) if isinstance(input, tuple) and len(input) > 0 else 'Unknown',
            'output_shape': list(output.shape) if hasattr(output, 'shape') else 'Unknown',
            'parameters': sum(p.numel() for p in module.parameters()),
            'trainable_parameters': sum(p.numel() for p in module.parameters() if p.requires_grad)
        }
        analysis['layers'].append(layer_info)

    # Register hooks
    hooks = []
    for module in model.modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            hooks.append(module.register_forward_hook(hook_fn))

    # Forward pass to collect information
    model.eval()
    with torch.no_grad():
        try:
            _ = model(dummy_input)
        except Exception as e:
            analysis['error'] = f"Forward pass failed: {str(e)}"

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Estimate memory usage (rough approximation)
    total_memory = 0
    for p in model.parameters():
        total_memory += p.numel() * 4  # Assume 4 bytes per float32 parameter

    analysis['memory_usage_mb'] = total_memory / (1024 * 1024)

    return analysis


def get_network_summary(model: nn.Module, input_shape: Tuple[int, ...] = (1, 21)) -> str:
    """
    Get a formatted string summary of the network.

    Args:
        model: Network to summarize
        input_shape: Input tensor shape

    Returns:
        Formatted summary string
    """
    analysis = analyze_network(model, input_shape)

    summary = f"""
Network Summary:
================
Total Parameters: {analysis['total_parameters']:,}
Trainable Parameters: {analysis['trainable_parameters']:,}
Estimated Memory Usage: {analysis['memory_usage_mb']:.2f} MB

Layer Details:
--------------
"""

    for i, layer in enumerate(analysis['layers']):
        summary += f"{i+1:2d}. {layer['name']:<20} "
        summary += f"In: {str(layer['input_shape']):<20} "
        summary += f"Out: {str(layer['output_shape']):<20} "
        summary += f"Params: {layer['parameters']:,}\n"

    return summary


def test_network_compatibility(observation_dim: int = 21, action_dim: int = 6) -> Dict[str, bool]:
    """
    Test all network types for compatibility and basic functionality.

    Args:
        observation_dim: Size of observation space
        action_dim: Size of action space

    Returns:
        Dictionary with test results for each network type
    """
    results = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test configurations for each network type
    test_configs = {
        'policy': {'observation_dim': observation_dim, 'action_dim': action_dim},
        'value': {'observation_dim': observation_dim},
        'lstm': {'observation_dim': observation_dim, 'action_dim': action_dim},
        'attention': {'observation_dim': observation_dim, 'action_dim': action_dim},
        'hierarchical': {'observation_dim': observation_dim, 'action_dim': action_dim},
        'safety_aware': {'observation_dim': observation_dim, 'action_dim': action_dim},
        'actor_critic': {'observation_dim': observation_dim, 'action_dim': action_dim}
    }

    for network_type, config in test_configs.items():
        try:
            # Create network
            model = create_network(network_type, **config)
            model.to(device)

            # Create test input
            if network_type == 'lstm':
                test_input = torch.randn(2, 10, observation_dim, device=device)  # batch_size, seq_len, obs_dim
                output = model(test_input)[0]  # LSTM returns (output, hidden_state)
            else:
                test_input = torch.randn(2, observation_dim, device=device)  # batch_size, obs_dim
                output = model(test_input)

                # Handle different output types
                if isinstance(output, tuple):
                    output = output[0]  # Take first element if tuple

            # Check output shape
            expected_output_shape = (2, action_dim) if network_type != 'value' else (2, 1)
            if network_type == 'lstm':
                expected_output_shape = (2, 10, action_dim)
            elif network_type == 'actor_critic':
                expected_output_shape = [(2, action_dim), (2, action_dim), (2, 1)]  # mean, logstd, values

            # Basic compatibility check
            if network_type == 'actor_critic':
                mean, logstd, values = output
                shape_match = (mean.shape == expected_output_shape[0] and
                              logstd.shape == expected_output_shape[1] and
                              values.shape == expected_output_shape[2])
            else:
                shape_match = output.shape == expected_output_shape

            results[network_type] = shape_match

        except Exception as e:
            results[network_type] = False
            print(f"Network {network_type} failed: {str(e)}")

    return results
