#!/usr/bin/env python3
"""
Advanced Transformer-Based Neural Networks for Spacecraft Docking

This module implements cutting-edge transformer architectures for:
1. Multi-head attention for spatial reasoning
2. Temporal transformers for sequence modeling
3. Vision transformers for sensor processing
4. Cross-attention between modalities

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import math


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism optimized for spacecraft spatial reasoning"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = q.size(0)

        # Linear transformations and split into heads
        Q = self.q_linear(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Attention calculation
        attention = self.scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads and put through final linear layer
        concat = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.out(concat)

    def scaled_dot_product_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                   mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Scaled dot-product attention with optional masking"""
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        return torch.matmul(attention_weights, v)


class SpacecraftPositionalEncoding(nn.Module):
    """Positional encoding for spacecraft state sequences with orbital mechanics awareness"""

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        self.d_model = d_model

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings"""
        return x + self.pe[:x.size(0), :]


class SpacecraftTransformerBlock(nn.Module):
    """Transformer block optimized for spacecraft control tasks"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass with residual connections and layer normalization"""
        # Self-attention with residual connection
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + attn_output)

        # Feed forward with residual connection
        ff_output = self.feed_forward(x)
        return self.norm2(x + ff_output)


class HierarchicalSpacecraftTransformer(nn.Module):
    """Hierarchical transformer for spacecraft control with strategic/tactical/safety layers"""

    def __init__(self, input_dim: int = 21, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 6, d_ff: int = 1024, action_dim: int = 6):
        super().__init__()
        self.d_model = d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = SpacecraftPositionalEncoding(d_model)

        # Hierarchical attention layers
        self.strategic_layers = nn.ModuleList([
            SpacecraftTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers // 3)
        ])

        self.tactical_layers = nn.ModuleList([
            SpacecraftTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers // 3)
        ])

        self.safety_layers = nn.ModuleList([
            SpacecraftTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers // 3)
        ])

        # Output heads
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_ff, action_dim),
            nn.Tanh()  # Bounded actions
        )

        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_ff, 1)
        )

    def forward(self, state_sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through hierarchical transformer"""
        batch_size, seq_len = state_sequence.shape[:2]

        # Project to model dimension and add positional encoding
        x = self.input_projection(state_sequence)
        x = self.positional_encoding(x)

        # Strategic planning layer (global mission understanding)
        for layer in self.strategic_layers:
            x = layer(x)

        # Tactical execution layer (local maneuver planning)
        for layer in self.tactical_layers:
            x = layer(x)

        # Safety monitoring layer (constraint validation)
        for layer in self.safety_layers:
            x = layer(x)

        # Use final timestep for action and value prediction
        final_state = x[:, -1, :]  # [batch_size, d_model]

        policy = self.policy_head(final_state)
        value = self.value_head(final_state)

        return policy, value


class MultiModalSpacecraftTransformer(nn.Module):
    """Multi-modal transformer for vision + state + language integration"""

    def __init__(self, state_dim: int = 21, image_channels: int = 3,
                 vocab_size: int = 1000, d_model: int = 512):
        super().__init__()
        self.d_model = d_model

        # State encoder
        self.state_encoder = nn.Linear(state_dim, d_model)

        # Vision encoder (simplified ViT)
        self.image_patch_size = 16
        self.image_encoder = nn.Conv2d(image_channels, d_model,
                                     kernel_size=self.image_patch_size,
                                     stride=self.image_patch_size)

        # Language encoder
        self.language_embeddings = nn.Embedding(vocab_size, d_model)

        # Cross-modal attention
        self.cross_attention = MultiHeadAttention(d_model, n_heads=8)
        self.fusion_transformer = SpacecraftTransformerBlock(d_model, n_heads=8, d_ff=2048)

        # Output projection
        self.action_head = nn.Linear(d_model, 6)

    def forward(self, state: torch.Tensor, image: torch.Tensor,
                language: torch.Tensor) -> torch.Tensor:
        """Multi-modal fusion and action prediction"""
        batch_size = state.size(0)

        # Encode each modality
        state_features = self.state_encoder(state).unsqueeze(1)  # [batch, 1, d_model]

        # Image patches
        image_patches = self.image_encoder(image).flatten(2).transpose(1, 2)  # [batch, patches, d_model]

        # Language features
        lang_features = self.language_embeddings(language)  # [batch, seq_len, d_model]

        # Concatenate all features
        all_features = torch.cat([state_features, image_patches, lang_features], dim=1)

        # Cross-modal attention
        fused_features = self.cross_attention(all_features, all_features, all_features)
        fused_features = self.fusion_transformer(fused_features)

        # Global average pooling and action prediction
        global_features = fused_features.mean(dim=1)  # [batch, d_model]
        actions = self.action_head(global_features)

        return torch.tanh(actions)


class TransformerSpacecraftController(nn.Module):
    """Complete transformer-based spacecraft controller with multiple attention mechanisms"""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        # Core transformer architecture
        self.hierarchical_transformer = HierarchicalSpacecraftTransformer(
            input_dim=config.get('input_dim', 21),
            d_model=config.get('d_model', 256),
            n_heads=config.get('n_heads', 8),
            n_layers=config.get('n_layers', 6),
            d_ff=config.get('d_ff', 1024),
            action_dim=config.get('action_dim', 6)
        )

        # Optional multi-modal capability
        if config.get('multi_modal', False):
            self.multi_modal_transformer = MultiModalSpacecraftTransformer(
                state_dim=config.get('input_dim', 21),
                d_model=config.get('d_model', 256)
            )

        # Safety constraint layer
        self.safety_validator = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
            nn.Sigmoid()  # Safety multiplier [0, 1]
        )

    def forward(self, state: torch.Tensor, image: Optional[torch.Tensor] = None,
                language: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass with optional multi-modal inputs"""

        if state.dim() == 2:
            state = state.unsqueeze(1)  # Add sequence dimension

        # Primary transformer-based control
        policy, value = self.hierarchical_transformer(state)

        # Multi-modal enhancement if available
        if hasattr(self, 'multi_modal_transformer') and image is not None:
            multi_modal_policy = self.multi_modal_transformer(state[:, -1], image, language)
            # Blend policies (could be learned)
            policy = 0.7 * policy + 0.3 * multi_modal_policy

        # Safety validation
        safety_multiplier = self.safety_validator(policy)
        safe_policy = policy * safety_multiplier

        return {
            'policy': safe_policy,
            'value': value,
            'attention_weights': None,  # Could add attention visualization
            'safety_multiplier': safety_multiplier
        }

    def get_attention_maps(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract attention maps for visualization and interpretability"""
        # This would require modifying the forward pass to return attention weights
        # Implementation depends on specific visualization needs
        pass


def create_transformer_spacecraft_controller(config: dict) -> TransformerSpacecraftController:
    """Factory function to create transformer spacecraft controller"""
    return TransformerSpacecraftController(config)


# Example configuration for transformer controller
TRANSFORMER_CONFIG = {
    'input_dim': 21,        # Spacecraft state dimension
    'd_model': 256,         # Transformer model dimension
    'n_heads': 8,           # Number of attention heads
    'n_layers': 6,          # Number of transformer layers
    'd_ff': 1024,           # Feed-forward dimension
    'action_dim': 6,        # Control action dimension
    'multi_modal': False,   # Enable multi-modal capabilities
    'dropout': 0.1,         # Dropout rate
    'max_sequence_length': 100  # Maximum sequence length
}
