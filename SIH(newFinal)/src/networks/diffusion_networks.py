#!/usr/bin/env python3
"""
Diffusion Models for Spacecraft Trajectory Planning

This module implements cutting-edge diffusion models for generative trajectory
planning in autonomous spacecraft docking operations. It provides physics-informed
trajectory generation with multi-objective optimization for fuel efficiency,
safety, and mission success.

Features:
- Conditional diffusion models for trajectory generation
- Physics-informed constraints (orbital mechanics)
- Multi-objective optimization (fuel, safety, time)
- Real-time trajectory sampling for control
- Integration with transformer-based controllers

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 Week 2 - Diffusion Models for Trajectory Planning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class DiffusionConfig:
    """Configuration for diffusion model parameters."""
    # Model architecture
    trajectory_dim: int = 18  # 3D position + velocity over 3 timesteps
    condition_dim: int = 21   # Spacecraft state dimension
    hidden_dims: List[int] = None
    time_embedding_dim: int = 128

    # Diffusion parameters
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = "linear"  # "linear", "cosine", "sigmoid"

    # Physics constraints
    max_velocity: float = 10.0
    max_acceleration: float = 5.0
    fuel_efficiency_weight: float = 0.3
    safety_constraint_weight: float = 0.5

    # Sampling parameters
    sampling_steps: int = 50
    eta: float = 0.0  # DDIM parameter (0.0 = deterministic)
    guidance_scale: float = 7.5

    def __post_init__(self):
        """Set default hidden dimensions if not provided."""
        if self.hidden_dims is None:
            self.hidden_dims = [256, 512, 512, 256]


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion timesteps."""

    def __init__(self, embedding_dim: int, max_period: int = 10000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal embeddings for timesteps.

        Args:
            timesteps: [batch_size] tensor of timestep values

        Returns:
            embeddings: [batch_size, embedding_dim] tensor
        """
        device = timesteps.device
        half_dim = self.embedding_dim // 2

        embeddings = math.log(self.max_period) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]

        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)

        if self.embedding_dim % 2 == 1:
            embeddings = torch.cat([embeddings, torch.zeros_like(embeddings[:, :1])], dim=-1)

        return embeddings


class ResidualBlock(nn.Module):
    """Residual block for U-Net architecture."""

    def __init__(self, in_channels: int, out_channels: int, time_embedding_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Main path
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_embedding_dim, out_channels)

        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)

        # Skip connection
        if in_channels != out_channels:
            self.skip_connection = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_connection = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass through residual block."""
        h = x

        # First convolution
        h = self.norm1(h)
        h = F.silu(h)
        h = self.conv1(h)

        # Add time embedding
        time_proj = self.time_proj(F.silu(time_emb))
        h = h + time_proj.unsqueeze(-1)

        # Second convolution
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # Skip connection
        return h + self.skip_connection(x)


class AttentionBlock(nn.Module):
    """Self-attention block for trajectory features."""

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through attention block."""
        batch_size, channels, length = x.shape

        # Normalize input
        h = self.norm(x)

        # Compute Q, K, V
        qkv = self.qkv(h)
        qkv = qkv.reshape(batch_size, 3, self.num_heads, self.head_dim, length)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [batch, heads, head_dim, length]

        # Compute attention
        attention = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)

        # Apply attention to values
        h = torch.matmul(v, attention.transpose(-2, -1))
        h = h.reshape(batch_size, channels, length)

        # Output projection
        h = self.proj_out(h)

        return x + h


class TrajectoryUNet(nn.Module):
    """U-Net architecture for trajectory diffusion model."""

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config

        # Time embedding
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(config.time_embedding_dim),
            nn.Linear(config.time_embedding_dim, config.time_embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(config.time_embedding_dim * 2, config.time_embedding_dim)
        )

        # Condition embedding (spacecraft state)
        self.condition_embedding = nn.Sequential(
            nn.Linear(config.condition_dim, config.time_embedding_dim),
            nn.SiLU(),
            nn.Linear(config.time_embedding_dim, config.time_embedding_dim)
        )

        # Input projection
        self.input_proj = nn.Conv1d(config.trajectory_dim, config.hidden_dims[0], kernel_size=1)

        # Encoder (downsampling)
        self.encoder_blocks = nn.ModuleList()
        self.encoder_attentions = nn.ModuleList()
        self.encoder_downsamples = nn.ModuleList()

        in_channels = config.hidden_dims[0]
        for i, out_channels in enumerate(config.hidden_dims):
            # Residual blocks
            self.encoder_blocks.append(nn.ModuleList([
                ResidualBlock(in_channels, out_channels, config.time_embedding_dim),
                ResidualBlock(out_channels, out_channels, config.time_embedding_dim)
            ]))

            # Attention block
            self.encoder_attentions.append(AttentionBlock(out_channels))

            # Downsample (except last layer)
            if i < len(config.hidden_dims) - 1:
                self.encoder_downsamples.append(nn.Conv1d(out_channels, out_channels,
                                                        kernel_size=3, stride=2, padding=1))
            else:
                self.encoder_downsamples.append(nn.Identity())

            in_channels = out_channels

        # Middle block
        mid_channels = config.hidden_dims[-1]
        self.middle_block = nn.Sequential(
            ResidualBlock(mid_channels, mid_channels, config.time_embedding_dim),
            AttentionBlock(mid_channels),
            ResidualBlock(mid_channels, mid_channels, config.time_embedding_dim)
        )

        # Decoder (upsampling)
        self.decoder_blocks = nn.ModuleList()
        self.decoder_attentions = nn.ModuleList()
        self.decoder_upsamples = nn.ModuleList()

        reversed_dims = list(reversed(config.hidden_dims))
        for i, out_channels in enumerate(reversed_dims):
            # Skip connection dimension
            skip_channels = config.hidden_dims[len(config.hidden_dims) - 1 - i]
            in_channels = reversed_dims[i - 1] if i > 0 else reversed_dims[0]

            # Residual blocks
            self.decoder_blocks.append(nn.ModuleList([
                ResidualBlock(in_channels + skip_channels, out_channels, config.time_embedding_dim),
                ResidualBlock(out_channels, out_channels, config.time_embedding_dim)
            ]))

            # Attention block
            self.decoder_attentions.append(AttentionBlock(out_channels))

            # Upsample (except last layer)
            if i < len(reversed_dims) - 1:
                self.decoder_upsamples.append(nn.ConvTranspose1d(out_channels, out_channels,
                                                               kernel_size=4, stride=2, padding=1))
            else:
                self.decoder_upsamples.append(nn.Identity())

        # Output projection
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, config.hidden_dims[0]),
            nn.SiLU(),
            nn.Conv1d(config.hidden_dims[0], config.trajectory_dim, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                condition: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through U-Net.

        Args:
            x: [batch_size, trajectory_dim, sequence_length] noisy trajectory
            timesteps: [batch_size] diffusion timesteps
            condition: [batch_size, condition_dim] spacecraft state

        Returns:
            noise_pred: [batch_size, trajectory_dim, sequence_length] predicted noise
        """
        # Embed time and condition
        time_emb = self.time_embedding(timesteps)
        cond_emb = self.condition_embedding(condition)
        emb = time_emb + cond_emb

        # Input projection
        h = self.input_proj(x)

        # Encoder
        encoder_features = []
        for i, (blocks, attention, downsample) in enumerate(
            zip(self.encoder_blocks, self.encoder_attentions, self.encoder_downsamples)
        ):
            # Residual blocks
            for block in blocks:
                h = block(h, emb)

            # Attention
            h = attention(h)

            # Store for skip connection
            encoder_features.append(h)

            # Downsample
            h = downsample(h)

        # Middle block
        for layer in self.middle_block:
            if isinstance(layer, ResidualBlock):
                h = layer(h, emb)
            else:
                h = layer(h)

        # Decoder
        for i, (blocks, attention, upsample) in enumerate(
            zip(self.decoder_blocks, self.decoder_attentions, self.decoder_upsamples)
        ):
            # Skip connection
            skip_features = encoder_features[-(i + 1)]
            if h.shape[-1] != skip_features.shape[-1]:
                # Handle dimension mismatch
                if h.shape[-1] < skip_features.shape[-1]:
                    h = F.interpolate(h, size=skip_features.shape[-1], mode='linear', align_corners=False)
                else:
                    skip_features = F.interpolate(skip_features, size=h.shape[-1], mode='linear', align_corners=False)

            h = torch.cat([h, skip_features], dim=1)

            # Residual blocks
            for block in blocks:
                h = block(h, emb)

            # Attention
            h = attention(h)

            # Upsample
            h = upsample(h)

        # Output projection
        return self.output_proj(h)


class SpacecraftDiffusionModel(nn.Module):
    """Main diffusion model for spacecraft trajectory generation."""

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.unet = TrajectoryUNet(config)

        # Create noise schedule
        self.register_buffer('betas', self._create_noise_schedule())

        alphas = 1.0 - self.betas
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))
        self.register_buffer('alphas_cumprod_prev',
                           torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]]))

        # Precompute values for sampling
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                           torch.sqrt(1.0 - self.alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod',
                           torch.log(1.0 - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod',
                           torch.sqrt(1.0 / self.alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod',
                           torch.sqrt(1.0 / self.alphas_cumprod - 1))

    def _create_noise_schedule(self) -> torch.Tensor:
        """Create noise schedule based on configuration."""
        if self.config.beta_schedule == "linear":
            return torch.linspace(self.config.beta_start, self.config.beta_end,
                                self.config.num_timesteps)
        elif self.config.beta_schedule == "cosine":
            return self._cosine_beta_schedule()
        elif self.config.beta_schedule == "sigmoid":
            return self._sigmoid_beta_schedule()
        else:
            raise ValueError(f"Unknown beta schedule: {self.config.beta_schedule}")

    def _cosine_beta_schedule(self) -> torch.Tensor:
        """Cosine noise schedule."""
        timesteps = self.config.num_timesteps
        s = 0.008
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((steps / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)

    def _sigmoid_beta_schedule(self) -> torch.Tensor:
        """Sigmoid noise schedule."""
        betas = torch.linspace(-6, 6, self.config.num_timesteps)
        return torch.sigmoid(betas) * (self.config.beta_end - self.config.beta_start) + self.config.beta_start

    def forward(self, trajectory: torch.Tensor, condition: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.

        Args:
            trajectory: [batch_size, trajectory_dim, sequence_length] clean trajectory
            condition: [batch_size, condition_dim] spacecraft state

        Returns:
            loss_dict: Dictionary containing loss components
        """
        batch_size = trajectory.shape[0]
        device = trajectory.device

        # Sample timesteps
        timesteps = torch.randint(0, self.config.num_timesteps, (batch_size,), device=device)

        # Sample noise
        noise = torch.randn_like(trajectory)

        # Add noise to trajectory
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[timesteps][:, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[timesteps][:, None, None]

        noisy_trajectory = sqrt_alphas_cumprod_t * trajectory + sqrt_one_minus_alphas_cumprod_t * noise

        # Predict noise
        noise_pred = self.unet(noisy_trajectory, timesteps, condition)

        # Compute losses
        mse_loss = F.mse_loss(noise_pred, noise)
        physics_loss = self._compute_physics_loss(trajectory, condition)
        fuel_loss = self._compute_fuel_efficiency_loss(trajectory)

        total_loss = (mse_loss +
                     self.config.safety_constraint_weight * physics_loss +
                     self.config.fuel_efficiency_weight * fuel_loss)

        return {
            'total_loss': total_loss,
            'mse_loss': mse_loss,
            'physics_loss': physics_loss,
            'fuel_loss': fuel_loss
        }

    def _compute_physics_loss(self, trajectory: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Compute physics constraint violations."""
        # Extract position and velocity from trajectory
        # Assuming trajectory is [batch, 18, seq_len] where 18 = 6 states * 3 timesteps
        batch_size, _, seq_len = trajectory.shape

        # Reshape to [batch, seq_len, 6] where 6 = [x, y, z, vx, vy, vz]
        trajectory_reshaped = trajectory.view(batch_size, 6, 3, seq_len)
        positions = trajectory_reshaped[:, :3]  # [batch, 3, 3, seq_len]
        velocities = trajectory_reshaped[:, 3:]  # [batch, 3, 3, seq_len]

        # Velocity constraints
        velocity_magnitudes = torch.norm(velocities, dim=1)  # [batch, 3, seq_len]
        velocity_violations = F.relu(velocity_magnitudes - self.config.max_velocity)

        # Acceleration constraints (finite differences)
        if seq_len > 1:
            velocity_diff = velocities[:, :, 1:] - velocities[:, :, :-1]  # [batch, 3, 2, seq_len]
            acceleration_magnitudes = torch.norm(velocity_diff, dim=1)  # [batch, 2, seq_len]
            acceleration_violations = F.relu(acceleration_magnitudes - self.config.max_acceleration)
        else:
            acceleration_violations = torch.zeros_like(velocity_violations[:, :1])

        return velocity_violations.mean() + acceleration_violations.mean()

    def _compute_fuel_efficiency_loss(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Compute fuel efficiency loss (minimize control effort)."""
        # Approximate control effort as trajectory smoothness
        if trajectory.shape[-1] > 1:
            trajectory_diff = trajectory[:, :, 1:] - trajectory[:, :, :-1]
            control_effort = torch.norm(trajectory_diff, dim=1).mean()
        else:
            control_effort = torch.zeros(1, device=trajectory.device)

        return control_effort

    @torch.no_grad()
    def sample(self, condition: torch.Tensor, num_samples: int = 1,
               trajectory_length: int = 3, guidance_scale: float = None) -> torch.Tensor:
        """
        Sample trajectories using DDIM sampling.

        Args:
            condition: [batch_size, condition_dim] spacecraft state
            num_samples: Number of trajectory samples to generate
            trajectory_length: Length of trajectory sequence
            guidance_scale: Classifier-free guidance scale

        Returns:
            trajectories: [batch_size * num_samples, trajectory_dim, trajectory_length]
        """
        if guidance_scale is None:
            guidance_scale = self.config.guidance_scale

        batch_size = condition.shape[0]
        device = condition.device

        # Expand condition for multiple samples
        condition_expanded = condition.repeat_interleave(num_samples, dim=0)

        # Initialize with random noise
        shape = (batch_size * num_samples, self.config.trajectory_dim, trajectory_length)
        trajectory = torch.randn(shape, device=device)

        # DDIM sampling
        timesteps = torch.linspace(self.config.num_timesteps - 1, 0,
                                 self.config.sampling_steps, dtype=torch.long, device=device)

        for i, timestep in enumerate(timesteps):
            t = timestep.expand(batch_size * num_samples)

            # Predict noise
            noise_pred = self.unet(trajectory, t, condition_expanded)

            # DDIM step
            alpha_t = self.alphas_cumprod[timestep]
            alpha_prev = self.alphas_cumprod[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0)

            pred_original = (trajectory - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)

            # Apply guidance (simplified classifier-free guidance)
            if guidance_scale > 1.0:
                # Unconditional prediction (using zero condition)
                uncond_condition = torch.zeros_like(condition_expanded)
                uncond_noise_pred = self.unet(trajectory, t, uncond_condition)
                uncond_pred_original = (trajectory - torch.sqrt(1 - alpha_t) * uncond_noise_pred) / torch.sqrt(alpha_t)

                # Apply guidance
                pred_original = uncond_pred_original + guidance_scale * (pred_original - uncond_pred_original)

            # Clip predictions
            pred_original = torch.clamp(pred_original, -1, 1)

            # Compute previous sample
            direction_noise = torch.sqrt(1 - alpha_prev) * noise_pred
            trajectory = torch.sqrt(alpha_prev) * pred_original + direction_noise

        return trajectory

    @torch.no_grad()
    def fast_sample(self, condition: torch.Tensor, num_samples: int = 1,
                   trajectory_length: int = 3, steps: int = 20) -> torch.Tensor:
        """Fast sampling with fewer denoising steps."""
        # Store original sampling steps
        original_steps = self.config.sampling_steps
        self.config.sampling_steps = steps

        # Sample with fewer steps
        result = self.sample(condition, num_samples, trajectory_length)

        # Restore original steps
        self.config.sampling_steps = original_steps

        return result


class TrajectoryDiffusionPlanner:
    """High-level interface for diffusion-based trajectory planning."""

    def __init__(self, config: DiffusionConfig, model_path: Optional[str] = None):
        self.config = config
        self.model = SpacecraftDiffusionModel(config)

        if model_path is not None:
            self.load_model(model_path)

        # Move to appropriate device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def plan_trajectory(self, spacecraft_state: np.ndarray, mission_objective: str = "docking",
                       num_candidates: int = 5, trajectory_length: int = 10) -> np.ndarray:
        """
        Plan optimal trajectory using diffusion model.

        Args:
            spacecraft_state: Current spacecraft state [21,]
            mission_objective: Mission type ("docking", "rendezvous", "abort")
            num_candidates: Number of trajectory candidates to generate
            trajectory_length: Length of planned trajectory

        Returns:
            optimal_trajectory: Best trajectory [trajectory_length, 6]
        """
        self.model.eval()

        # Convert state to tensor
        condition = torch.FloatTensor(spacecraft_state).unsqueeze(0).to(self.device)

        # Generate trajectory candidates
        with torch.no_grad():
            trajectories = self.model.sample(
                condition=condition,
                num_samples=num_candidates,
                trajectory_length=trajectory_length
            )

        # Evaluate candidates and select best
        best_trajectory = self._select_best_trajectory(trajectories, spacecraft_state, mission_objective)

        return best_trajectory.cpu().numpy()

    def _select_best_trajectory(self, trajectories: torch.Tensor, state: np.ndarray,
                              objective: str) -> torch.Tensor:
        """Select best trajectory based on mission objective."""
        batch_size, traj_dim, seq_len = trajectories.shape

        scores = torch.zeros(batch_size, device=trajectories.device)

        for i in range(batch_size):
            traj = trajectories[i]

            # Compute trajectory score based on objective
            if objective == "docking":
                scores[i] = self._score_docking_trajectory(traj, state)
            elif objective == "rendezvous":
                scores[i] = self._score_rendezvous_trajectory(traj, state)
            elif objective == "abort":
                scores[i] = self._score_abort_trajectory(traj, state)
            else:
                scores[i] = self._score_general_trajectory(traj, state)

        # Return best trajectory
        best_idx = torch.argmax(scores)
        return trajectories[best_idx]

    def _score_docking_trajectory(self, trajectory: torch.Tensor, state: np.ndarray) -> torch.Tensor:
        """Score trajectory for docking mission."""
        # Simplified scoring - would be more sophisticated in practice
        smoothness = -torch.var(trajectory)
        fuel_efficiency = -torch.norm(trajectory[3:6])  # Velocity components
        return smoothness + fuel_efficiency

    def _score_rendezvous_trajectory(self, trajectory: torch.Tensor, state: np.ndarray) -> torch.Tensor:
        """Score trajectory for rendezvous mission."""
        # Focus on approach efficiency
        approach_efficiency = -torch.norm(trajectory[:3, -1])  # Final position close to target
        return approach_efficiency

    def _score_abort_trajectory(self, trajectory: torch.Tensor, state: np.ndarray) -> torch.Tensor:
        """Score trajectory for abort mission."""
        # Focus on safety and distance
        safety_distance = torch.norm(trajectory[:3, -1])  # Final position far from target
        return safety_distance

    def _score_general_trajectory(self, trajectory: torch.Tensor, state: np.ndarray) -> torch.Tensor:
        """General trajectory scoring."""
        smoothness = -torch.var(trajectory)
        return smoothness

    def save_model(self, path: str):
        """Save diffusion model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)

    def load_model(self, path: str):
        """Load diffusion model."""
        checkpoint = torch.load(path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint['config']


def create_diffusion_planner(config_name: str = "default") -> TrajectoryDiffusionPlanner:
    """Factory function to create diffusion planner with different configurations."""

    configs = {
        "default": DiffusionConfig(),
        "fast": DiffusionConfig(
            num_timesteps=200,
            sampling_steps=20,
            hidden_dims=[128, 256, 256, 128]
        ),
        "high_quality": DiffusionConfig(
            num_timesteps=2000,
            sampling_steps=100,
            hidden_dims=[512, 1024, 1024, 512]
        ),
        "lightweight": DiffusionConfig(
            trajectory_dim=12,  # Smaller trajectory
            hidden_dims=[64, 128, 128, 64],
            num_timesteps=500,
            sampling_steps=25
        )
    }

    config = configs.get(config_name, configs["default"])
    return TrajectoryDiffusionPlanner(config)


# Example usage and testing
def test_diffusion_model():
    """Test diffusion model functionality."""
    print("Testing Spacecraft Trajectory Diffusion Model...")

    # Create configuration
    config = DiffusionConfig(
        trajectory_dim=18,
        condition_dim=21,
        hidden_dims=[64, 128, 128, 64],  # Smaller for testing
        num_timesteps=100,
        sampling_steps=10
    )

    # Create model
    model = SpacecraftDiffusionModel(config)

    # Test data
    batch_size = 4
    trajectory = torch.randn(batch_size, config.trajectory_dim, 3)
    condition = torch.randn(batch_size, config.condition_dim)

    # Test forward pass (training)
    print("Testing training forward pass...")
    loss_dict = model(trajectory, condition)
    print
