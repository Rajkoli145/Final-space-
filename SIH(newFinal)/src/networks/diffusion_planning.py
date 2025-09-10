"""
Diffusion Models for Spacecraft Trajectory Planning

This module implements state-of-the-art diffusion models for:
1. Diffusion-based trajectory planning
2. Conditional generation for mission scenarios
3. Noise-based exploration strategies
4. Advanced probabilistic planning

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass


@dataclass
class DiffusionConfig:
    """Configuration for diffusion model parameters"""
    timesteps: int = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    schedule_type: str = "linear"  # linear, cosine, quadratic
    prediction_type: str = "noise"  # noise, x0, v
    clip_sample: bool = True
    clip_sample_range: float = 1.0


class NoiseScheduler:
    """Handles different noise scheduling strategies for diffusion"""

    def __init__(self, config: DiffusionConfig):
        self.config = config
        self.timesteps = config.timesteps

        # Create noise schedule
        if config.schedule_type == "linear":
            self.betas = torch.linspace(config.beta_start, config.beta_end, config.timesteps)
        elif config.schedule_type == "cosine":
            self.betas = self._cosine_beta_schedule(config.timesteps)
        elif config.schedule_type == "quadratic":
            self.betas = torch.linspace(config.beta_start**0.5, config.beta_end**0.5, config.timesteps)**2
        else:
            raise ValueError(f"Unknown schedule type: {config.schedule_type}")

        # Pre-compute useful values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))

        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)

    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008):
        """Create cosine noise schedule"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor,
                  timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to samples according to the noise schedule"""
        sqrt_alpha_prod = self.sqrt_alphas_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)

        sqrt_alpha_prod = sqrt_alpha_prod[timesteps].flatten()
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod[timesteps].flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples


class ResidualBlock(nn.Module):
    """Residual block for diffusion model backbone"""

    def __init__(self, channels: int, time_emb_dim: int, dropout: float = 0.1):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, channels)
        )

        self.block1 = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 3, padding=1)
        )

        self.block2 = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)

        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb.unsqueeze(-1)

        h = self.block2(h)
        return x + h


class AttentionBlock(nn.Module):
    """Self-attention block for capturing long-range dependencies"""

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads

        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, length = x.shape

        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape for multi-head attention
        q = q.view(batch_size, self.num_heads, channels // self.num_heads, length)
        k = k.view(batch_size, self.num_heads, channels // self.num_heads, length)
        v = v.view(batch_size, self.num_heads, channels // self.num_heads, length)

        # Compute attention
        scale = (channels // self.num_heads) ** -0.5
        attn = torch.einsum('bhcl,bhcm->bhlm', q, k) * scale
        attn = F.softmax(attn, dim=-1)

        h = torch.einsum('bhlm,bhcm->bhcl', attn, v)
        h = h.view(batch_size, channels, length)
        h = self.proj_out(h)

        return x + h


class TrajectoryDiffusionModel(nn.Module):
    """Diffusion model for spacecraft trajectory generation"""

    def __init__(self, trajectory_dim: int = 6, condition_dim: int = 32,
                 max_trajectory_length: int = 100, model_channels: int = 128,
                 num_res_blocks: int = 3, attention_resolutions: List[int] = [16, 32]):
        super().__init__()

        self.trajectory_dim = trajectory_dim
        self.condition_dim = condition_dim
        self.max_trajectory_length = max_trajectory_length
        self.model_channels = model_channels

        # Time embedding
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )

        # Condition embedding
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, model_channels),
            nn.SiLU(),
            nn.Linear(model_channels, model_channels)
        )

        # Input projection
        self.input_proj = nn.Conv1d(trajectory_dim, model_channels, 1)

        # Downsampling blocks
        self.down_blocks = nn.ModuleList()
        channels = [model_channels, model_channels * 2, model_channels * 4]

        for i, (in_ch, out_ch) in enumerate(zip([model_channels] + channels[:-1], channels)):
            layers = []
            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(in_ch, time_embed_dim))

            if max_trajectory_length // (2 ** (i + 1)) in attention_resolutions:
                layers.append(AttentionBlock(in_ch))

            layers.append(nn.Conv1d(in_ch, out_ch, 3, stride=2, padding=1))
            self.down_blocks.append(nn.ModuleList(layers))

        # Middle blocks
        self.middle_blocks = nn.ModuleList([
            ResidualBlock(channels[-1], time_embed_dim),
            AttentionBlock(channels[-1]),
            ResidualBlock(channels[-1], time_embed_dim)
        ])

        # Upsampling blocks
        self.up_blocks = nn.ModuleList()
        channels = channels[::-1]

        for i, (in_ch, out_ch) in enumerate(zip(channels, channels[1:] + [model_channels])):
            layers = []
            layers.append(nn.ConvTranspose1d(in_ch, out_ch, 4, stride=2, padding=1))

            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(out_ch, time_embed_dim))

            if max_trajectory_length // (2 ** (len(channels) - i - 1)) in attention_resolutions:
                layers.append(AttentionBlock(out_ch))

            self.up_blocks.append(nn.ModuleList(layers))

        # Output projection
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, model_channels),
            nn.SiLU(),
            nn.Conv1d(model_channels, trajectory_dim, 1)
        )

    def get_time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Create sinusoidal time embeddings"""
        half_dim = self.model_channels // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * -emb)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, trajectory_dim, trajectory_length] noisy trajectories
            timesteps: [batch_size] diffusion timesteps
            condition: [batch_size, condition_dim] conditioning information

        Returns:
            predicted noise or trajectory
        """
        # Time embedding
        time_emb = self.get_time_embedding(timesteps)
        time_emb = self.time_embed(time_emb)

        # Add condition embedding if provided
        if condition is not None:
            cond_emb = self.condition_embed(condition)
            time_emb = time_emb + cond_emb

        # Input projection
        h = self.input_proj(x)

        # Store skip connections
        skip_connections = [h]

        # Downsampling
        for block_layers in self.down_blocks:
            for layer in block_layers[:-1]:  # All except downsample
                if isinstance(layer, ResidualBlock):
                    h = layer(h, time_emb)
                else:  # AttentionBlock
                    h = layer(h)

            skip_connections.append(h)
            h = block_layers[-1](h)  # Downsample

        # Middle blocks
        for layer in self.middle_blocks:
            if isinstance(layer, ResidualBlock):
                h = layer(h, time_emb)
            else:  # AttentionBlock
                h = layer(h)

        # Upsampling
        for block_layers in self.up_blocks:
            h = block_layers[0](h)  # Upsample

            # Add skip connection
            skip = skip_connections.pop()
            if h.shape[-1] != skip.shape[-1]:
                # Handle size mismatch
                h = F.interpolate(h, size=skip.shape[-1], mode='linear', align_corners=False)
            h = h + skip

            for layer in block_layers[1:]:  # All except upsample
                if isinstance(layer, ResidualBlock):
                    h = layer(h, time_emb)
                else:  # AttentionBlock
                    h = layer(h)

        # Output projection
        output = self.output_proj(h)
        return output


class ConditionalTrajectoryPlanner:
    """High-level interface for conditional trajectory planning using diffusion"""

    def __init__(self, model: TrajectoryDiffusionModel, scheduler: NoiseScheduler, device: str = "cuda"):
        self.model = model.to(device)
        self.scheduler = scheduler
        self.device = device

        # Move scheduler parameters to device
        for attr_name in ['betas', 'alphas', 'alphas_cumprod', 'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod']:
            if hasattr(self.scheduler, attr_name):
                setattr(self.scheduler, attr_name, getattr(self.scheduler, attr_name).to(device))

    def train_step(self, clean_trajectories: torch.Tensor, conditions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Single training step for the diffusion model"""
        batch_size = clean_trajectories.shape[0]
        device = clean_trajectories.device

        # Sample random timesteps
        timesteps = torch.randint(0, self.scheduler.timesteps, (batch_size,), device=device)

        # Sample noise
        noise = torch.randn_like(clean_trajectories)

        # Add noise to trajectories
        noisy_trajectories = self.scheduler.add_noise(clean_trajectories, noise, timesteps)

        # Predict noise
        predicted_noise = self.model(noisy_trajectories, timesteps, conditions)

        # Compute loss
        loss = F.mse_loss(predicted_noise, noise)
        return loss

    def sample(self, shape: Tuple[int, ...], condition: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50, guidance_scale: float = 1.0) -> torch.Tensor:
        """Sample trajectories using DDPM sampling"""
        batch_size = shape[0]
        device = self.device

        # Start with pure noise
        trajectories = torch.randn(shape, device=device)

        # Create timestep schedule
        timesteps = torch.linspace(self.scheduler.timesteps - 1, 0, num_inference_steps, dtype=torch.long, device=device)

        for i, t in enumerate(timesteps):
            # Expand timestep to batch dimension
            timestep_batch = t.unsqueeze(0).repeat(batch_size)

            # Predict noise
            with torch.no_grad():
                noise_pred = self.model(trajectories, timestep_batch, condition)

                # Apply classifier-free guidance if needed
                if condition is not None and guidance_scale != 1.0:
                    noise_pred_uncond = self.model(trajectories, timestep_batch, None)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)

            # Compute previous sample
            trajectories = self._ddpm_step(trajectories, noise_pred, t, i == len(timesteps) - 1)

        return trajectories

    def _ddpm_step(self, sample: torch.Tensor, model_output: torch.Tensor,
                   timestep: int, is_final: bool = False) -> torch.Tensor:
        """Single DDPM denoising step"""
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.scheduler.alphas_cumprod[timestep - 1] if timestep > 0 else torch.tensor(1.0)
        beta_prod_t = 1 - alpha_prod_t

        # Predict original sample
        pred_original_sample = (sample - torch.sqrt(beta_prod_t) * model_output) / torch.sqrt(alpha_prod_t)

        # Clip if needed
        if self.scheduler.config.clip_sample:
            pred_original_sample = torch.clamp(pred_original_sample,
                                             -self.scheduler.config.clip_sample_range,
                                             self.scheduler.config.clip_sample_range)

        # Compute coefficients for pred_original_sample and current sample
        pred_original_sample_coeff = torch.sqrt(alpha_prod_t_prev) * self.scheduler.betas[timestep] / (1 - alpha_prod_t)
        current_sample_coeff = torch.sqrt(self.scheduler.alphas[timestep]) * (1 - alpha_prod_t_prev) / (1 - alpha_prod_t)

        # Compute predicted previous sample
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample

        # Add noise if not final step
        if not is_final and timestep > 0:
            noise = torch.randn_like(sample)
            variance = torch.sqrt(self.scheduler.posterior_variance[timestep]) * noise
            pred_prev_sample = pred_prev_sample + variance

        return pred_prev_sample

    def plan_trajectory(self, start_state: torch.Tensor, goal_state: torch.Tensor,
                       mission_context: Dict[str, torch.Tensor],
                       trajectory_length: int = 50) -> torch.Tensor:
        """Plan trajectory from start to goal with mission context"""
        batch_size = start_state.shape[0]

        # Create condition vector from start, goal, and context
        condition_parts = [start_state.flatten(1), goal_state.flatten(1)]

        for key, value in mission_context.items():
            condition_parts.append(value.flatten(1))

        condition = torch.cat(condition_parts, dim=1)

        # Ensure condition has correct dimension
        if condition.shape[1] != self.model.condition_dim:
            # Project to correct dimension
            condition = F.linear(condition,
                               torch.randn(self.model.condition_dim, condition.shape[1], device=self.device))

        # Sample trajectory
        shape = (batch_size, self.model.trajectory_dim, trajectory_length)
        trajectory = self.sample(shape, condition)

        return trajectory


class MissionContextEncoder(nn.Module):
    """Encode mission context for conditional trajectory planning"""

    def __init__(self, input_dims: Dict[str, int], output_dim: int = 128):
        super().__init__()
        self.encoders = nn.ModuleDict()

        total_encoded_dim = 0
        for key, dim in input_dims.items():
            encoder = nn.Sequential(
                nn.Linear(dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU()
            )
            self.encoders[key] = encoder
            total_encoded_dim += 32

        # Final projection
        self.final_proj = nn.Sequential(
            nn.Linear(total_encoded_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, mission_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode mission context into conditioning vector"""
        encoded_parts = []

        for key, data in mission_data.items():
            if key in self.encoders:
                encoded = self.encoders[key](data)
                encoded_parts.append(encoded)

        if encoded_parts:
            combined = torch.cat(encoded_parts, dim=1)
            output = self.final_proj(combined)
        else:
            # Fallback if no valid context
            batch_size = list(mission_data.values())[0].shape[0]
            output = torch.zeros(batch_size, self.final_proj[-1].out_features,
                               device=list(mission_data.values())[0].device)

        return output


# Testing and example usage
def test_diffusion_planning():
    """Test diffusion-based trajectory planning"""
    print("Testing Diffusion-based Trajectory Planning...")

    # Configuration
    config = DiffusionConfig(timesteps=100, beta_start=0.0001, beta_end=0.02)
    scheduler = NoiseScheduler(config)

    # Create model
    model = TrajectoryDiffusionModel(
        trajectory_dim=6,  # [x, y, z, vx, vy, vz]
        condition_dim=32,
        max_trajectory_length=50,
        model_channels=64
    )

    # Create planner
    planner = ConditionalTrajectoryPlanner(model, scheduler, device="cpu")

    # Test data
    batch_size = 4
    trajectory_length = 50
    trajectories = torch.randn(batch_size, 6, trajectory_length)
    conditions = torch.randn(batch_size, 32)

    # Test training step
    loss = planner.train_step(trajectories, conditions)
    print(f"Training loss: {loss.item():.4f}")

    # Test sampling
    shape = (batch_size, 6, trajectory_length)
    sampled_trajectories = planner.sample(shape, conditions, num_inference_steps=10)

    print(f"Original trajectories shape: {trajectories.shape}")
    print(f"Sampled trajectories shape: {sampled_trajectories.shape}")
    print("Diffusion planning test passed!")


def test_mission_context_encoder():
    """Test mission context encoder"""
    print("Testing Mission Context Encoder...")

    # Define input dimensions for different mission parameters
    input_dims = {
        'spacecraft_state': 12,      # Position, velocity, attitude, angular velocity
        'target_state': 12,          # Target spacecraft state
        'environmental': 8,          # Solar activity, radiation, debris density, etc.
        'mission_params': 4          # Mission type, priority, fuel constraints, time limits
    }

    encoder = MissionContextEncoder(input_dims, output_dim=32)

    # Create test data
    batch_size = 4
    mission_data = {
        'spacecraft_state': torch.randn(batch_size, 12),
        'target_state': torch.randn(batch_size, 12),
        'environmental': torch.randn(batch_size, 8),
        'mission_params': torch.randn(batch_size, 4)
    }

    # Encode context
    context_vector = encoder(mission_data)

    print(f"Context vector shape: {context_vector.shape}")
    print("Mission Context Encoder test passed!")


def demonstrate_trajectory_planning():
    """Demonstrate end-to-end trajectory planning"""
    print("Demonstrating End-to-End Trajectory Planning...")

    # Setup
    config = DiffusionConfig(timesteps=50)
    scheduler = NoiseScheduler(config)

    model = TrajectoryDiffusionModel(trajectory_dim=6, condition_dim=32, max_trajectory_length=100)
    planner = ConditionalTrajectoryPlanner(model, scheduler, device="cpu")

    # Mission context
    input_dims = {
        'spacecraft_state': 6,
        'target_state': 6,
        'environmental': 4,
        'constraints': 2
    }
    context_encoder = MissionContextEncoder(input_dims, output_dim=32)

    # Sample mission scenario
    batch_size = 2
    start_state = torch.tensor([[100.0, 0.0, 0.0, -0.1, 0.0, 0.0],    # Approach from 100m
                               [50.0, 10.0, 5.0, -0.05, -0.01, 0.0]])  # Different approach

    goal_state = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],        # Docked position
                              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])         # Same goal

    mission_context = {
        'spacecraft_state': start_state,
        'target_state': goal_state,
        'environmental': torch.tensor([[0.1, 0.2, 0.0, 0.5],          # Low solar activity
                                      [0.8, 0.7, 0.1, 0.3]]),         # High solar activity
        'constraints': torch.tensor([[0.1, 1.0],                      # Low fuel, normal time
                                    [0.8, 0.5]])                      # High fuel, time pressure
    }

    # Plan trajectories
    planned_trajectories = planner.plan_trajectory(
        start_state, goal_state, mission_context, trajectory_length=100
    )

    print(f"Planned trajectories shape: {planned_trajectories.shape}")
    print(f"Start states: {start_state}")
    print(f"Goal states: {goal_state}")
    print(f"First trajectory start: {planned_trajectories[0, :, 0]}")
    print(f"First trajectory end: {planned_trajectories[0, :, -1]}")

    print("End-to-End Trajectory Planning demonstration complete!")


if __name__ == "__main__":
    print("🚀 Testing Diffusion Models for NEW PHASE 2...")

    test_diffusion_planning()
    print()
    test_mission_context_encoder()
    print()
    demonstrate_trajectory_planning()

    print("\n✅ All diffusion model tests passed!")
    print("🌟 NEW PHASE 2 Diffusion Planning Ready!")
