#!/usr/bin/env python3
"""
Environments module for Autonomous Spacecraft Docking AI

This module provides Gymnasium-compatible environments for training and
evaluating spacecraft docking agents. The environments are designed to work
with multiple simulator backends through a universal interface system.

Key Features:
- Universal simulator interface support (Basilisk, Orbiter, Mock, etc.)
- Standardized observation and action spaces
- Deep space optimized reward functions
- Configurable difficulty levels for curriculum learning
- Training and evaluation modes
- Comprehensive episode management and metrics
"""

from .spacecraft_docking_env import SpacecraftDockingEnv

__all__ = [
    'SpacecraftDockingEnv'
]

__version__ = "1.0.0"
__author__ = "Spacecraft Docking AI Team"
__description__ = "Gymnasium environments for autonomous spacecraft docking"

# Environment registry for easy creation
AVAILABLE_ENVIRONMENTS = {
    'spacecraft_docking': SpacecraftDockingEnv,
}

def create_environment(env_name: str, **kwargs):
    """
    Factory function to create environments by name.

    Args:
        env_name: Name of environment to create
        **kwargs: Environment configuration parameters

    Returns:
        Configured environment instance

    Raises:
        ValueError: If environment name is not recognized
    """
    if env_name not in AVAILABLE_ENVIRONMENTS:
        available = list(AVAILABLE_ENVIRONMENTS.keys())
        raise ValueError(f"Unknown environment '{env_name}'. Available: {available}")

    env_class = AVAILABLE_ENVIRONMENTS[env_name]
    return env_class(**kwargs)

def list_environments():
    """List all available environments."""
    return list(AVAILABLE_ENVIRONMENTS.keys())
