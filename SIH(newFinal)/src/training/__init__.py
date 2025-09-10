#!/usr/bin/env python3
"""
Training module for Autonomous Spacecraft Docking AI

This module provides training scripts, utilities, and configurations
for training the spacecraft docking AI agent using reinforcement learning.

The training system is designed for deep space missions where communication
delays prevent real-time human control, requiring fully autonomous operation.
"""

from .train_basic import (
    TrainingConfig,
    SpacecraftTrainer,
    load_config,
    main
)

__all__ = [
    'TrainingConfig',
    'SpacecraftTrainer',
    'load_config',
    'main'
]

__version__ = "1.0.0"
__author__ = "Spacecraft Docking AI Team"
__description__ = "Training infrastructure for autonomous spacecraft docking AI"
