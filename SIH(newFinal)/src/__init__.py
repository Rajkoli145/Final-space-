#!/usr/bin/env python3
"""
Autonomous Spacecraft Docking AI - Main Source Package

This package contains the core implementation of an autonomous spacecraft docking
AI agent designed for deep space missions where communication delays prevent
real-time human control.

The system provides:
- Reinforcement learning agents optimized for deep space operations
- Universal simulator interfaces supporting multiple physics engines
- Advanced reward functions for multi-objective optimization
- Comprehensive training and evaluation infrastructure
- Production-ready deployment tools

Modules:
- agents: AI agent implementations (PPO, Deep Space variants)
- environments: Gymnasium-compatible training environments
- interfaces: Universal simulator interface adapters
- networks: Neural network architectures
- training: Training scripts and utilities
- utils: Supporting utilities and tools
"""

__version__ = "1.0.0"
__author__ = "Spacecraft Docking AI Team"
__description__ = "Autonomous spacecraft docking AI for deep space missions"

# Core exports for easy access
from . import agents
from . import environments
from . import interfaces
from . import networks
from . import training
from . import utils

__all__ = [
    'agents',
    'environments',
    'interfaces',
    'networks',
    'training',
    'utils'
]
