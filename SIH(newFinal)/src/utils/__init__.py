#!/usr/bin/env python3
"""
Utilities module for Autonomous Spacecraft Docking AI

This module provides utility functions and classes for training, logging,
reward calculation, and other supporting functionality for the spacecraft
docking AI system.
"""

from .reward_functions import (
    DeepSpaceRewardCalculator,
    CurriculumRewardCalculator,
    RewardWeights,
    analyze_reward_distribution,
    create_reward_calculator
)

from .training_callbacks import (
    DeepSpaceTrainingCallback,
    CurriculumLearningCallback,
    EarlyStoppingCallback
)

from .logging_utils import (
    setup_training_logger,
    setup_experiment_logging,
    SpacecraftFormatter,
    TrainingMetricsHandler,
    StructuredLogger,
    TrainingProgressLogger,
    log_system_info,
    log_training_config,
    log_model_info,
    log_exception,
    create_training_summary
)

__all__ = [
    # Reward functions
    'DeepSpaceRewardCalculator',
    'CurriculumRewardCalculator',
    'RewardWeights',
    'analyze_reward_distribution',
    'create_reward_calculator',

    # Training callbacks
    'DeepSpaceTrainingCallback',
    'CurriculumLearningCallback',
    'EarlyStoppingCallback',

    # Logging utilities
    'setup_training_logger',
    'setup_experiment_logging',
    'SpacecraftFormatter',
    'TrainingMetricsHandler',
    'StructuredLogger',
    'TrainingProgressLogger',
    'log_system_info',
    'log_training_config',
    'log_model_info',
    'log_exception',
    'create_training_summary'
]

__version__ = "1.0.0"
__author__ = "Spacecraft Docking AI Team"
__description__ = "Utility functions for autonomous spacecraft docking AI training"
