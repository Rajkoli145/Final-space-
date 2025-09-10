#!/usr/bin/env python3
"""
Interfaces module for Autonomous Spacecraft Docking AI

This module provides universal interfaces for connecting the spacecraft docking
AI system to different simulator backends. The interface system allows the same
AI agent to work with various physics simulation platforms including Basilisk,
Orbiter Space Flight Simulator, and custom simulators.

Key Features:
- Universal simulator interface protocol
- Standardized observation and action formats
- Support for multiple physics engines
- Mock simulator for testing and development
- Extensible design for new simulator integration
- Real-time and batch simulation modes
"""

from .base_interface import (
    BaseSimulatorInterface,
    SimulatorType,
    SimulationConfig,
    SpacecraftObservation,
    SpacecraftAction,
    SimulationInfo,
    SpacecraftState,
    validate_observation_array,
    validate_action_array
)

from .mock_simulator import MockSimulatorInterface

__all__ = [
    'BaseSimulatorInterface',
    'SimulatorType',
    'SimulationConfig',
    'SpacecraftObservation',
    'SpacecraftAction',
    'SimulationInfo',
    'SpacecraftState',
    'validate_observation_array',
    'validate_action_array',
    'MockSimulatorInterface'
]

__version__ = "1.0.0"
__author__ = "Spacecraft Docking AI Team"
__description__ = "Universal simulator interfaces for autonomous spacecraft docking"

# Simulator registry for easy creation
AVAILABLE_SIMULATORS = {
    'mock': MockSimulatorInterface,
    # 'basilisk': BasiliskSimulatorInterface,  # To be implemented
    # 'orbiter': OrbiterSimulatorInterface,    # To be implemented
}

def create_simulator(simulator_name: str, config: dict = None):
    """
    Factory function to create simulator interfaces by name.

    Args:
        simulator_name: Name of simulator to create ('mock', 'basilisk', 'orbiter')
        config: Optional configuration dictionary

    Returns:
        Configured simulator interface instance

    Raises:
        ValueError: If simulator name is not recognized
    """
    if simulator_name not in AVAILABLE_SIMULATORS:
        available = list(AVAILABLE_SIMULATORS.keys())
        raise ValueError(f"Unknown simulator '{simulator_name}'. Available: {available}")

    simulator_class = AVAILABLE_SIMULATORS[simulator_name]

    if config is not None:
        return simulator_class(config)
    else:
        return simulator_class()

def list_simulators():
    """List all available simulator interfaces."""
    return list(AVAILABLE_SIMULATORS.keys())

def get_simulator_info(simulator_name: str):
    """Get information about a specific simulator interface."""
    if simulator_name not in AVAILABLE_SIMULATORS:
        raise ValueError(f"Unknown simulator '{simulator_name}'")

    simulator_class = AVAILABLE_SIMULATORS[simulator_name]
    return {
        'name': simulator_name,
        'class': simulator_class.__name__,
        'description': simulator_class.__doc__ or "No description available"
    }
