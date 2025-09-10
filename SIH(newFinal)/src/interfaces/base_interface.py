#!/usr/bin/env python3
"""
Base Interface for Universal Spacecraft Simulator Integration

This module defines the abstract base class for integrating different spacecraft simulators
(Basilisk, Orbiter Space Flight Simulator, custom simulators) with our AI agent.

The interface standardizes communication between any physics simulator and the AI agent,
allowing the same AI model to work across different simulation platforms.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path

# Configure logging
logger = logging.getLogger(__name__)


class SimulatorType(Enum):
    """Supported simulator types"""
    BASILISK = "basilisk"
    ORBITER = "orbiter"
    CUSTOM = "custom"
    MOCK = "mock"  # For testing


class SpacecraftState(Enum):
    """Spacecraft operational states"""
    INITIALIZED = "initialized"
    APPROACHING = "approaching"
    DOCKING = "docking"
    DOCKED = "docked"
    SEPARATED = "separated"
    EMERGENCY = "emergency"
    FAILED = "failed"


@dataclass
class SimulationConfig:
    """Configuration for simulation parameters"""
    timestep: float = 0.01  # Physics timestep in seconds
    control_frequency: float = 20.0  # Control commands per second
    max_simulation_time: float = 3600.0  # Maximum simulation time in seconds
    max_episode_steps: int = 1000  # Maximum steps per episode
    real_time_factor: float = 1.0  # Real-time multiplier
    enable_visualization: bool = False
    log_level: str = "INFO"


@dataclass
class SpacecraftObservation:
    """Standardized observation data structure"""
    # Position relative to target [x, y, z] in meters
    relative_position: np.ndarray

    # Velocity relative to target [vx, vy, vz] in m/s
    relative_velocity: np.ndarray

    # Orientation relative to target [roll, pitch, yaw] in radians
    relative_orientation: np.ndarray

    # Angular velocity [wx, wy, wz] in rad/s
    angular_velocity: np.ndarray

    # Distance to target in meters
    distance_to_target: float

    # Fuel level (0.0 to 1.0)
    fuel_level: float

    # Communication delay to Earth in seconds
    communication_delay: float = 0.0

    # Sensor health indicators (0.0 to 1.0 for each sensor)
    sensor_health: Dict[str, float] = None

    # Environmental conditions
    radiation_level: float = 0.0
    debris_density: float = 0.0

    # Timestamp
    timestamp: float = 0.0

    def __post_init__(self):
        """Initialize default values and validate data"""
        if self.sensor_health is None:
            self.sensor_health = {
                'position': 1.0,
                'velocity': 1.0,
                'orientation': 1.0,
                'fuel': 1.0
            }

        # Validate array shapes
        assert self.relative_position.shape == (3,), "Position must be 3D vector"
        assert self.relative_velocity.shape == (3,), "Velocity must be 3D vector"
        assert self.relative_orientation.shape == (3,), "Orientation must be 3D vector"
        assert self.angular_velocity.shape == (3,), "Angular velocity must be 3D vector"

    def to_array(self) -> np.ndarray:
        """Convert observation to flat numpy array for AI agent"""
        obs = np.concatenate([
            self.relative_position,
            self.relative_velocity,
            self.relative_orientation,
            self.angular_velocity,
            [self.distance_to_target],
            [self.fuel_level],
            [self.communication_delay],
            list(self.sensor_health.values()),
            [self.radiation_level],
            [self.debris_density]
        ])
        return obs.astype(np.float32)

    @classmethod
    def from_array(cls, obs_array: np.ndarray) -> 'SpacecraftObservation':
        """Create observation from flat numpy array"""
        return cls(
            relative_position=obs_array[0:3],
            relative_velocity=obs_array[3:6],
            relative_orientation=obs_array[6:9],
            angular_velocity=obs_array[9:12],
            distance_to_target=obs_array[12],
            fuel_level=obs_array[13],
            communication_delay=obs_array[14],
            sensor_health={
                'position': obs_array[15],
                'velocity': obs_array[16],
                'orientation': obs_array[17],
                'fuel': obs_array[18]
            },
            radiation_level=obs_array[19],
            debris_density=obs_array[20]
        )


@dataclass
class SpacecraftAction:
    """Standardized action command structure"""
    # Thrust commands [x, y, z] normalized -1.0 to +1.0
    thrust_command: np.ndarray

    # Torque commands [roll, pitch, yaw] normalized -1.0 to +1.0
    torque_command: np.ndarray

    # Emergency stop flag
    emergency_stop: bool = False

    # Action timestamp
    timestamp: float = 0.0

    def __post_init__(self):
        """Validate action data"""
        assert self.thrust_command.shape == (3,), "Thrust command must be 3D vector"
        assert self.torque_command.shape == (3,), "Torque command must be 3D vector"

        # Ensure commands are in valid range
        self.thrust_command = np.clip(self.thrust_command, -1.0, 1.0)
        self.torque_command = np.clip(self.torque_command, -1.0, 1.0)

    def to_array(self) -> np.ndarray:
        """Convert action to flat numpy array"""
        return np.concatenate([
            self.thrust_command,
            self.torque_command
        ]).astype(np.float32)

    @classmethod
    def from_array(cls, action_array: np.ndarray) -> 'SpacecraftAction':
        """Create action from flat numpy array"""
        return cls(
            thrust_command=action_array[0:3],
            torque_command=action_array[3:6]
        )


@dataclass
class SimulationInfo:
    """Additional information about simulation state"""
    simulation_time: float
    spacecraft_state: SpacecraftState
    is_docked: bool
    is_collision: bool
    fuel_consumed: float
    safety_violations: List[str]
    performance_metrics: Dict[str, float]
    debug_info: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize default values"""
        if self.debug_info is None:
            self.debug_info = {}


class BaseSimulatorInterface(ABC):
    """
    Abstract base class for spacecraft simulator interfaces.

    This class defines the standard interface that all simulator adapters must implement.
    It ensures consistent communication between the AI agent and different simulators.
    """

    def __init__(self, config: SimulationConfig, simulator_type: SimulatorType):
        """
        Initialize the simulator interface.

        Args:
            config: Simulation configuration parameters
            simulator_type: Type of simulator being interfaced
        """
        self.config = config
        self.simulator_type = simulator_type
        self._is_initialized = False
        self._is_running = False
        self._current_time = 0.0
        self._step_count = 0

        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.{simulator_type.value}")
        self.logger.setLevel(getattr(logging, config.log_level))

        # Performance tracking
        self._performance_metrics = {
            'total_steps': 0,
            'avg_step_time': 0.0,
            'fuel_consumed': 0.0,
            'safety_violations': 0
        }

        self.logger.info(f"Initializing {simulator_type.value} interface")

    @abstractmethod
    def initialize_simulation(self, scenario_config: Dict[str, Any]) -> bool:
        """
        Initialize the simulation environment.

        Args:
            scenario_config: Scenario-specific configuration parameters

        Returns:
            bool: True if initialization successful, False otherwise
        """
        pass

    @abstractmethod
    def reset_simulation(self, **kwargs) -> SpacecraftObservation:
        """
        Reset the simulation to initial conditions.

        Args:
            **kwargs: Reset parameters (initial conditions, randomization, etc.)

        Returns:
            SpacecraftObservation: Initial observation after reset
        """
        pass

    @abstractmethod
    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, SimulationInfo]:
        """
        Execute one simulation step with the given action.

        Args:
            action: Control commands to execute

        Returns:
            Tuple containing:
                - SpacecraftObservation: New state after action
                - float: Reward signal
                - bool: Whether episode is terminated
                - SimulationInfo: Additional simulation information
        """
        pass

    @abstractmethod
    def close_simulation(self) -> None:
        """Clean up and close the simulation."""
        pass

    @abstractmethod
    def get_observation_space_info(self) -> Dict[str, Any]:
        """
        Get information about the observation space.

        Returns:
            Dict with observation space metadata
        """
        pass

    @abstractmethod
    def get_action_space_info(self) -> Dict[str, Any]:
        """
        Get information about the action space.

        Returns:
            Dict with action space metadata
        """
        pass

    def validate_action(self, action: SpacecraftAction) -> bool:
        """
        Validate that the action is within acceptable bounds.

        Args:
            action: Action to validate

        Returns:
            bool: True if action is valid
        """
        try:
            # Check for NaN or infinite values
            if np.any(np.isnan(action.thrust_command)) or np.any(np.isinf(action.thrust_command)):
                self.logger.warning("Invalid thrust command: contains NaN or Inf")
                return False

            if np.any(np.isnan(action.torque_command)) or np.any(np.isinf(action.torque_command)):
                self.logger.warning("Invalid torque command: contains NaN or Inf")
                return False

            # Check command ranges
            if np.any(np.abs(action.thrust_command) > 1.0):
                self.logger.warning("Thrust command outside [-1, 1] range")
                return False

            if np.any(np.abs(action.torque_command) > 1.0):
                self.logger.warning("Torque command outside [-1, 1] range")
                return False

            return True

        except Exception as e:
            self.logger.error(f"Action validation failed: {e}")
            return False

    def calculate_reward(self, obs: SpacecraftObservation, action: SpacecraftAction,
                        info: SimulationInfo) -> float:
        """
        Calculate reward signal based on observation and simulation state.

        This is a default implementation that can be overridden by specific simulators.

        Args:
            obs: Current observation
            action: Action taken
            info: Simulation information

        Returns:
            float: Reward value
        """
        reward = 0.0

        # Distance-based reward (closer is better)
        distance_reward = -obs.distance_to_target * 0.1
        reward += distance_reward

        # Velocity reward (slower approach is safer)
        velocity_magnitude = np.linalg.norm(obs.relative_velocity)
        if obs.distance_to_target < 10.0:  # Close to target
            velocity_reward = -velocity_magnitude * 2.0  # Penalize high velocity when close
        else:
            velocity_reward = -velocity_magnitude * 0.5  # Less penalty when far
        reward += velocity_reward

        # Fuel efficiency reward
        fuel_usage = np.linalg.norm(action.thrust_command)
        fuel_penalty = -fuel_usage * 0.1
        reward += fuel_penalty

        # Success bonus
        if info.is_docked:
            reward += 1000.0

        # Collision penalty
        if info.is_collision:
            reward -= 1000.0

        # Safety violations penalty
        if info.safety_violations:
            reward -= len(info.safety_violations) * 50.0

        return reward

    def get_performance_metrics(self) -> Dict[str, float]:
        """Get current performance metrics."""
        return self._performance_metrics.copy()

    def update_performance_metrics(self, step_time: float, fuel_consumed: float,
                                 safety_violations: int) -> None:
        """Update performance tracking metrics."""
        self._performance_metrics['total_steps'] += 1

        # Update average step time
        current_avg = self._performance_metrics['avg_step_time']
        n = self._performance_metrics['total_steps']
        self._performance_metrics['avg_step_time'] = (current_avg * (n-1) + step_time) / n

        self._performance_metrics['fuel_consumed'] += fuel_consumed
        self._performance_metrics['safety_violations'] += safety_violations

    def is_initialized(self) -> bool:
        """Check if simulator is initialized."""
        return self._is_initialized

    def is_running(self) -> bool:
        """Check if simulation is currently running."""
        return self._is_running

    def get_simulation_time(self) -> float:
        """Get current simulation time."""
        return self._current_time

    def get_step_count(self) -> int:
        """Get current step count."""
        return self._step_count

    def set_log_level(self, level: str) -> None:
        """Set logging level."""
        self.logger.setLevel(getattr(logging, level.upper()))
        self.config.log_level = level.upper()

    def export_configuration(self) -> Dict[str, Any]:
        """Export current configuration for reproducibility."""
        return {
            'simulator_type': self.simulator_type.value,
            'config': {
                'timestep': self.config.timestep,
                'control_frequency': self.config.control_frequency,
                'max_simulation_time': self.config.max_simulation_time,
                'real_time_factor': self.config.real_time_factor,
                'enable_visualization': self.config.enable_visualization,
                'log_level': self.config.log_level
            },
            'performance_metrics': self._performance_metrics
        }

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensure cleanup."""
        self.close_simulation()

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}({self.simulator_type.value}, initialized={self._is_initialized})"


# Utility functions for working with the interface
def create_default_observation() -> SpacecraftObservation:
    """Create a default observation for testing purposes."""
    return SpacecraftObservation(
        relative_position=np.array([100.0, 0.0, 0.0]),
        relative_velocity=np.array([0.0, 0.0, 0.0]),
        relative_orientation=np.array([0.0, 0.0, 0.0]),
        angular_velocity=np.array([0.0, 0.0, 0.0]),
        distance_to_target=100.0,
        fuel_level=1.0
    )


def create_default_action() -> SpacecraftAction:
    """Create a default action for testing purposes."""
    return SpacecraftAction(
        thrust_command=np.array([0.0, 0.0, 0.0]),
        torque_command=np.array([0.0, 0.0, 0.0])
    )


def validate_observation_array(obs_array: np.ndarray) -> bool:
    """
    Validate that observation array has correct format.

    Args:
        obs_array: Observation array to validate

    Returns:
        bool: True if valid
    """
    expected_length = 21  # Based on SpacecraftObservation.to_array()

    if len(obs_array) != expected_length:
        return False

    if np.any(np.isnan(obs_array)) or np.any(np.isinf(obs_array)):
        return False

    return True


def validate_action_array(action_array: np.ndarray) -> bool:
    """
    Validate that action array has correct format.

    Args:
        action_array: Action array to validate

    Returns:
        bool: True if valid
    """
    expected_length = 6  # 3 thrust + 3 torque

    if len(action_array) != expected_length:
        return False

    if np.any(np.isnan(action_array)) or np.any(np.isinf(action_array)):
        return False

    if np.any(np.abs(action_array) > 1.0):
        return False

    return True
