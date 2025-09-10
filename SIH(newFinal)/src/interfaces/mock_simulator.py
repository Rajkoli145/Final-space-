#!/usr/bin/env python3
"""
Mock Simulator Interface for Testing and Development

This module provides a mock spacecraft simulator that implements the BaseSimulatorInterface.
It's used for testing the AI agent without requiring actual simulation software.

The mock simulator provides:
- Simplified spacecraft physics
- Configurable scenarios
- Deterministic behavior for testing
- Performance benchmarking capabilities
"""

import numpy as np
import time
import math
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

from src.interfaces.base_interface import (
    BaseSimulatorInterface,
    SimulatorType,
    SimulationConfig,
    SpacecraftObservation,
    SpacecraftAction,
    SimulationInfo,
    SpacecraftState
)


@dataclass
class MockScenarioConfig:
    """Configuration for mock simulation scenarios"""
    # Initial conditions
    initial_distance: float = 100.0  # meters
    initial_velocity: float = 0.0    # m/s
    initial_fuel: float = 1.0        # 0.0 to 1.0

    # Target parameters
    target_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    target_velocity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))

    # Physics parameters
    spacecraft_mass: float = 1000.0  # kg
    max_thrust: float = 1000.0       # Newtons
    max_torque: float = 100.0        # Newton-meters
    fuel_consumption_rate: float = 0.001  # per Newton of thrust

    # Environment
    gravity_gradient: float = 0.0    # m/s²/m
    atmospheric_drag: float = 0.0    # drag coefficient
    random_disturbances: float = 0.0 # noise level

    # Success criteria
    docking_distance: float = 1.0    # meters
    docking_velocity: float = 0.5    # m/s
    max_approach_velocity: float = 2.0  # m/s safety limit

    # Simulation limits
    max_episode_steps: int = 10000
    timeout_seconds: float = 1800.0  # 30 minutes


class MockSimulatorInterface(BaseSimulatorInterface):
    """
    Mock spacecraft simulator for testing and development.

    Provides simplified but realistic spacecraft dynamics suitable for
    AI training and testing without requiring complex simulation software.
    """

    def __init__(self, config: SimulationConfig):
        """Initialize mock simulator."""
        super().__init__(config, SimulatorType.MOCK)

        # Scenario configuration
        self.scenario_config = MockScenarioConfig()

        # Current simulation state
        self._spacecraft_position = np.zeros(3)
        self._spacecraft_velocity = np.zeros(3)
        self._spacecraft_orientation = np.zeros(3)  # roll, pitch, yaw
        self._spacecraft_angular_velocity = np.zeros(3)
        self._fuel_level = 1.0
        self._episode_step = 0
        self._episode_start_time = 0.0

        # Target state (usually stationary at origin)
        self._target_position = np.zeros(3)
        self._target_velocity = np.zeros(3)

        # Simulation flags
        self._is_docked = False
        self._is_collision = False
        self._safety_violations = []

        # Physics constants
        self._dt = config.timestep

        self.logger.info("Mock simulator interface created")

    def initialize_simulation(self, scenario_config: Dict[str, Any]) -> bool:
        """Initialize the mock simulation with scenario parameters."""
        try:
            # Update scenario config from provided parameters
            for key, value in scenario_config.items():
                if hasattr(self.scenario_config, key):
                    if key in ['target_position', 'target_velocity'] and isinstance(value, (list, tuple)):
                        setattr(self.scenario_config, key, np.array(value))
                    else:
                        setattr(self.scenario_config, key, value)

            self._is_initialized = True
            self.logger.info("Mock simulation initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize mock simulation: {e}")
            return False

    def reset_simulation(self, **kwargs) -> SpacecraftObservation:
        """Reset simulation to initial conditions."""
        if not self._is_initialized:
            raise RuntimeError("Simulation not initialized. Call initialize_simulation first.")

        # Reset episode counters
        self._episode_step = 0
        self._episode_start_time = time.time()
        self._current_time = 0.0

        # Apply any reset parameters
        initial_distance = kwargs.get('initial_distance', self.scenario_config.initial_distance)
        initial_velocity = kwargs.get('initial_velocity', self.scenario_config.initial_velocity)
        randomize = kwargs.get('randomize', False)

        # Set target position (usually at origin)
        self._target_position = self.scenario_config.target_position.copy()
        self._target_velocity = self.scenario_config.target_velocity.copy()

        # Initialize spacecraft position
        if randomize:
            # Random initial position on sphere around target
            direction = np.random.normal(0, 1, 3)
            direction = direction / np.linalg.norm(direction)
            distance = initial_distance * (0.8 + 0.4 * np.random.random())  # 80-120% of nominal
            self._spacecraft_position = self._target_position + direction * distance

            # Random initial velocity
            velocity_magnitude = initial_velocity * (0.5 + np.random.random())  # 50-150% of nominal
            velocity_direction = np.random.normal(0, 1, 3)
            velocity_direction = velocity_direction / np.linalg.norm(velocity_direction)
            self._spacecraft_velocity = self._target_velocity + velocity_direction * velocity_magnitude
        else:
            # Deterministic initial conditions
            self._spacecraft_position = self._target_position + np.array([initial_distance, 0.0, 0.0])
            self._spacecraft_velocity = self._target_velocity + np.array([initial_velocity, 0.0, 0.0])

        # Reset orientation and angular velocity
        if randomize:
            self._spacecraft_orientation = np.random.uniform(-0.1, 0.1, 3)  # Small random orientation
            self._spacecraft_angular_velocity = np.random.uniform(-0.01, 0.01, 3)
        else:
            self._spacecraft_orientation = np.zeros(3)
            self._spacecraft_angular_velocity = np.zeros(3)

        # Reset other state
        self._fuel_level = kwargs.get('initial_fuel', self.scenario_config.initial_fuel)
        self._is_docked = False
        self._is_collision = False
        self._safety_violations = []
        self._is_running = True

        self.logger.info(f"Simulation reset - Initial distance: {np.linalg.norm(self._spacecraft_position - self._target_position):.2f}m")

        return self._get_current_observation()

    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, SimulationInfo]:
        """Execute one simulation step."""
        if not self._is_running:
            raise RuntimeError("Simulation not running. Call reset_simulation first.")

        step_start_time = time.time()

        # Validate action
        if not self.validate_action(action):
            action = SpacecraftAction(
                thrust_command=np.zeros(3),
                torque_command=np.zeros(3),
                emergency_stop=True
            )

        # Handle emergency stop
        if action.emergency_stop:
            self._is_running = False
            self.logger.warning("Emergency stop activated")

        # Convert normalized commands to physical forces
        thrust_force = action.thrust_command * self.scenario_config.max_thrust  # Newtons
        torque_moment = action.torque_command * self.scenario_config.max_torque  # N⋅m

        # Update physics
        self._update_physics(thrust_force, torque_moment)

        # Update fuel consumption
        fuel_consumed = np.linalg.norm(thrust_force) * self.scenario_config.fuel_consumption_rate * self._dt
        self._fuel_level = max(0.0, self._fuel_level - fuel_consumed)

        # Update simulation time and step count
        self._current_time += self._dt
        self._episode_step += 1

        # Check termination conditions
        done, termination_reason = self._check_termination()

        # Get current observation
        observation = self._get_current_observation()

        # Calculate reward
        info = self._create_simulation_info(termination_reason)
        reward = self.calculate_reward(observation, action, info)

        # Update performance metrics
        step_time = time.time() - step_start_time
        self.update_performance_metrics(step_time, fuel_consumed, len(self._safety_violations))

        if done:
            self._is_running = False
            self.logger.info(f"Episode terminated: {termination_reason}")

        return observation, reward, done, info

    def _update_physics(self, thrust_force: np.ndarray, torque_moment: np.ndarray):
        """Update spacecraft physics with simplified dynamics."""
        # Calculate relative position and distance
        relative_position = self._spacecraft_position - self._target_position
        distance = np.linalg.norm(relative_position)

        # Forces acting on spacecraft
        total_force = thrust_force.copy()

        # Add gravity gradient (simplified tidal forces)
        if distance > 0:
            gravity_force = -self.scenario_config.gravity_gradient * (relative_position / distance)
            total_force += gravity_force

        # Add atmospheric drag (simplified)
        if self.scenario_config.atmospheric_drag > 0:
            velocity_magnitude = np.linalg.norm(self._spacecraft_velocity)
            if velocity_magnitude > 0:
                drag_force = -self.scenario_config.atmospheric_drag * velocity_magnitude * self._spacecraft_velocity
                total_force += drag_force

        # Add random disturbances
        if self.scenario_config.random_disturbances > 0:
            disturbance = np.random.normal(0, self.scenario_config.random_disturbances, 3)
            total_force += disturbance

        # Update linear motion (F = ma)
        acceleration = total_force / self.scenario_config.spacecraft_mass
        self._spacecraft_velocity += acceleration * self._dt
        self._spacecraft_position += self._spacecraft_velocity * self._dt

        # Update angular motion (simplified)
        # Assuming spacecraft has unit moment of inertia for simplicity
        angular_acceleration = torque_moment  # τ = I⋅α, assuming I = 1
        self._spacecraft_angular_velocity += angular_acceleration * self._dt
        self._spacecraft_orientation += self._spacecraft_angular_velocity * self._dt

        # Keep orientation in [-π, π] range
        self._spacecraft_orientation = np.arctan2(
            np.sin(self._spacecraft_orientation),
            np.cos(self._spacecraft_orientation)
        )

    def _get_current_observation(self) -> SpacecraftObservation:
        """Get current observation of spacecraft state."""
        # Calculate relative quantities
        relative_position = self._spacecraft_position - self._target_position
        relative_velocity = self._spacecraft_velocity - self._target_velocity
        distance_to_target = np.linalg.norm(relative_position)

        # Simple relative orientation (assuming target has zero orientation)
        relative_orientation = self._spacecraft_orientation.copy()

        # Simulate communication delay (simple model based on distance)
        # Assume light speed delay plus processing time
        comm_delay = distance_to_target / 299792458.0  # Speed of light
        comm_delay += 0.1  # Processing delay
        if distance_to_target > 1000000:  # > 1000 km, add deep space delay
            comm_delay += 240.0  # 4 minutes to Mars (simplified)

        # Simulate sensor health (degradation over time and with radiation)
        sensor_health = {
            'position': max(0.7, 1.0 - self._current_time * 0.00001),
            'velocity': max(0.7, 1.0 - self._current_time * 0.00001),
            'orientation': max(0.7, 1.0 - self._current_time * 0.00001),
            'fuel': max(0.8, 1.0 - self._current_time * 0.000005)
        }

        # Add sensor noise based on health
        position_noise = (1.0 - sensor_health['position']) * 0.1
        velocity_noise = (1.0 - sensor_health['velocity']) * 0.01
        orientation_noise = (1.0 - sensor_health['orientation']) * 0.01

        noisy_relative_position = relative_position + np.random.normal(0, position_noise, 3)
        noisy_relative_velocity = relative_velocity + np.random.normal(0, velocity_noise, 3)
        noisy_relative_orientation = relative_orientation + np.random.normal(0, orientation_noise, 3)

        return SpacecraftObservation(
            relative_position=noisy_relative_position,
            relative_velocity=noisy_relative_velocity,
            relative_orientation=noisy_relative_orientation,
            angular_velocity=self._spacecraft_angular_velocity,
            distance_to_target=distance_to_target,
            fuel_level=self._fuel_level,
            communication_delay=comm_delay,
            sensor_health=sensor_health,
            radiation_level=min(1.0, distance_to_target / 1000000.0),  # Higher far from Earth
            debris_density=max(0.0, 1.0 - distance_to_target / 100000.0),  # Higher near Earth
            timestamp=self._current_time
        )

    def _check_termination(self) -> Tuple[bool, str]:
        """Check if episode should terminate."""
        relative_position = self._spacecraft_position - self._target_position
        distance = np.linalg.norm(relative_position)
        velocity_magnitude = np.linalg.norm(self._spacecraft_velocity - self._target_velocity)

        # Reset safety violations for this step
        self._safety_violations = []

        # Check for successful docking
        if (distance <= self.scenario_config.docking_distance and
            velocity_magnitude <= self.scenario_config.docking_velocity):
            self._is_docked = True
            return True, "successful_docking"

        # Check for collision (too close with high velocity)
        if distance < 0.5:  # Very close
            if velocity_magnitude > self.scenario_config.docking_velocity:
                self._is_collision = True
                return True, "collision"

        # Check safety violations
        if velocity_magnitude > self.scenario_config.max_approach_velocity and distance < 10.0:
            self._safety_violations.append("excessive_approach_velocity")

        # Check fuel depletion
        if self._fuel_level <= 0.0:
            return True, "fuel_depleted"

        # Check time limits
        if self._episode_step >= self.scenario_config.max_episode_steps:
            return True, "max_steps_reached"

        if self._current_time >= self.scenario_config.timeout_seconds:
            return True, "timeout"

        # Check if spacecraft has drifted too far
        if distance > 10000.0:  # 10 km
            return True, "drifted_too_far"

        return False, ""

    def _create_simulation_info(self, termination_reason: str) -> SimulationInfo:
        """Create simulation info object."""
        # Determine spacecraft state
        distance = np.linalg.norm(self._spacecraft_position - self._target_position)

        if self._is_docked:
            state = SpacecraftState.DOCKED
        elif self._is_collision:
            state = SpacecraftState.FAILED
        elif distance < 50.0:
            state = SpacecraftState.DOCKING
        elif distance < 500.0:
            state = SpacecraftState.APPROACHING
        else:
            state = SpacecraftState.INITIALIZED

        # Calculate performance metrics
        initial_fuel = self.scenario_config.initial_fuel
        fuel_consumed = initial_fuel - self._fuel_level

        performance_metrics = {
            'distance_to_target': distance,
            'velocity_magnitude': np.linalg.norm(self._spacecraft_velocity - self._target_velocity),
            'fuel_efficiency': fuel_consumed / max(1.0, self._current_time),  # fuel per second
            'episode_length': self._episode_step,
            'simulation_time': self._current_time
        }

        return SimulationInfo(
            simulation_time=self._current_time,
            spacecraft_state=state,
            is_docked=self._is_docked,
            is_collision=self._is_collision,
            fuel_consumed=fuel_consumed,
            safety_violations=self._safety_violations.copy(),
            performance_metrics=performance_metrics,
            debug_info={
                'termination_reason': termination_reason,
                'spacecraft_position': self._spacecraft_position.copy(),
                'spacecraft_velocity': self._spacecraft_velocity.copy(),
                'target_position': self._target_position.copy(),
                'episode_step': self._episode_step
            }
        )

    def close_simulation(self) -> None:
        """Clean up simulation resources."""
        self._is_running = False
        self._is_initialized = False
        self.logger.info("Mock simulation closed")

    def get_observation_space_info(self) -> Dict[str, Any]:
        """Get observation space information."""
        return {
            'type': 'Box',
            'shape': (21,),  # Based on SpacecraftObservation.to_array()
            'dtype': 'float32',
            'low': np.array([
                -10000.0, -10000.0, -10000.0,  # position
                -100.0, -100.0, -100.0,        # velocity
                -np.pi, -np.pi, -np.pi,         # orientation
                -10.0, -10.0, -10.0,            # angular velocity
                0.0,                            # distance
                0.0,                            # fuel
                0.0,                            # comm delay
                0.0, 0.0, 0.0, 0.0,            # sensor health
                0.0,                            # radiation
                0.0                             # debris
            ]),
            'high': np.array([
                10000.0, 10000.0, 10000.0,     # position
                100.0, 100.0, 100.0,           # velocity
                np.pi, np.pi, np.pi,            # orientation
                10.0, 10.0, 10.0,               # angular velocity
                10000.0,                        # distance
                1.0,                            # fuel
                1440.0,                         # comm delay (24 minutes)
                1.0, 1.0, 1.0, 1.0,            # sensor health
                1.0,                            # radiation
                1.0                             # debris
            ])
        }

    def get_action_space_info(self) -> Dict[str, Any]:
        """Get action space information."""
        return {
            'type': 'Box',
            'shape': (6,),  # 3 thrust + 3 torque
            'dtype': 'float32',
            'low': np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]),
            'high': np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        }

    def set_scenario_config(self, **kwargs):
        """Update scenario configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self.scenario_config, key):
                setattr(self.scenario_config, key, value)
                self.logger.info(f"Updated scenario config: {key} = {value}")
            else:
                self.logger.warning(f"Unknown scenario config parameter: {key}")

    def get_scenario_config(self) -> Dict[str, Any]:
        """Get current scenario configuration."""
        config = {}
        for field in self.scenario_config.__dataclass_fields__:
            value = getattr(self.scenario_config, field)
            if isinstance(value, np.ndarray):
                value = value.tolist()
            config[field] = value
        return config

    def render(self, mode: str = 'text') -> Optional[str]:
        """Render current simulation state."""
        if mode == 'text':
            relative_pos = self._spacecraft_position - self._target_position
            distance = np.linalg.norm(relative_pos)
            velocity = np.linalg.norm(self._spacecraft_velocity - self._target_velocity)

            status = f"""
Mock Spacecraft Simulator - Step {self._episode_step}
Time: {self._current_time:.1f}s
Distance to target: {distance:.2f}m
Velocity: {velocity:.3f}m/s
Fuel level: {self._fuel_level:.3f}
Position: [{relative_pos[0]:.1f}, {relative_pos[1]:.1f}, {relative_pos[2]:.1f}]
Docked: {self._is_docked}, Collision: {self._is_collision}
Safety violations: {len(self._safety_violations)}
"""
            return status

        return None
