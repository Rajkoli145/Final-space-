#!/usr/bin/env python3
"""
Gymnasium Environment for Autonomous Spacecraft Docking

This module provides a Gymnasium-compatible environment wrapper for spacecraft docking
that works with any simulator implementing the BaseSimulatorInterface.

The environment handles:
- Standardized observation and action spaces
- Episode management and termination
- Reward calculation and shaping
- Integration with different simulators
- Training and evaluation modes
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import time
from pathlib import Path

from src.interfaces.base_interface import (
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
from src.interfaces.mock_simulator import MockSimulatorInterface


class SpacecraftDockingEnv(gym.Env):
    """
    Gymnasium environment for autonomous spacecraft docking.

    This environment provides a standardized interface for training RL agents
    on spacecraft docking tasks using various simulators (Basilisk, Orbiter, Mock).

    Observation Space:
        Box(21,) containing:
        - Relative position (3D): [x, y, z] in meters
        - Relative velocity (3D): [vx, vy, vz] in m/s
        - Relative orientation (3D): [roll, pitch, yaw] in radians
        - Angular velocity (3D): [wx, wy, wz] in rad/s
        - Distance to target (1D): scalar in meters
        - Fuel level (1D): 0.0 to 1.0
        - Communication delay (1D): seconds to Earth
        - Sensor health (4D): 0.0 to 1.0 for each sensor
        - Radiation level (1D): 0.0 to 1.0
        - Debris density (1D): 0.0 to 1.0

    Action Space:
        Box(6,) containing:
        - Thrust commands (3D): [thrust_x, thrust_y, thrust_z] normalized -1 to +1
        - Torque commands (3D): [torque_roll, torque_pitch, torque_yaw] normalized -1 to +1
    """

    metadata = {
        'render_modes': ['human', 'rgb_array', 'text'],
        'render_fps': 30,
        'simulator_types': ['basilisk', 'orbiter', 'mock', 'custom']
    }

    def __init__(
        self,
        simulator_type: str = 'mock',
        simulator_config: Optional[Dict[str, Any]] = None,
        scenario_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 10000,
        normalize_observations: bool = True,
        normalize_actions: bool = True
    ):
        """
        Initialize the spacecraft docking environment.

        Args:
            simulator_type: Type of simulator ('mock', 'basilisk', 'orbiter', 'custom')
            simulator_config: Configuration for the simulator
            scenario_config: Configuration for docking scenarios
            reward_config: Configuration for reward function
            render_mode: Rendering mode ('human', 'rgb_array', 'text', None)
            max_episode_steps: Maximum steps per episode
            normalize_observations: Whether to normalize observations
            normalize_actions: Whether to normalize actions
        """
        super().__init__()

        # Store configuration
        self.simulator_type = simulator_type.lower()
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.normalize_observations = normalize_observations
        self.normalize_actions = normalize_actions

        # Initialize default configurations
        self.simulator_config = self._get_default_simulator_config()
        if simulator_config:
            self.simulator_config.update(simulator_config)

        self.scenario_config = self._get_default_scenario_config()
        if scenario_config:
            self.scenario_config.update(scenario_config)

        self.reward_config = self._get_default_reward_config()
        if reward_config:
            self.reward_config.update(reward_config)

        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.{self.simulator_type}")
        self.logger.setLevel(logging.INFO)

        # Initialize simulator interface
        self.simulator = self._create_simulator_interface()

        # Define observation and action spaces
        self._setup_spaces()

        # Episode tracking
        self._episode_count = 0
        self._total_steps = 0
        self._episode_steps = 0
        self._episode_start_time = 0.0
        self._last_observation = None
        self._episode_rewards = []

        # Performance metrics
        self._performance_history = {
            'success_rate': [],
            'average_reward': [],
            'average_episode_length': [],
            'fuel_efficiency': []
        }

        self.logger.info(f"SpacecraftDockingEnv initialized with {self.simulator_type} simulator")

    def _get_default_simulator_config(self) -> Dict[str, Any]:
        """Get default simulator configuration."""
        return {
            'timestep': 0.05,           # 50ms physics timestep
            'control_frequency': 20.0,  # 20 Hz control
            'max_simulation_time': 1800.0,  # 30 minutes max
            'real_time_factor': 0.0,    # Run as fast as possible
            'enable_visualization': False,
            'log_level': 'INFO'
        }

    def _get_default_scenario_config(self) -> Dict[str, Any]:
        """Get default scenario configuration."""
        return {
            'initial_distance': 100.0,      # Start 100m from target
            'initial_velocity': 0.0,        # Start stationary
            'initial_fuel': 1.0,            # Start with full fuel
            'target_position': [0.0, 0.0, 0.0],
            'target_velocity': [0.0, 0.0, 0.0],
            'randomize_initial_conditions': False,
            'communication_delay_enabled': False,
            'equipment_failure_rate': 0.0,
            'sensor_noise_level': 0.0
        }

    def _get_default_reward_config(self) -> Dict[str, Any]:
        """Get default reward function configuration."""
        return {
            'success_bonus': 1000.0,
            'collision_penalty': -1000.0,
            'distance_reward_weight': 10.0,
            'velocity_reward_weight': 5.0,
            'fuel_efficiency_weight': 50.0,
            'safety_violation_penalty': -100.0,
            'time_penalty_weight': -0.1,
            'orientation_reward_weight': 2.0,
            'progress_reward_weight': 20.0
        }

    def _create_simulator_interface(self) -> BaseSimulatorInterface:
        """Create the appropriate simulator interface."""
        # Create simulation configuration
        sim_config = SimulationConfig(
            timestep=self.simulator_config['timestep'],
            control_frequency=self.simulator_config['control_frequency'],
            max_simulation_time=self.simulator_config['max_simulation_time'],
            real_time_factor=self.simulator_config['real_time_factor'],
            enable_visualization=self.simulator_config['enable_visualization'],
            log_level=self.simulator_config['log_level']
        )

        # Create simulator based on type
        if self.simulator_type == 'mock':
            simulator = MockSimulatorInterface(sim_config)
        elif self.simulator_type == 'basilisk':
            # Import and create Basilisk interface when implemented
            raise NotImplementedError("Basilisk interface not yet implemented")
        elif self.simulator_type == 'orbiter':
            # Import and create Orbiter interface when implemented
            raise NotImplementedError("Orbiter interface not yet implemented")
        elif self.simulator_type == 'custom':
            raise NotImplementedError("Custom simulator interface not specified")
        else:
            raise ValueError(f"Unknown simulator type: {self.simulator_type}")

        # Initialize the simulator
        if not simulator.initialize_simulation(self.scenario_config):
            raise RuntimeError(f"Failed to initialize {self.simulator_type} simulator")

        return simulator

    def _setup_spaces(self):
        """Setup observation and action spaces."""
        # Get space info from simulator
        obs_info = self.simulator.get_observation_space_info()
        action_info = self.simulator.get_action_space_info()

        # Create observation space
        if self.normalize_observations:
            # Normalized observation space [-1, 1]
            obs_low = np.full(obs_info['shape'], -1.0, dtype=np.float32)
            obs_high = np.full(obs_info['shape'], 1.0, dtype=np.float32)
        else:
            # Use simulator's native bounds
            obs_low = obs_info['low'].astype(np.float32)
            obs_high = obs_info['high'].astype(np.float32)

        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            shape=obs_info['shape'],
            dtype=np.float32
        )

        # Create action space
        if self.normalize_actions:
            # Normalized action space [-1, 1]
            action_low = np.full(action_info['shape'], -1.0, dtype=np.float32)
            action_high = np.full(action_info['shape'], 1.0, dtype=np.float32)
        else:
            # Use simulator's native bounds
            action_low = action_info['low'].astype(np.float32)
            action_high = action_info['high'].astype(np.float32)

        self.action_space = spaces.Box(
            low=action_low,
            high=action_high,
            shape=action_info['shape'],
            dtype=np.float32
        )

        # Store normalization bounds for later use
        self._obs_bounds = (obs_info['low'], obs_info['high'])
        self._action_bounds = (action_info['low'], action_info['high'])

    def _normalize_observation(self, obs_array: np.ndarray) -> np.ndarray:
        """Normalize observation to [-1, 1] range."""
        if not self.normalize_observations:
            return obs_array

        obs_low, obs_high = self._obs_bounds

        # Avoid division by zero
        range_vals = obs_high - obs_low
        range_vals = np.where(range_vals == 0, 1.0, range_vals)

        # Normalize to [0, 1] then to [-1, 1]
        normalized = (obs_array - obs_low) / range_vals
        normalized = 2.0 * normalized - 1.0

        return np.clip(normalized, -1.0, 1.0)

    def _denormalize_action(self, action_array: np.ndarray) -> np.ndarray:
        """Denormalize action from [-1, 1] to simulator range."""
        if not self.normalize_actions:
            return action_array

        action_low, action_high = self._action_bounds

        # Convert from [-1, 1] to [0, 1] then to simulator range
        normalized = (action_array + 1.0) / 2.0
        denormalized = action_low + normalized * (action_high - action_low)

        return denormalized

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        # Set random seed
        if seed is not None:
            np.random.seed(seed)

        # Reset episode tracking
        self._episode_steps = 0
        self._episode_start_time = time.time()
        self._episode_count += 1

        # Prepare reset options
        reset_options = {}
        if options:
            reset_options.update(options)

        # Add scenario-specific reset options
        if 'randomize' not in reset_options:
            reset_options['randomize'] = self.scenario_config.get('randomize_initial_conditions', False)

        # Reset simulator
        try:
            observation = self.simulator.reset_simulation(**reset_options)
            obs_array = observation.to_array()

            # Normalize observation if required
            normalized_obs = self._normalize_observation(obs_array)
            self._last_observation = normalized_obs

            # Create info dict
            info = {
                'episode_count': self._episode_count,
                'simulator_type': self.simulator_type,
                'scenario_config': self.scenario_config.copy(),
                'initial_distance': observation.distance_to_target,
                'initial_fuel': observation.fuel_level
            }

            self.logger.info(f"Episode {self._episode_count} started - Distance: {observation.distance_to_target:.2f}m")

            return normalized_obs, info

        except Exception as e:
            self.logger.error(f"Failed to reset environment: {e}")
            raise

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one environment step."""
        # Validate action
        if not validate_action_array(action):
            self.logger.warning("Invalid action received, using zero action")
            action = np.zeros_like(action)

        # Denormalize action if needed
        denormalized_action = self._denormalize_action(action)

        # Create SpacecraftAction object
        spacecraft_action = SpacecraftAction.from_array(denormalized_action)

        # Execute simulation step
        try:
            observation, simulator_reward, done, sim_info = self.simulator.step_simulation(spacecraft_action)

            # Convert observation to array and normalize
            obs_array = observation.to_array()
            normalized_obs = self._normalize_observation(obs_array)

            # Calculate custom reward
            reward = self._calculate_reward(observation, spacecraft_action, sim_info, simulator_reward)

            # Update episode tracking
            self._episode_steps += 1
            self._total_steps += 1
            self._episode_rewards.append(reward)

            # Check for episode termination
            truncated = self._episode_steps >= self.max_episode_steps
            terminated = done or truncated

            # Create info dict
            info = self._create_info_dict(observation, sim_info, reward, terminated, truncated)

            # Log episode completion
            if terminated:
                episode_time = time.time() - self._episode_start_time
                total_reward = sum(self._episode_rewards)

                self.logger.info(
                    f"Episode {self._episode_count} completed - "
                    f"Steps: {self._episode_steps}, "
                    f"Reward: {total_reward:.1f}, "
                    f"Time: {episode_time:.1f}s, "
                    f"Success: {sim_info.is_docked}"
                )

                # Update performance history
                self._update_performance_history(sim_info, total_reward)

                # Clear episode rewards for next episode
                self._episode_rewards = []

            self._last_observation = normalized_obs
            return normalized_obs, reward, terminated, truncated, info

        except Exception as e:
            self.logger.error(f"Step execution failed: {e}")
            # Return safe fallback values
            fallback_obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
            return fallback_obs, -1000.0, True, False, {'error': str(e)}

    def _calculate_reward(
        self,
        observation: SpacecraftObservation,
        action: SpacecraftAction,
        sim_info: SimulationInfo,
        simulator_reward: float
    ) -> float:
        """Calculate reward based on current state and configuration."""
        reward = 0.0

        # Success/failure rewards
        if sim_info.is_docked:
            reward += self.reward_config['success_bonus']
        elif sim_info.is_collision:
            reward += self.reward_config['collision_penalty']

        # Distance-based reward (encourage getting closer)
        distance_reward = -observation.distance_to_target * self.reward_config['distance_reward_weight'] / 100.0
        reward += distance_reward

        # Velocity-based reward (penalize high velocity when close)
        velocity_magnitude = np.linalg.norm(observation.relative_velocity)
        if observation.distance_to_target < 10.0:
            # Close to target - penalize high velocity
            velocity_penalty = -velocity_magnitude * self.reward_config['velocity_reward_weight']
        else:
            # Far from target - small penalty for excessive velocity
            velocity_penalty = -max(0, velocity_magnitude - 2.0) * self.reward_config['velocity_reward_weight'] * 0.1
        reward += velocity_penalty

        # Fuel efficiency reward
        thrust_magnitude = np.linalg.norm(action.thrust_command)
        fuel_penalty = -thrust_magnitude * self.reward_config['fuel_efficiency_weight'] / 1000.0
        reward += fuel_penalty

        # Safety violation penalty
        if sim_info.safety_violations:
            violation_penalty = len(sim_info.safety_violations) * self.reward_config['safety_violation_penalty']
            reward += violation_penalty

        # Time penalty (encourage faster completion)
        time_penalty = self.reward_config['time_penalty_weight']
        reward += time_penalty

        # Orientation reward (encourage proper alignment)
        orientation_magnitude = np.linalg.norm(observation.relative_orientation)
        orientation_reward = -orientation_magnitude * self.reward_config['orientation_reward_weight']
        reward += orientation_reward

        # Progress reward (reward for getting closer over time)
        if self._last_observation is not None:
            # Get previous distance from normalized observation
            # This is simplified - in practice you'd store the actual previous distance
            progress_reward = 0.0  # Placeholder for progress calculation
            reward += progress_reward

        return float(reward)

    def _create_info_dict(
        self,
        observation: SpacecraftObservation,
        sim_info: SimulationInfo,
        reward: float,
        terminated: bool,
        truncated: bool
    ) -> Dict[str, Any]:
        """Create info dictionary for step return."""
        return {
            'episode_steps': self._episode_steps,
            'total_steps': self._total_steps,
            'simulation_time': sim_info.simulation_time,
            'spacecraft_state': sim_info.spacecraft_state.value,
            'is_docked': sim_info.is_docked,
            'is_collision': sim_info.is_collision,
            'distance_to_target': observation.distance_to_target,
            'velocity_magnitude': np.linalg.norm(observation.relative_velocity),
            'fuel_level': observation.fuel_level,
            'fuel_consumed': sim_info.fuel_consumed,
            'safety_violations': sim_info.safety_violations,
            'communication_delay': observation.communication_delay,
            'sensor_health': observation.sensor_health,
            'reward_components': {
                'total_reward': reward,
                'episode_reward': sum(self._episode_rewards)
            },
            'performance_metrics': sim_info.performance_metrics,
            'terminated': terminated,
            'truncated': truncated
        }

    def _update_performance_history(self, sim_info: SimulationInfo, total_reward: float):
        """Update performance tracking history."""
        # Success rate (rolling window of last 100 episodes)
        window_size = 100
        if len(self._performance_history['success_rate']) >= window_size:
            self._performance_history['success_rate'].pop(0)
        self._performance_history['success_rate'].append(1.0 if sim_info.is_docked else 0.0)

        # Average reward
        if len(self._performance_history['average_reward']) >= window_size:
            self._performance_history['average_reward'].pop(0)
        self._performance_history['average_reward'].append(total_reward)

        # Episode length
        if len(self._performance_history['average_episode_length']) >= window_size:
            self._performance_history['average_episode_length'].pop(0)
        self._performance_history['average_episode_length'].append(self._episode_steps)

        # Fuel efficiency
        if len(self._performance_history['fuel_efficiency']) >= window_size:
            self._performance_history['fuel_efficiency'].pop(0)
        fuel_efficiency = sim_info.fuel_consumed / max(1.0, sim_info.simulation_time)
        self._performance_history['fuel_efficiency'].append(fuel_efficiency)

    def render(self):
        """Render the environment."""
        if self.render_mode == 'text' or self.render_mode == 'human':
            if hasattr(self.simulator, 'render'):
                return self.simulator.render('text')
            else:
                return f"Rendering not supported for {self.simulator_type} simulator"
        elif self.render_mode == 'rgb_array':
            # TODO: Implement visual rendering
            return np.zeros((400, 400, 3), dtype=np.uint8)

        return None

    def close(self):
        """Close the environment."""
        if self.simulator:
            self.simulator.close_simulation()
        self.logger.info("Environment closed")

    def get_performance_metrics(self) -> Dict[str, float]:
        """Get current performance metrics."""
        metrics = {}

        if self._performance_history['success_rate']:
            metrics['success_rate'] = np.mean(self._performance_history['success_rate'])

        if self._performance_history['average_reward']:
            metrics['average_reward'] = np.mean(self._performance_history['average_reward'])

        if self._performance_history['average_episode_length']:
            metrics['average_episode_length'] = np.mean(self._performance_history['average_episode_length'])

        if self._performance_history['fuel_efficiency']:
            metrics['average_fuel_efficiency'] = np.mean(self._performance_history['fuel_efficiency'])

        metrics['total_episodes'] = self._episode_count
        metrics['total_steps'] = self._total_steps

        return metrics

    def seed(self, seed: Optional[int] = None) -> List[int]:
        """Seed the environment's random number generator."""
        if seed is not None:
            np.random.seed(seed)
        return [seed] if seed is not None else []

    def configure_scenario(self, **kwargs):
        """Configure scenario parameters."""
        self.scenario_config.update(kwargs)
        if hasattr(self.simulator, 'set_scenario_config'):
            self.simulator.set_scenario_config(**kwargs)

    def configure_rewards(self, **kwargs):
        """Configure reward function parameters."""
        self.reward_config.update(kwargs)

    def get_config(self) -> Dict[str, Any]:
        """Get current environment configuration."""
        return {
            'simulator_type': self.simulator_type,
            'simulator_config': self.simulator_config,
            'scenario_config': self.scenario_config,
            'reward_config': self.reward_config,
            'max_episode_steps': self.max_episode_steps,
            'normalize_observations': self.normalize_observations,
            'normalize_actions': self.normalize_actions
        }


# Utility function to create environment
def create_spacecraft_env(
    simulator_type: str = 'mock',
    difficulty: str = 'basic',
    **kwargs
) -> SpacecraftDockingEnv:
    """
    Create a spacecraft docking environment with predefined configurations.

    Args:
        simulator_type: Type of simulator to use
        difficulty: Difficulty level ('basic', 'intermediate', 'advanced', 'deep_space')
        **kwargs: Additional configuration parameters

    Returns:
        SpacecraftDockingEnv: Configured environment
    """
    # Define difficulty presets
    difficulty_configs = {
        'basic': {
            'scenario_config': {
                'initial_distance': 50.0,
                'initial_velocity': 0.0,
                'randomize_initial_conditions': False,
                'communication_delay_enabled': False,
                'equipment_failure_rate': 0.0,
                'sensor_noise_level': 0.0
            },
            'max_episode_steps': 5000
        },
        'intermediate': {
            'scenario_config': {
                'initial_distance': 100.0,
                'initial_velocity': 1.0,
                'randomize_initial_conditions': True,
                'communication_delay_enabled': False,
                'equipment_failure_rate': 0.001,
                'sensor_noise_level': 0.02
            },
            'max_episode_steps': 8000
        },
        'advanced': {
            'scenario_config': {
                'initial_distance': 200.0,
                'initial_velocity': 2.0,
                'randomize_initial_conditions': True,
                'communication_delay_enabled': True,
                'equipment_failure_rate': 0.005,
                'sensor_noise_level': 0.05
            },
            'max_episode_steps': 12000
        },
        'deep_space': {
            'scenario_config': {
                'initial_distance': 500.0,
                'initial_velocity': 5.0,
                'randomize_initial_conditions': True,
                'communication_delay_enabled': True,
                'equipment_failure_rate': 0.01,
                'sensor_noise_level': 0.1
            },
            'max_episode_steps': 20000
        }
    }

    # Get difficulty configuration
    config = difficulty_configs.get(difficulty, difficulty_configs['basic'])

    # Merge with user-provided kwargs
    for key, value in kwargs.items():
        if key in config:
            if isinstance(config[key], dict) and isinstance(value, dict):
                config[key].update(value)
            else:
                config[key] = value
        else:
            config[key] = value

    return SpacecraftDockingEnv(simulator_type=simulator_type, **config)


# Register environment with Gymnasium
try:
    from gymnasium.envs.registration import register

    register(
        id='SpacecraftDocking-v0',
        entry_point='src.environments.spacecraft_docking_env:SpacecraftDockingEnv',
        max_episode_steps=10000,
        kwargs={'simulator_type': 'mock'}
    )

except ImportError:
    pass  # Gymnasium not available for registration
