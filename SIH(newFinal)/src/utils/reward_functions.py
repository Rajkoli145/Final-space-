#!/usr/bin/env python3
"""
Deep Space Reward Functions for Autonomous Spacecraft Docking

This module implements sophisticated reward functions specifically designed for
deep space spacecraft docking scenarios where communication delays, fuel efficiency,
and autonomous operation are critical factors.

The reward system balances multiple objectives:
- Fuel efficiency (critical for deep space missions)
- Safety and collision avoidance
- Time efficiency (mission timeline constraints)
- Communication delay awareness
- Robustness to uncertainties
"""

import numpy as np
import math
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass
import logging


@dataclass
class RewardWeights:
    """Configuration for reward function weights."""
    fuel_efficiency: float = 0.3
    safety_margin: float = 0.4
    time_efficiency: float = 0.2
    communication_delay_penalty: float = 0.1
    success_bonus: float = 1000.0
    collision_penalty: float = -1000.0
    fuel_depletion_penalty: float = -500.0


class DeepSpaceRewardCalculator:
    """
    Advanced reward calculator for deep space spacecraft docking.

    This class implements multi-objective optimization specifically designed
    for autonomous spacecraft operations in deep space environments where
    Earth-based control is impossible due to communication delays.
    """

    def __init__(self,
                 fuel_weight: float = 0.3,
                 safety_weight: float = 0.4,
                 time_weight: float = 0.2,
                 comm_delay_penalty: float = 0.1,
                 max_distance: float = 1000.0,
                 safe_distance: float = 10.0,
                 docking_tolerance: float = 0.5,
                 max_fuel: float = 1000.0):
        """
        Initialize the deep space reward calculator.

        Args:
            fuel_weight: Weight for fuel efficiency component
            safety_weight: Weight for safety/collision avoidance
            time_weight: Weight for time efficiency
            comm_delay_penalty: Penalty for communication delay scenarios
            max_distance: Maximum operational distance (meters)
            safe_distance: Safe approach distance (meters)
            docking_tolerance: Successful docking tolerance (meters)
            max_fuel: Maximum fuel capacity (kg)
        """
        self.weights = RewardWeights(
            fuel_efficiency=fuel_weight,
            safety_margin=safety_weight,
            time_efficiency=time_weight,
            communication_delay_penalty=comm_delay_penalty
        )

        # Environment parameters
        self.max_distance = max_distance
        self.safe_distance = safe_distance
        self.docking_tolerance = docking_tolerance
        self.max_fuel = max_fuel

        # Tracking variables
        self.previous_distance = None
        self.initial_fuel = None
        self.episode_start_time = None
        self.total_thrust_applied = 0.0

        self.logger = logging.getLogger(__name__)

    def reset_episode(self, initial_state: Dict[str, Any]):
        """Reset tracking variables for new episode."""
        self.previous_distance = self._calculate_distance(initial_state)
        self.initial_fuel = initial_state.get('fuel_remaining', self.max_fuel)
        self.episode_start_time = initial_state.get('time', 0.0)
        self.total_thrust_applied = 0.0

    def calculate_reward(self,
                        state: Dict[str, Any],
                        action: np.ndarray,
                        next_state: Dict[str, Any],
                        done: bool,
                        info: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        Calculate comprehensive reward for deep space docking.

        Args:
            state: Current state dictionary
            action: Action taken (thrust/torque commands)
            next_state: Resulting state after action
            done: Episode termination flag
            info: Additional information dictionary

        Returns:
            Tuple of (total_reward, reward_components)
        """

        # Initialize reward components
        components = {}

        # 1. Distance Progress Reward
        distance_reward = self._calculate_distance_reward(state, next_state)
        components['distance_progress'] = distance_reward

        # 2. Fuel Efficiency Reward
        fuel_reward = self._calculate_fuel_reward(action, next_state)
        components['fuel_efficiency'] = fuel_reward

        # 3. Safety Reward (collision avoidance)
        safety_reward = self._calculate_safety_reward(next_state, action)
        components['safety'] = safety_reward

        # 4. Orientation Alignment Reward
        alignment_reward = self._calculate_alignment_reward(next_state)
        components['alignment'] = alignment_reward

        # 5. Velocity Control Reward
        velocity_reward = self._calculate_velocity_reward(next_state)
        components['velocity_control'] = velocity_reward

        # 6. Time Efficiency Reward
        time_reward = self._calculate_time_reward(next_state)
        components['time_efficiency'] = time_reward

        # 7. Communication Delay Awareness
        comm_delay_reward = self._calculate_communication_delay_reward(next_state, action)
        components['communication_delay'] = comm_delay_reward

        # 8. Terminal Rewards (success/failure)
        terminal_reward = self._calculate_terminal_reward(next_state, done, info)
        components['terminal'] = terminal_reward

        # 9. Robustness Bonus (handling uncertainties)
        robustness_reward = self._calculate_robustness_reward(next_state, action)
        components['robustness'] = robustness_reward

        # Combine weighted rewards
        total_reward = (
            distance_reward +
            self.weights.fuel_efficiency * fuel_reward +
            self.weights.safety_margin * safety_reward +
            alignment_reward * 0.1 +  # smaller weight for alignment
            velocity_reward * 0.1 +   # smaller weight for velocity
            self.weights.time_efficiency * time_reward +
            self.weights.communication_delay_penalty * comm_delay_reward +
            terminal_reward +
            robustness_reward * 0.05  # small bonus for robustness
        )

        components['total'] = total_reward

        return total_reward, components

    def _calculate_distance(self, state: Dict[str, Any]) -> float:
        """Calculate Euclidean distance to target."""
        position = state.get('relative_position', np.zeros(3))
        return np.linalg.norm(position)

    def _calculate_distance_reward(self, state: Dict[str, Any], next_state: Dict[str, Any]) -> float:
        """Reward for getting closer to the target."""
        current_distance = self._calculate_distance(state)
        next_distance = self._calculate_distance(next_state)

        if self.previous_distance is None:
            self.previous_distance = current_distance

        # Progress reward (positive for getting closer)
        progress = self.previous_distance - next_distance

        # Scale by distance (more reward when closer)
        distance_scale = 1.0 / (1.0 + next_distance / 10.0)

        # Update tracking
        self.previous_distance = next_distance

        return progress * distance_scale * 10.0

    def _calculate_fuel_reward(self, action: np.ndarray, state: Dict[str, Any]) -> float:
        """Reward fuel efficiency - critical for deep space missions."""

        # Calculate thrust magnitude (fuel consumption proxy)
        thrust_magnitude = np.linalg.norm(action[:3]) if len(action) >= 3 else 0.0
        self.total_thrust_applied += thrust_magnitude

        # Current fuel level
        fuel_remaining = state.get('fuel_remaining', self.max_fuel)
        fuel_used = self.max_fuel - fuel_remaining

        # Fuel efficiency reward (negative for high fuel consumption)
        fuel_efficiency = -thrust_magnitude * 0.1

        # Bonus for fuel conservation when close to target
        distance = self._calculate_distance(state)
        if distance < self.safe_distance:
            fuel_efficiency *= 2.0  # Double penalty when close (precision required)

        return fuel_efficiency

    def _calculate_safety_reward(self, state: Dict[str, Any], action: np.ndarray) -> float:
        """Safety reward focusing on collision avoidance."""

        distance = self._calculate_distance(state)
        velocity = state.get('relative_velocity', np.zeros(3))
        velocity_magnitude = np.linalg.norm(velocity)

        # Safe distance reward
        if distance < 2.0:  # Very close - high collision risk
            safety_reward = -100.0
        elif distance < 5.0:  # Close - moderate risk
            safety_reward = -10.0 * (5.0 - distance)
        elif distance < self.safe_distance:  # Approaching - controlled risk
            safety_reward = -1.0 * (self.safe_distance - distance)
        else:
            safety_reward = 0.0

        # Velocity safety (penalize high speed when close)
        if distance < self.safe_distance and velocity_magnitude > 1.0:
            safety_reward -= velocity_magnitude * 5.0

        # Approach angle safety (penalize head-on approaches)
        if distance < self.safe_distance:
            position = state.get('relative_position', np.zeros(3))
            if np.linalg.norm(position) > 0:
                position_unit = position / np.linalg.norm(position)
                velocity_unit = velocity / (velocity_magnitude + 1e-6)

                # Dot product indicates approach angle
                approach_angle = np.dot(position_unit, velocity_unit)
                if approach_angle > 0.5:  # Direct approach
                    safety_reward -= approach_angle * 20.0

        return safety_reward

    def _calculate_alignment_reward(self, state: Dict[str, Any]) -> float:
        """Reward for proper orientation alignment with docking port."""

        orientation = state.get('relative_orientation', np.zeros(3))
        angular_velocity = state.get('angular_velocity', np.zeros(3))

        # Target orientation is typically zero (aligned)
        orientation_error = np.linalg.norm(orientation)
        angular_velocity_magnitude = np.linalg.norm(angular_velocity)

        # Reward for small orientation errors
        alignment_reward = -orientation_error * 2.0

        # Penalize high angular velocity (instability)
        alignment_reward -= angular_velocity_magnitude * 1.0

        # Bonus for good alignment when close
        distance = self._calculate_distance(state)
        if distance < self.safe_distance and orientation_error < 0.1:
            alignment_reward += 5.0

        return alignment_reward

    def _calculate_velocity_reward(self, state: Dict[str, Any]) -> float:
        """Reward for appropriate velocity control."""

        distance = self._calculate_distance(state)
        velocity = state.get('relative_velocity', np.zeros(3))
        velocity_magnitude = np.linalg.norm(velocity)

        # Ideal velocity decreases with distance
        if distance > 50.0:
            ideal_velocity = min(5.0, distance / 10.0)  # Faster when far
        elif distance > 10.0:
            ideal_velocity = min(2.0, distance / 20.0)  # Medium when moderate distance
        else:
            ideal_velocity = min(0.5, distance / 20.0)  # Slow when close

        # Reward for maintaining ideal velocity
        velocity_error = abs(velocity_magnitude - ideal_velocity)
        velocity_reward = -velocity_error * 2.0

        # Special handling for final approach
        if distance < self.docking_tolerance * 2:
            if velocity_magnitude < 0.1:  # Very slow for precision
                velocity_reward += 10.0
            else:
                velocity_reward -= velocity_magnitude * 20.0  # Heavy penalty for speed

        return velocity_reward

    def _calculate_time_reward(self, state: Dict[str, Any]) -> float:
        """Time efficiency reward - important for mission constraints."""

        current_time = state.get('time', 0.0)
        elapsed_time = current_time - (self.episode_start_time or 0.0)

        # Small penalty for time (encourages efficiency)
        time_penalty = -elapsed_time * 0.01

        # Distance-based time efficiency
        distance = self._calculate_distance(state)
        expected_time = distance / 2.0  # Rough estimate for expected approach time

        if elapsed_time > expected_time * 2:  # Taking too long
            time_penalty -= 5.0

        return time_penalty

    def _calculate_communication_delay_reward(self, state: Dict[str, Any], action: np.ndarray) -> float:
        """
        Reward for autonomous behavior considering communication delays.
        In deep space, the agent must make decisions without Earth input.
        """

        # Simulate communication delay scenarios
        comm_delay = state.get('communication_delay', 0.0)  # minutes

        if comm_delay > 4.0:  # Deep space scenario (Mars distance)
            # Reward smooth, predictable actions (autonomous behavior)
            action_smoothness = self._calculate_action_smoothness(action)

            # Reward for conservative, safe actions during comm blackout
            conservative_bonus = 0.0
            if np.linalg.norm(action) < 0.5:  # Low thrust actions
                conservative_bonus = 2.0

            return action_smoothness + conservative_bonus

        return 0.0

    def _calculate_terminal_reward(self, state: Dict[str, Any], done: bool, info: Dict[str, Any]) -> float:
        """Calculate rewards for episode termination conditions."""

        if not done:
            return 0.0

        distance = self._calculate_distance(state)

        # Successful docking
        if distance < self.docking_tolerance:
            success_bonus = self.weights.success_bonus

            # Additional bonuses for efficient docking
            fuel_remaining = state.get('fuel_remaining', 0)
            fuel_efficiency_bonus = (fuel_remaining / self.max_fuel) * 200.0

            velocity = state.get('relative_velocity', np.zeros(3))
            velocity_magnitude = np.linalg.norm(velocity)
            gentle_docking_bonus = max(0, 50.0 - velocity_magnitude * 100.0)

            return success_bonus + fuel_efficiency_bonus + gentle_docking_bonus

        # Collision or other failures
        collision = info.get('collision', False)
        fuel_depleted = info.get('fuel_depleted', False)

        if collision:
            return self.weights.collision_penalty
        elif fuel_depleted:
            return self.weights.fuel_depletion_penalty
        else:
            # Episode timeout or other termination
            return -100.0

    def _calculate_robustness_reward(self, state: Dict[str, Any], action: np.ndarray) -> float:
        """Bonus for robust behavior under uncertainty."""

        # Reward actions that maintain stability under sensor noise
        action_magnitude = np.linalg.norm(action)

        # Small actions are more robust to noise
        if action_magnitude < 0.3:
            return 5.0
        elif action_magnitude < 0.6:
            return 2.0
        else:
            return 0.0

    def _calculate_action_smoothness(self, action: np.ndarray) -> float:
        """Calculate action smoothness reward (autonomous behavior indicator)."""

        # This would typically compare with previous action
        # For now, reward smaller actions as they tend to be smoother
        action_magnitude = np.linalg.norm(action)
        return max(0, 1.0 - action_magnitude)

    def get_reward_info(self) -> Dict[str, Any]:
        """Get information about current reward configuration."""

        return {
            'weights': {
                'fuel_efficiency': self.weights.fuel_efficiency,
                'safety_margin': self.weights.safety_margin,
                'time_efficiency': self.weights.time_efficiency,
                'communication_delay_penalty': self.weights.communication_delay_penalty
            },
            'parameters': {
                'max_distance': self.max_distance,
                'safe_distance': self.safe_distance,
                'docking_tolerance': self.docking_tolerance,
                'max_fuel': self.max_fuel
            }
        }


class CurriculumRewardCalculator(DeepSpaceRewardCalculator):
    """
    Extended reward calculator that adapts based on curriculum learning stage.

    This class modifies the base reward function based on training difficulty,
    gradually transitioning from simple to complex reward structures.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.curriculum_stage = 0.0  # 0.0 = easy, 1.0 = full difficulty

    def set_curriculum_stage(self, stage: float):
        """Set the current curriculum learning stage (0.0 to 1.0)."""
        self.curriculum_stage = max(0.0, min(1.0, stage))

    def calculate_reward(self, *args, **kwargs) -> Tuple[float, Dict[str, float]]:
        """Calculate curriculum-adjusted reward."""

        total_reward, components = super().calculate_reward(*args, **kwargs)

        # Modify reward based on curriculum stage
        if self.curriculum_stage < 1.0:
            # Simplify reward for early stages

            # Emphasize distance progress in early stages
            distance_emphasis = (1.0 - self.curriculum_stage) * 0.5
            components['distance_progress'] *= (1.0 + distance_emphasis)

            # Reduce fuel penalty in early stages
            fuel_reduction = (1.0 - self.curriculum_stage) * 0.5
            components['fuel_efficiency'] *= (1.0 - fuel_reduction)

            # Reduce safety penalty in early stages (allow learning)
            safety_reduction = (1.0 - self.curriculum_stage) * 0.3
            components['safety'] = max(components['safety'] * (1.0 - safety_reduction),
                                     components['safety'])  # Don't make negative rewards positive

            # Recalculate total
            total_reward = sum(components.values()) - components['total']  # Remove old total
            components['total'] = total_reward

        return total_reward, components


# Utility functions for reward analysis

def analyze_reward_distribution(rewards_log: list, window_size: int = 100) -> Dict[str, float]:
    """Analyze reward distribution for training monitoring."""

    if not rewards_log or len(rewards_log) < window_size:
        return {}

    recent_rewards = rewards_log[-window_size:]

    return {
        'mean': np.mean(recent_rewards),
        'std': np.std(recent_rewards),
        'min': np.min(recent_rewards),
        'max': np.max(recent_rewards),
        'trend': np.polyfit(range(len(recent_rewards)), recent_rewards, 1)[0]
    }


def create_reward_calculator(config: Dict[str, Any]) -> DeepSpaceRewardCalculator:
    """Factory function to create reward calculator from configuration."""

    calculator_type = config.get('type', 'basic')

    if calculator_type == 'curriculum':
        return CurriculumRewardCalculator(
            fuel_weight=config.get('fuel_weight', 0.3),
            safety_weight=config.get('safety_weight', 0.4),
            time_weight=config.get('time_weight', 0.2),
            comm_delay_penalty=config.get('comm_delay_penalty', 0.1),
            max_distance=config.get('max_distance', 1000.0),
            safe_distance=config.get('safe_distance', 10.0),
            docking_tolerance=config.get('docking_tolerance', 0.5),
            max_fuel=config.get('max_fuel', 1000.0)
        )
    else:
        return DeepSpaceRewardCalculator(
            fuel_weight=config.get('fuel_weight', 0.3),
            safety_weight=config.get('safety_weight', 0.4),
            time_weight=config.get('time_weight', 0.2),
            comm_delay_penalty=config.get('comm_delay_penalty', 0.1),
            max_distance=config.get('max_distance', 1000.0),
            safe_distance=config.get('safe_distance', 10.0),
            docking_tolerance=config.get('docking_tolerance', 0.5),
            max_fuel=config.get('max_fuel', 1000.0)
        )
