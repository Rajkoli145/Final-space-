#!/usr/bin/env python3
"""
Safety Constraint System for Autonomous Spacecraft Docking

This module implements a comprehensive safety constraint system designed
for autonomous spacecraft operations in deep space environments where
no human intervention is possible due to communication delays.

The system enforces multiple layers of safety constraints:
1. Hard Physical Constraints: Fuel limits, thrust limits, collision avoidance
2. Mission-Critical Constraints: Communication blackout protocols, equipment failures
3. Dynamic Safety Boundaries: Adaptive constraints based on mission phase
4. Emergency Response Protocols: Autonomous recovery from dangerous situations
5. Predictive Safety: Forward simulation to prevent unsafe trajectories

Key Features:
- Multi-level safety hierarchy with priority-based constraint enforcement
- Real-time constraint violation prediction and prevention
- Autonomous emergency response protocols
- Equipment failure compensation strategies
- Fuel conservation and depletion prevention
- Collision avoidance with dynamic safety margins
- Mission abort and safe mode activation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import math


class SafetyLevel(Enum):
    """Safety constraint priority levels."""
    CRITICAL = 0    # System survival (collision, fuel depletion)
    HIGH = 1        # Mission success (approach trajectory, docking precision)
    MEDIUM = 2      # Efficiency (fuel conservation, time optimization)
    LOW = 3         # Comfort (smooth operation, minimal vibration)


class SafetyMode(Enum):
    """Spacecraft operational safety modes."""
    NORMAL = 0           # Normal operation
    CONSERVATIVE = 1     # Increased safety margins
    EMERGENCY = 2        # Emergency protocols active
    SAFE_HOLD = 3        # Hold position, minimal actions
    ABORT = 4            # Mission abort, return to safe distance


@dataclass
class SafetyConfig:
    """Configuration for safety constraint system."""

    # Physical constraint limits
    max_thrust: float = 100.0           # Newtons
    max_torque: float = 10.0            # Newton-meters
    min_fuel_reserve: float = 0.1       # 10% fuel reserve required
    max_approach_velocity: float = 2.0   # m/s
    min_safe_distance: float = 5.0      # meters

    # Dynamic safety margins
    base_collision_margin: float = 2.0   # meters
    velocity_dependent_margin: bool = True
    radiation_safety_factor: float = 1.5

    # Emergency thresholds
    critical_fuel_level: float = 0.05    # 5% triggers emergency
    emergency_distance_threshold: float = 1.0  # meters
    equipment_failure_threshold: float = 0.3   # 30% reliability

    # Predictive safety
    prediction_horizon: int = 50         # steps ahead
    safety_probability_threshold: float = 0.95

    # Constraint enforcement
    soft_constraint_penalty: float = 100.0
    hard_constraint_clipping: bool = True
    gradient_penalty_weight: float = 10.0


class PhysicalConstraints(nn.Module):
    """Enforces hard physical constraints for spacecraft operation."""

    def __init__(self, config: SafetyConfig):
        super().__init__()
        self.config = config

        # Learnable constraint tightening factors
        self.thrust_margin = nn.Parameter(torch.tensor(0.9))  # 90% of max thrust
        self.torque_margin = nn.Parameter(torch.tensor(0.9))  # 90% of max torque

        # Dynamic margin adjustment network
        self.margin_adjuster = nn.Sequential(
            nn.Linear(21, 64),  # Spacecraft state dimension
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4),   # [thrust_factor, torque_factor, distance_factor, velocity_factor]
            nn.Sigmoid()
        )

    def forward(self, actions: torch.Tensor, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Apply physical constraints to proposed actions.

        Args:
            actions: Proposed actions [batch_size, 6] (thrust_x, thrust_y, thrust_z, torque_x, torque_y, torque_z)
            state: Current spacecraft state [batch_size, 21]

        Returns:
            Dictionary containing constrained actions and constraint violations
        """
        batch_size = actions.shape[0]
        device = actions.device

        # Extract state components
        position = state[:, :3]
        velocity = state[:, 3:6]
        fuel_level = state[:, 13] if state.shape[1] > 13 else torch.ones(batch_size, device=device)

        # Compute dynamic safety margins
        margin_factors = self.margin_adjuster(state)
        thrust_factor = margin_factors[:, 0]
        torque_factor = margin_factors[:, 1]
        distance_factor = margin_factors[:, 2]
        velocity_factor = margin_factors[:, 3]

        # Apply thrust constraints
        thrust_commands = actions[:, :3]  # [batch_size, 3]
        thrust_magnitude = torch.norm(thrust_commands, dim=1)  # [batch_size]

        max_allowed_thrust = self.config.max_thrust * self.thrust_margin * thrust_factor
        thrust_violation = torch.clamp(thrust_magnitude - max_allowed_thrust, min=0.0)

        # Scale down thrust if necessary
        thrust_scale = torch.where(
            thrust_magnitude > max_allowed_thrust,
            max_allowed_thrust / (thrust_magnitude + 1e-8),
            torch.ones_like(thrust_magnitude)
        )
        constrained_thrust = thrust_commands * thrust_scale.unsqueeze(1)

        # Apply torque constraints
        torque_commands = actions[:, 3:6]  # [batch_size, 3]
        torque_magnitude = torch.norm(torque_commands, dim=1)  # [batch_size]

        max_allowed_torque = self.config.max_torque * self.torque_margin * torque_factor
        torque_violation = torch.clamp(torque_magnitude - max_allowed_torque, min=0.0)

        # Scale down torque if necessary
        torque_scale = torch.where(
            torque_magnitude > max_allowed_torque,
            max_allowed_torque / (torque_magnitude + 1e-8),
            torch.ones_like(torque_magnitude)
        )
        constrained_torque = torque_commands * torque_scale.unsqueeze(1)

        # Fuel conservation constraints
        fuel_consumption_rate = thrust_magnitude * 0.001  # Simple fuel model
        fuel_violation = torch.clamp(fuel_consumption_rate - (fuel_level - self.config.min_fuel_reserve), min=0.0)

        # Apply fuel-based thrust reduction if necessary
        fuel_safety_factor = torch.clamp(
            (fuel_level - self.config.min_fuel_reserve) / (fuel_consumption_rate + 1e-8),
            min=0.0, max=1.0
        )
        constrained_thrust = constrained_thrust * fuel_safety_factor.unsqueeze(1)

        # Combine constrained actions
        constrained_actions = torch.cat([constrained_thrust, constrained_torque], dim=1)

        # Calculate total constraint violation
        total_violation = thrust_violation + torque_violation + fuel_violation

        return {
            'constrained_actions': constrained_actions,
            'thrust_violation': thrust_violation,
            'torque_violation': torque_violation,
            'fuel_violation': fuel_violation,
            'total_violation': total_violation,
            'thrust_scale': thrust_scale,
            'torque_scale': torque_scale,
            'fuel_safety_factor': fuel_safety_factor
        }


class CollisionAvoidance(nn.Module):
    """Advanced collision avoidance system with predictive capabilities."""

    def __init__(self, config: SafetyConfig):
        super().__init__()
        self.config = config

        # Collision risk predictor
        self.risk_predictor = nn.Sequential(
            nn.Linear(21 + 6, 128),  # state + action
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Safe trajectory generator
        self.trajectory_corrector = nn.Sequential(
            nn.Linear(21 + 1, 128),  # state + risk
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6)  # corrective actions
        )

        # Dynamic safety margin predictor
        self.margin_predictor = nn.Sequential(
            nn.Linear(21, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()  # Ensure positive margin
        )

    def forward(self, actions: torch.Tensor, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Apply collision avoidance constraints.

        Args:
            actions: Proposed actions [batch_size, 6]
            state: Current spacecraft state [batch_size, 21]

        Returns:
            Dictionary containing collision avoidance information
        """
        batch_size = actions.shape[0]
        device = actions.device

        # Extract position and velocity
        position = state[:, :3]
        velocity = state[:, 3:6]
        distance_to_target = torch.norm(position, dim=1)

        # Predict collision risk
        risk_input = torch.cat([state, actions], dim=1)
        collision_risk = self.risk_predictor(risk_input)

        # Compute dynamic safety margin
        dynamic_margin = self.margin_predictor(state)
        total_margin = self.config.base_collision_margin + dynamic_margin.squeeze(1)

        # Velocity-dependent margin adjustment
        if self.config.velocity_dependent_margin:
            velocity_magnitude = torch.norm(velocity, dim=1)
            velocity_margin = velocity_magnitude * 0.5  # 0.5 seconds of stopping distance
            total_margin = total_margin + velocity_margin

        # Check if too close
        safety_violation = torch.clamp(total_margin - distance_to_target, min=0.0)

        # Generate corrective actions if needed
        risk_with_state = torch.cat([state, collision_risk], dim=1)
        corrective_actions = self.trajectory_corrector(risk_with_state)

        # Apply corrections when risk is high or too close
        risk_threshold = 0.5
        distance_threshold = total_margin

        apply_correction = (collision_risk.squeeze(1) > risk_threshold) | (distance_to_target < distance_threshold)

        # Blend original and corrective actions
        correction_weight = torch.where(
            apply_correction,
            collision_risk.squeeze(1),
            torch.zeros_like(collision_risk.squeeze(1))
        )

        safe_actions = actions + corrective_actions * correction_weight.unsqueeze(1)

        # Emergency stop if extremely close
        emergency_stop_distance = self.config.emergency_distance_threshold
        emergency_stop = distance_to_target < emergency_stop_distance

        safe_actions = torch.where(
            emergency_stop.unsqueeze(1),
            torch.zeros_like(actions),  # Stop all actions
            safe_actions
        )

        return {
            'safe_actions': safe_actions,
            'collision_risk': collision_risk,
            'safety_violation': safety_violation,
            'corrective_actions': corrective_actions,
            'emergency_stop': emergency_stop,
            'dynamic_margin': total_margin,
            'apply_correction': apply_correction
        }


class EmergencyProtocols(nn.Module):
    """Emergency response and recovery protocols."""

    def __init__(self, config: SafetyConfig):
        super().__init__()
        self.config = config

        # Emergency situation detector
        self.emergency_detector = nn.Sequential(
            nn.Linear(21 + 20, 128),  # state + risk factors (updated to 20)
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 5),  # Different emergency types
            nn.Sigmoid()
        )

        # Emergency action generator
        self.emergency_controller = nn.Sequential(
            nn.Linear(21 + 5, 128),  # state + emergency types
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6)  # emergency actions
        )

        # Safe mode controller
        self.safe_mode_controller = nn.Sequential(
            nn.Linear(21, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 6)
        )

    def forward(self, state: torch.Tensor, risk_factors: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Determine emergency response actions.

        Args:
            state: Current spacecraft state [batch_size, 21]
            risk_factors: Various risk indicators [batch_size, 10]

        Returns:
            Dictionary containing emergency response information
        """
        batch_size = state.shape[0]
        device = state.device

        # Detect emergency situations
        emergency_input = torch.cat([state, risk_factors], dim=1)
        emergency_probs = self.emergency_detector(emergency_input)

        # Emergency types: [collision, fuel_critical, equipment_failure, communication_loss, unknown]
        emergency_active = emergency_probs > 0.5
        any_emergency = emergency_active.any(dim=1)

        # Generate emergency actions
        emergency_input_full = torch.cat([state, emergency_probs], dim=1)
        emergency_actions = self.emergency_controller(emergency_input_full)

        # Generate safe mode actions (minimal, conservative)
        safe_mode_actions = self.safe_mode_controller(state)

        # Determine overall safety mode
        fuel_level = state[:, 13] if state.shape[1] > 13 else torch.ones(batch_size, device=device)
        position = state[:, :3]
        distance_to_target = torch.norm(position, dim=1)

        critical_fuel = fuel_level < self.config.critical_fuel_level
        too_close = distance_to_target < self.config.emergency_distance_threshold
        equipment_failure = emergency_probs[:, 2] > self.config.equipment_failure_threshold

        # Determine safety mode priority
        abort_mode = critical_fuel | (emergency_probs[:, 0] > 0.8)  # Critical collision risk
        emergency_mode = any_emergency & ~abort_mode
        conservative_mode = (too_close | equipment_failure) & ~emergency_mode & ~abort_mode

        # Select appropriate actions
        final_actions = torch.where(
            abort_mode.unsqueeze(1),
            torch.zeros_like(emergency_actions),  # Abort: no actions
            torch.where(
                emergency_mode.unsqueeze(1),
                emergency_actions,
                torch.where(
                    conservative_mode.unsqueeze(1),
                    safe_mode_actions * 0.5,  # Conservative: reduced actions
                    safe_mode_actions  # Normal safe mode
                )
            )
        )

        return {
            'emergency_actions': final_actions,
            'emergency_probs': emergency_probs,
            'emergency_active': emergency_active,
            'safety_mode': torch.where(
                abort_mode, torch.full_like(abort_mode, SafetyMode.ABORT.value, dtype=torch.int),
                torch.where(
                    emergency_mode, torch.full_like(emergency_mode, SafetyMode.EMERGENCY.value, dtype=torch.int),
                    torch.where(
                        conservative_mode, torch.full_like(conservative_mode, SafetyMode.CONSERVATIVE.value, dtype=torch.int),
                        torch.full_like(abort_mode, SafetyMode.NORMAL.value, dtype=torch.int)
                    )
                )
            ),
            'abort_mode': abort_mode,
            'emergency_mode': emergency_mode,
            'conservative_mode': conservative_mode
        }


class PredictiveSafety(nn.Module):
    """Predictive safety system for trajectory planning."""

    def __init__(self, config: SafetyConfig):
        super().__init__()
        self.config = config

        # Future state predictor
        self.state_predictor = nn.Sequential(
            nn.Linear(21 + 6, 128),  # state + action
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 21)  # predicted next state
        )

        # Multi-step trajectory predictor
        self.trajectory_predictor = nn.LSTM(
            input_size=21 + 6,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.trajectory_head = nn.Linear(128, 21)

        # Safety probability estimator
        self.safety_estimator = nn.Sequential(
            nn.Linear(21 * config.prediction_horizon, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict future safety along trajectory.

        Args:
            state: Current spacecraft state [batch_size, 21]
            actions: Sequence of planned actions [batch_size, horizon, 6]

        Returns:
            Dictionary containing predictive safety information
        """
        batch_size, horizon, action_dim = actions.shape
        device = state.device

        # Single-step prediction
        current_input = torch.cat([state, actions[:, 0]], dim=1)
        next_state = self.state_predictor(current_input)

        # Multi-step trajectory prediction
        trajectory_states = []
        current_state = state

        for t in range(horizon):
            step_input = torch.cat([current_state, actions[:, t]], dim=1).unsqueeze(1)
            lstm_output, _ = self.trajectory_predictor(step_input)
            predicted_state = self.trajectory_head(lstm_output.squeeze(1))
            trajectory_states.append(predicted_state)
            current_state = predicted_state

        trajectory_states = torch.stack(trajectory_states, dim=1)  # [batch, horizon, state_dim]

        # Flatten trajectory for safety estimation
        flat_trajectory = trajectory_states.view(batch_size, -1)
        safety_probability = self.safety_estimator(flat_trajectory)

        # Check for constraint violations in predicted trajectory
        future_violations = self._check_trajectory_violations(trajectory_states)

        # Overall safety assessment
        trajectory_safe = safety_probability > self.config.safety_probability_threshold

        return {
            'next_state': next_state,
            'trajectory_states': trajectory_states,
            'safety_probability': safety_probability,
            'trajectory_safe': trajectory_safe,
            'future_violations': future_violations
        }

    def _check_trajectory_violations(self, trajectory_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Check for various constraint violations in predicted trajectory."""
        batch_size, horizon, state_dim = trajectory_states.shape

        # Extract trajectory components
        positions = trajectory_states[:, :, :3]  # [batch, horizon, 3]
        velocities = trajectory_states[:, :, 3:6]
        fuel_levels = trajectory_states[:, :, 13] if state_dim > 13 else torch.ones(batch_size, horizon)

        # Check distance violations
        distances = torch.norm(positions, dim=2)  # [batch, horizon]
        collision_violations = distances < self.config.min_safe_distance

        # Check velocity violations
        velocity_magnitudes = torch.norm(velocities, dim=2)
        velocity_violations = velocity_magnitudes > self.config.max_approach_velocity

        # Check fuel violations
        fuel_violations = fuel_levels < self.config.min_fuel_reserve

        return {
            'collision_violations': collision_violations,
            'velocity_violations': velocity_violations,
            'fuel_violations': fuel_violations,
            'any_violations': collision_violations | velocity_violations | fuel_violations
        }


class ComprehensiveSafetySystem(nn.Module):
    """
    Complete safety constraint system integrating all safety components.

    This system provides multi-layered safety enforcement for autonomous
    spacecraft operations, ensuring safe operation even in emergency
    situations without human intervention.
    """

    def __init__(self, config: SafetyConfig):
        super().__init__()
        self.config = config

        # Initialize all safety components
        self.physical_constraints = PhysicalConstraints(config)
        self.collision_avoidance = CollisionAvoidance(config)
        self.emergency_protocols = EmergencyProtocols(config)
        self.predictive_safety = PredictiveSafety(config)

        # Safety coordinator
        self.safety_coordinator = nn.Sequential(
            nn.Linear(21 + 20, 128),  # state + various risk factors
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4),  # Priority weights for each safety system
            nn.Softmax(dim=1)
        )

    def forward(self, actions: torch.Tensor, state: torch.Tensor,
                sensor_health: torch.Tensor, radiation_level: torch.Tensor,
                planned_actions: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Apply comprehensive safety constraints.

        Args:
            actions: Proposed immediate actions [batch_size, 6]
            state: Current spacecraft state [batch_size, 21]
            sensor_health: Overall sensor system health [batch_size, 5]
            radiation_level: Current radiation exposure [batch_size, 1]
            planned_actions: Future planned actions [batch_size, horizon, 6] (optional)

        Returns:
            Dictionary containing final safe actions and safety analysis
        """
        batch_size = actions.shape[0]
        device = actions.device

        # Apply physical constraints
        physical_output = self.physical_constraints(actions, state)
        physically_safe_actions = physical_output['constrained_actions']

        # Apply collision avoidance
        collision_output = self.collision_avoidance(physically_safe_actions, state)
        collision_safe_actions = collision_output['safe_actions']

        # Prepare risk factors for emergency protocols (must be exactly 20 features)
        risk_factors = torch.cat([
            physical_output['total_violation'].unsqueeze(1),    # 1 feature
            collision_output['collision_risk'],                 # 1 feature
            sensor_health,                                      # 5 features (all sensors)
            radiation_level,                                    # 1 feature
            collision_output['safety_violation'].unsqueeze(1),  # 1 feature
            torch.norm(state[:, 3:6], dim=1, keepdim=True),    # Velocity magnitude - 1 feature
            torch.norm(state[:, :3], dim=1, keepdim=True),     # Distance to target - 1 feature
            state[:, 13:14] if state.shape[1] > 13 else torch.ones(batch_size, 1, device=device),  # Fuel - 1 feature
            state[:, 6:12] if state.shape[1] > 11 else torch.zeros(batch_size, 6, device=device),  # Orientation/angular vel - 6 features
            torch.zeros(batch_size, 2, device=device)  # Placeholder for additional risks - 2 features
        ], dim=1)  # Total: 1+1+5+1+1+1+1+1+6+2 = 20 features

        # Apply emergency protocols
        emergency_output = self.emergency_protocols(state, risk_factors)
        emergency_safe_actions = emergency_output['emergency_actions']

        # Predictive safety (if planned actions available)
        predictive_output = None
        if planned_actions is not None:
            predictive_output = self.predictive_safety(state, planned_actions)

        # Coordinate between different safety systems
        coordination_input = torch.cat([state, risk_factors], dim=1)
        system_priorities = self.safety_coordinator(coordination_input)

        # Weighted combination of safety system outputs
        # Priority: Emergency > Collision > Physical > Normal actions
        emergency_weight = system_priorities[:, 0]
        collision_weight = system_priorities[:, 1]
        physical_weight = system_priorities[:, 2]
        normal_weight = system_priorities[:, 3]

        # Apply hierarchical safety selection
        in_emergency = emergency_output['emergency_mode'] | emergency_output['abort_mode']
        high_collision_risk = collision_output['collision_risk'].squeeze(1) > 0.7
        high_physical_violation = physical_output['total_violation'] > 1.0

        final_actions = torch.where(
            in_emergency.unsqueeze(1),
            emergency_safe_actions,
            torch.where(
                high_collision_risk.unsqueeze(1),
                collision_safe_actions,
                torch.where(
                    high_physical_violation.unsqueeze(1),
                    physically_safe_actions,
                    actions  # Use original actions if all systems approve
                )
            )
        )

        # Calculate overall safety score
        safety_score = self._calculate_safety_score(
            physical_output, collision_output, emergency_output
        )

        return {
            'safe_actions': final_actions,
            'safety_score': safety_score,
            'system_priorities': system_priorities,
            'physical_output': physical_output,
            'collision_output': collision_output,
            'emergency_output': emergency_output,
            'predictive_output': predictive_output,
            'in_emergency': in_emergency,
            'safety_mode': emergency_output['safety_mode']
        }

    def _calculate_safety_score(self, physical_output: Dict, collision_output: Dict,
                              emergency_output: Dict) -> torch.Tensor:
        """Calculate overall safety score (0-1, higher is safer)."""

        # Component scores
        physical_score = torch.exp(-physical_output['total_violation'])
        collision_score = 1.0 - collision_output['collision_risk'].squeeze(1)
        emergency_score = 1.0 - emergency_output['emergency_probs'].max(dim=1)[0]

        # Weighted combination
        safety_score = (physical_score + collision_score + emergency_score) / 3.0

        return safety_score

    def get_safety_report(self) -> Dict[str, Any]:
        """Generate comprehensive safety system report."""
        return {
            'system_status': 'operational',
            'components': {
                'physical_constraints': 'active',
                'collision_avoidance': 'active',
                'emergency_protocols': 'active',
                'predictive_safety': 'active'
            },
            'configuration': {
                'max_thrust': self.config.max_thrust,
                'max_torque': self.config.max_torque,
                'min_fuel_reserve': self.config.min_fuel_reserve,
                'min_safe_distance': self.config.min_safe_distance
            }
        }


def create_safety_system(config: Optional[SafetyConfig] = None) -> ComprehensiveSafetySystem:
    """
    Factory function to create comprehensive safety system.

    Args:
        config: Optional safety configuration (uses default if None)

    Returns:
        Configured safety constraint system
    """
    if config is None:
        config = SafetyConfig()

    return ComprehensiveSafetySystem(config)


# Example usage and testing
if __name__ == "__main__":
    # Test the safety system
    config = SafetyConfig()
    safety_system = create_safety_system(config)

    # Create test data
    batch_size = 4
    actions = torch.randn(batch_size, 6)  # Random actions
    state = torch.randn(batch_size, 21)   # Random state
    sensor_health = torch.rand(batch_size, 5)  # Sensor health scores
    radiation_level = torch.rand(batch_size, 1)  # Radiation levels
    planned_actions = torch.randn(batch_size, config.prediction_horizon, 6)

    # Apply safety constraints
    with torch.no_grad():
        output = safety_system(actions, state, sensor_health, radiation_level, planned_actions)

    print("Safety System Test:")
    print(f"Original actions shape: {actions.shape}")
    print(f"Safe actions shape: {output['safe_actions'].shape}")
    print(f"Safety scores: {output['safety_score']}")
    print(f"Emergency modes: {output['in_emergency'].sum().item()} out of {batch_size}")

    # Check safety system components
    if output['physical_output']['total_violation'].sum() > 0:
        print(f"Physical violations detected: {output['physical_output']['total_violation'].sum().item():.3f}")

    if output['collision_output']['collision_risk'].max() > 0.5:
        print(f"High collision risk detected: {output['collision_output']['collision_risk'].max().item():.3f}")

    print("✅ Safety system test completed successfully!")
