#!/usr/bin/env python3
"""
NEW PHASE 3: TRAJECTORY OPTIMIZATION SYSTEM
Autonomous Spacecraft Docking AI - Real-World Integration

Advanced trajectory optimization for autonomous mission planning with
real orbital mechanics, constraints, and multi-objective optimization.

Author: AI Engineering Team
Date: January 2025
Phase: NEW PHASE 3 - Real-World Integration & Deployment
Status: PRODUCTION IMPLEMENTATION
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Callable, Any
import logging
import json
from enum import Enum
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptimizationMethod(Enum):
    """Available trajectory optimization methods."""
    GRADIENT_DESCENT = "gradient_descent"
    GENETIC_ALGORITHM = "genetic_algorithm"
    PARTICLE_SWARM = "particle_swarm"
    NEURAL_OPTIMIZER = "neural_optimizer"
    HYBRID_APPROACH = "hybrid_approach"

@dataclass
class TrajectoryPoint:
    """Single point in trajectory with state and control."""
    time: float
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    thrust: np.ndarray    # [Fx, Fy, Fz] in Newtons
    mass: float           # Current mass in kg
    fuel_consumed: float  # Fuel used up to this point in kg

@dataclass
class OptimizationConstraints:
    """Constraints for trajectory optimization."""
    max_thrust: float = 500.0        # Maximum thrust in Newtons
    min_thrust: float = 0.0          # Minimum thrust in Newtons
    max_acceleration: float = 10.0    # Max acceleration in m/s²
    fuel_limit: float = 100.0        # Total fuel limit in kg
    time_limit: float = 3600.0       # Mission time limit in seconds
    collision_radius: float = 10.0   # Minimum distance to obstacles in meters
    approach_angle_max: float = 30.0 # Maximum approach angle in degrees
    velocity_limit: float = 50.0     # Maximum velocity in m/s

@dataclass
class OptimizationObjectives:
    """Multi-objective optimization weights."""
    fuel_weight: float = 1.0         # Weight for fuel minimization
    time_weight: float = 0.5         # Weight for time minimization
    safety_weight: float = 2.0       # Weight for safety maximization
    accuracy_weight: float = 1.5     # Weight for docking accuracy
    smoothness_weight: float = 0.3   # Weight for trajectory smoothness

class OrbitalDynamics:
    """Orbital mechanics and dynamics calculations."""

    def __init__(self, mu: float = 3.986004418e14):  # Earth's gravitational parameter
        self.mu = mu  # Standard gravitational parameter

    def gravitational_force(self, position: np.ndarray, mass: float) -> np.ndarray:
        """Calculate gravitational force at given position."""
        r = np.linalg.norm(position)
        if r < 1000:  # Prevent division by zero for very close positions
            r = 1000

        unit_vector = -position / r
        force_magnitude = (self.mu * mass) / (r * r)
        return unit_vector * force_magnitude

    def orbital_velocity(self, position: np.ndarray, semi_major_axis: float) -> float:
        """Calculate orbital velocity at given position."""
        r = np.linalg.norm(position)
        return np.sqrt(self.mu * (2/r - 1/semi_major_axis))

    def hohmann_transfer_dv(self, r1: float, r2: float) -> Tuple[float, float]:
        """Calculate delta-v requirements for Hohmann transfer."""
        # First burn (circular to transfer orbit)
        v1_circular = np.sqrt(self.mu / r1)
        v1_transfer = np.sqrt(self.mu * (2/r1 - 2/(r1 + r2)))
        dv1 = abs(v1_transfer - v1_circular)

        # Second burn (transfer to circular orbit)
        v2_transfer = np.sqrt(self.mu * (2/r2 - 2/(r1 + r2)))
        v2_circular = np.sqrt(self.mu / r2)
        dv2 = abs(v2_circular - v2_transfer)

        return dv1, dv2

class NeuralTrajectoryOptimizer(nn.Module):
    """Neural network for learning optimal trajectory parameters."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 256, output_dim: int = 6):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, output_dim),
            nn.Tanh()  # Normalized output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through network."""
        return self.network(x)

class TrajectoryOptimizer:
    """Advanced trajectory optimization system for spacecraft docking."""

    def __init__(self,
                 method: OptimizationMethod = OptimizationMethod.HYBRID_APPROACH,
                 constraints: Optional[OptimizationConstraints] = None,
                 objectives: Optional[OptimizationObjectives] = None):
        self.method = method
        self.constraints = constraints or OptimizationConstraints()
        self.objectives = objectives or OptimizationObjectives()
        self.orbital_dynamics = OrbitalDynamics()

        # Neural optimizer
        self.neural_optimizer = None
        self.neural_trained = False

        # Optimization history
        self.optimization_history: List[Dict] = []
        self.best_trajectory: Optional[List[TrajectoryPoint]] = None
        self.best_cost: float = float('inf')

        # Threading for parallel optimization
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.optimization_lock = threading.Lock()

        logger.info(f"Trajectory optimizer initialized with method: {method.value}")

    def set_neural_optimizer(self, model_path: Optional[str] = None):
        """Initialize or load neural trajectory optimizer."""
        self.neural_optimizer = NeuralTrajectoryOptimizer()

        if model_path and os.path.exists(model_path):
            try:
                self.neural_optimizer.load_state_dict(torch.load(model_path))
                self.neural_trained = True
                logger.info("Neural optimizer loaded from saved model")
            except Exception as e:
                logger.warning(f"Failed to load neural model: {e}")
                self.neural_trained = False
        else:
            logger.info("Neural optimizer initialized with random weights")

    def dynamics_function(self, t: float, state: np.ndarray,
                         thrust_profile: Callable[[float], np.ndarray],
                         mass_profile: Callable[[float], float]) -> np.ndarray:
        """Spacecraft dynamics function for numerical integration."""
        position = state[:3]
        velocity = state[3:]
        mass = mass_profile(t)

        # Gravitational acceleration
        grav_accel = self.orbital_dynamics.gravitational_force(position, 1.0)  # Per unit mass

        # Thrust acceleration
        thrust = thrust_profile(t)
        if mass > 0:
            thrust_accel = thrust / mass
        else:
            thrust_accel = np.zeros(3)

        # Total acceleration
        acceleration = grav_accel + thrust_accel

        # Return derivative [velocity, acceleration]
        return np.concatenate([velocity, acceleration])

    def propagate_trajectory(self,
                           initial_state: np.ndarray,
                           thrust_profile: Callable[[float], np.ndarray],
                           mass_profile: Callable[[float], float],
                           time_span: Tuple[float, float],
                           num_points: int = 100) -> List[TrajectoryPoint]:
        """Propagate trajectory using numerical integration."""
        t_eval = np.linspace(time_span[0], time_span[1], num_points)

        try:
            # Solve differential equation
            sol = solve_ivp(
                lambda t, y: self.dynamics_function(t, y, thrust_profile, mass_profile),
                time_span,
                initial_state,
                t_eval=t_eval,
                method='RK45',
                rtol=1e-8,
                atol=1e-10
            )

            trajectory = []
            for i, t in enumerate(sol.t):
                position = sol.y[:3, i]
                velocity = sol.y[3:, i]
                thrust = thrust_profile(t)
                mass = mass_profile(t)

                # Calculate fuel consumed
                if i > 0:
                    dt = sol.t[i] - sol.t[i-1]
                    thrust_magnitude = np.linalg.norm(thrust)
                    # Assuming specific impulse of 300s for fuel calculation
                    fuel_rate = thrust_magnitude / (300 * 9.81) if thrust_magnitude > 0 else 0
                    fuel_consumed = trajectory[-1].fuel_consumed + fuel_rate * dt
                else:
                    fuel_consumed = 0.0

                trajectory.append(TrajectoryPoint(
                    time=t,
                    position=position.copy(),
                    velocity=velocity.copy(),
                    thrust=thrust.copy(),
                    mass=mass,
                    fuel_consumed=fuel_consumed
                ))

            return trajectory

        except Exception as e:
            logger.error(f"Trajectory propagation failed: {e}")
            return []

    def evaluate_trajectory_cost(self, trajectory: List[TrajectoryPoint],
                               target_position: np.ndarray,
                               target_velocity: np.ndarray) -> float:
        """Evaluate multi-objective cost function for trajectory."""
        if not trajectory:
            return float('inf')

        try:
            final_point = trajectory[-1]

            # Position accuracy cost
            position_error = np.linalg.norm(final_point.position - target_position)
            accuracy_cost = position_error * self.objectives.accuracy_weight

            # Velocity accuracy cost
            velocity_error = np.linalg.norm(final_point.velocity - target_velocity)
            accuracy_cost += velocity_error * self.objectives.accuracy_weight * 0.1

            # Fuel consumption cost
            fuel_cost = final_point.fuel_consumed * self.objectives.fuel_weight

            # Time cost
            time_cost = trajectory[-1].time * self.objectives.time_weight * 0.001

            # Safety cost (collision avoidance)
            safety_cost = 0.0
            for point in trajectory:
                # Check minimum distance constraints
                r = np.linalg.norm(point.position)
                if r < self.constraints.collision_radius:
                    safety_cost += (self.constraints.collision_radius - r) ** 2 * 1000

                # Check velocity constraints
                v = np.linalg.norm(point.velocity)
                if v > self.constraints.velocity_limit:
                    safety_cost += (v - self.constraints.velocity_limit) ** 2 * 100

            safety_cost *= self.objectives.safety_weight

            # Smoothness cost (penalize rapid thrust changes)
            smoothness_cost = 0.0
            for i in range(1, len(trajectory)):
                thrust_change = np.linalg.norm(trajectory[i].thrust - trajectory[i-1].thrust)
                smoothness_cost += thrust_change * 0.1
            smoothness_cost *= self.objectives.smoothness_weight

            # Constraint violations
            constraint_penalty = 0.0
            for point in trajectory:
                thrust_mag = np.linalg.norm(point.thrust)
                if thrust_mag > self.constraints.max_thrust:
                    constraint_penalty += (thrust_mag - self.constraints.max_thrust) ** 2 * 1000

                # Check fuel limit
                if point.fuel_consumed > self.constraints.fuel_limit:
                    constraint_penalty += (point.fuel_consumed - self.constraints.fuel_limit) ** 2 * 10000

            total_cost = (accuracy_cost + fuel_cost + time_cost +
                         safety_cost + smoothness_cost + constraint_penalty)

            return total_cost

        except Exception as e:
            logger.error(f"Cost evaluation failed: {e}")
            return float('inf')

    def optimize_gradient_descent(self,
                                initial_state: np.ndarray,
                                target_position: np.ndarray,
                                target_velocity: np.ndarray,
                                mission_duration: float) -> List[TrajectoryPoint]:
        """Gradient-based trajectory optimization."""

        def create_thrust_profile(params: np.ndarray) -> Callable[[float], np.ndarray]:
            """Create parametric thrust profile from optimization parameters."""
            # Parameters: [thrust_x_coeffs, thrust_y_coeffs, thrust_z_coeffs] (polynomial coefficients)
            num_coeffs = len(params) // 3
            tx_coeffs = params[:num_coeffs]
            ty_coeffs = params[num_coeffs:2*num_coeffs]
            tz_coeffs = params[2*num_coeffs:]

            def thrust_profile(t: float) -> np.ndarray:
                t_norm = t / mission_duration  # Normalize time to [0, 1]

                # Polynomial thrust profile
                thrust_x = sum(coeff * (t_norm ** i) for i, coeff in enumerate(tx_coeffs))
                thrust_y = sum(coeff * (t_norm ** i) for i, coeff in enumerate(ty_coeffs))
                thrust_z = sum(coeff * (t_norm ** i) for i, coeff in enumerate(tz_coeffs))

                thrust = np.array([thrust_x, thrust_y, thrust_z])

                # Apply thrust limits
                thrust_mag = np.linalg.norm(thrust)
                if thrust_mag > self.constraints.max_thrust:
                    thrust = thrust * (self.constraints.max_thrust / thrust_mag)

                return thrust

            return thrust_profile

        def create_mass_profile(initial_mass: float) -> Callable[[float], float]:
            """Create mass profile accounting for fuel consumption."""
            def mass_profile(t: float) -> float:
                # Simple linear mass decrease model (can be improved)
                max_fuel_rate = self.constraints.max_thrust / (300 * 9.81)  # Assuming Isp = 300s
                fuel_consumed = max_fuel_rate * t * 0.5  # Conservative estimate
                return max(initial_mass - fuel_consumed, initial_mass * 0.1)  # Keep 10% dry mass
            return mass_profile

        def objective(params: np.ndarray) -> float:
            """Objective function for scipy optimizer."""
            thrust_profile = create_thrust_profile(params)
            mass_profile = create_mass_profile(1000.0)  # 1000 kg initial mass

            trajectory = self.propagate_trajectory(
                initial_state, thrust_profile, mass_profile,
                (0, mission_duration), num_points=50
            )

            return self.evaluate_trajectory_cost(trajectory, target_position, target_velocity)

        # Initial guess (small random thrust coefficients)
        num_coeffs = 4  # Cubic polynomial
        initial_params = np.random.normal(0, 50, num_coeffs * 3)  # 3D thrust

        # Optimization bounds
        bounds = [(-self.constraints.max_thrust, self.constraints.max_thrust)] * len(initial_params)

        try:
            # Optimize using L-BFGS-B
            result = minimize(
                objective,
                initial_params,
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 100, 'disp': False}
            )

            if result.success:
                # Generate final trajectory
                optimal_thrust_profile = create_thrust_profile(result.x)
                optimal_mass_profile = create_mass_profile(1000.0)

                trajectory = self.propagate_trajectory(
                    initial_state, optimal_thrust_profile, optimal_mass_profile,
                    (0, mission_duration), num_points=100
                )

                logger.info(f"Gradient descent optimization succeeded, cost: {result.fun:.2f}")
                return trajectory
            else:
                logger.warning("Gradient descent optimization failed")
                return []

        except Exception as e:
            logger.error(f"Gradient descent optimization error: {e}")
            return []

    def optimize_genetic_algorithm(self,
                                 initial_state: np.ndarray,
                                 target_position: np.ndarray,
                                 target_velocity: np.ndarray,
                                 mission_duration: float) -> List[TrajectoryPoint]:
        """Genetic algorithm trajectory optimization."""

        def create_thrust_profile(params: np.ndarray) -> Callable[[float], np.ndarray]:
            """Create piecewise linear thrust profile from GA parameters."""
            num_segments = len(params) // 3
            thrust_points = params.reshape(num_segments, 3)

            def thrust_profile(t: float) -> np.ndarray:
                t_norm = t / mission_duration
                segment_idx = min(int(t_norm * (num_segments - 1)), num_segments - 2)

                # Linear interpolation between thrust points
                alpha = (t_norm * (num_segments - 1)) - segment_idx
                thrust = (1 - alpha) * thrust_points[segment_idx] + alpha * thrust_points[segment_idx + 1]

                # Apply thrust limits
                thrust_mag = np.linalg.norm(thrust)
                if thrust_mag > self.constraints.max_thrust:
                    thrust = thrust * (self.constraints.max_thrust / thrust_mag)

                return thrust

            return thrust_profile

        def objective(params: np.ndarray) -> float:
            """Objective function for genetic algorithm."""
            thrust_profile = create_thrust_profile(params)
            mass_profile = lambda t: max(1000.0 - 0.1 * t, 100.0)  # Simple mass model

            trajectory = self.propagate_trajectory(
                initial_state, thrust_profile, mass_profile,
                (0, mission_duration), num_points=30
            )

            return self.evaluate_trajectory_cost(trajectory, target_position, target_velocity)

        # Genetic algorithm parameters
        num_segments = 6  # Piecewise linear segments
        param_dim = num_segments * 3  # 3D thrust at each segment

        bounds = [(-self.constraints.max_thrust, self.constraints.max_thrust)] * param_dim

        try:
            # Run differential evolution (genetic algorithm variant)
            result = differential_evolution(
                objective,
                bounds,
                maxiter=50,
                popsize=15,
                seed=42,
                disp=False,
                workers=1  # Single worker for stability
            )

            if result.success:
                # Generate final trajectory
                optimal_thrust_profile = create_thrust_profile(result.x)
                optimal_mass_profile = lambda t: max(1000.0 - 0.1 * t, 100.0)

                trajectory = self.propagate_trajectory(
                    initial_state, optimal_thrust_profile, optimal_mass_profile,
                    (0, mission_duration), num_points=100
                )

                logger.info(f"Genetic algorithm optimization succeeded, cost: {result.fun:.2f}")
                return trajectory
            else:
                logger.warning("Genetic algorithm optimization failed")
                return []

        except Exception as e:
            logger.error(f"Genetic algorithm optimization error: {e}")
            return []

    def optimize_neural_network(self,
                              initial_state: np.ndarray,
                              target_position: np.ndarray,
                              target_velocity: np.ndarray,
                              mission_duration: float) -> List[TrajectoryPoint]:
        """Neural network-based trajectory optimization."""

        if self.neural_optimizer is None:
            self.set_neural_optimizer()

        try:
            # Prepare input for neural network
            state_diff = target_position - initial_state[:3]
            velocity_diff = target_velocity - initial_state[3:]

            # Normalize inputs
            state_norm = state_diff / 1000.0  # Normalize by 1km
            velocity_norm = velocity_diff / 100.0  # Normalize by 100 m/s
            duration_norm = mission_duration / 3600.0  # Normalize by 1 hour

            neural_input = torch.FloatTensor(np.concatenate([
                initial_state[:3] / 1000.0,  # Position
                initial_state[3:] / 100.0,   # Velocity
                state_norm,                   # Position difference
                velocity_norm,                # Velocity difference
                [duration_norm, 0, 0]        # Duration and padding
            ]))

            # Get neural network prediction
            with torch.no_grad():
                neural_output = self.neural_optimizer(neural_input.unsqueeze(0)).squeeze(0)

            # Convert neural output to thrust profile parameters
            thrust_coeffs = neural_output.numpy() * self.constraints.max_thrust

            def neural_thrust_profile(t: float) -> np.ndarray:
                """Neural network-generated thrust profile."""
                t_norm = t / mission_duration

                # Use first 3 outputs as constant thrust, next 3 as time-varying
                base_thrust = thrust_coeffs[:3]
                time_thrust = thrust_coeffs[3:] * np.sin(2 * np.pi * t_norm)

                thrust = base_thrust + time_thrust

                # Apply constraints
                thrust_mag = np.linalg.norm(thrust)
                if thrust_mag > self.constraints.max_thrust:
                    thrust = thrust * (self.constraints.max_thrust / thrust_mag)

                return thrust

            # Generate trajectory
            mass_profile = lambda t: max(1000.0 - 0.05 * t, 200.0)

            trajectory = self.propagate_trajectory(
                initial_state, neural_thrust_profile, mass_profile,
                (0, mission_duration), num_points=100
            )

            if trajectory:
                cost = self.evaluate_trajectory_cost(trajectory, target_position, target_velocity)
                logger.info(f"Neural network optimization completed, cost: {cost:.2f}")
            else:
                logger.warning("Neural network optimization failed to generate trajectory")

            return trajectory

        except Exception as e:
            logger.error(f"Neural network optimization error: {e}")
            return []

    def optimize_hybrid_approach(self,
                                initial_state: np.ndarray,
                                target_position: np.ndarray,
                                target_velocity: np.ndarray,
                                mission_duration: float) -> List[TrajectoryPoint]:
        """Hybrid optimization combining multiple methods."""

        logger.info("Starting hybrid optimization approach")

        # Run multiple optimization methods in parallel
        optimization_tasks = []

        # Method 1: Gradient descent
        task1 = self.executor.submit(
            self.optimize_gradient_descent,
            initial_state, target_position, target_velocity, mission_duration
        )
        optimization_tasks.append(("gradient_descent", task1))

        # Method 2: Genetic algorithm
        task2 = self.executor.submit(
            self.optimize_genetic_algorithm,
            initial_state, target_position, target_velocity, mission_duration
        )
        optimization_tasks.append(("genetic_algorithm", task2))

        # Method 3: Neural network (if available)
        if self.neural_optimizer is not None:
            task3 = self.executor.submit(
                self.optimize_neural_network,
                initial_state, target_position, target_velocity, mission_duration
            )
            optimization_tasks.append(("neural_network", task3))

        # Collect results
        best_trajectory = None
        best_cost = float('inf')
        best_method = None

        for method_name, task in optimization_tasks:
            try:
                trajectory = task.result(timeout=60)  # 60 second timeout per method

                if trajectory:
                    cost = self.evaluate_trajectory_cost(
                        trajectory, target_position, target_velocity
                    )

                    if cost < best_cost:
                        best_cost = cost
                        best_trajectory = trajectory
                        best_method = method_name

                    logger.info(f"Method {method_name}: cost = {cost:.2f}")
                else:
                    logger.warning(f"Method {method_name} failed to generate trajectory")

            except Exception as e:
                logger.error(f"Method {method_name} error: {e}")

        if best_trajectory:
            logger.info(f"Hybrid optimization completed. Best method: {best_method}, cost: {best_cost:.2f}")
        else:
            logger.error("All optimization methods failed")

        return best_trajectory or []

    def optimize_trajectory(self,
                          initial_state: np.ndarray,
                          target_position: np.ndarray,
                          target_velocity: np.ndarray,
                          mission_duration: float) -> List[TrajectoryPoint]:
        """Main trajectory optimization interface."""

        start_time = time.time()

        logger.info(f"Starting trajectory optimization using {self.method.value}")
        logger.info(f"Initial position: {initial_state[:3]}")
        logger.info(f"Target position: {target_position}")
        logger.info(f"Mission duration: {mission_duration:.1f}s")

        # Select optimization method
        trajectory = []

        try:
            if self.method == OptimizationMethod.GRADIENT_DESCENT:
                trajectory = self.optimize_gradient_descent(
                    initial_state, target_position, target_velocity, mission_duration
                )
            elif self.method == OptimizationMethod.GENETIC_ALGORITHM:
                trajectory = self.optimize_genetic_algorithm(
                    initial_state, target_position, target_velocity, mission_duration
                )
            elif self.method == OptimizationMethod.NEURAL_OPTIMIZER:
                trajectory = self.optimize_neural_network(
                    initial_state, target_position, target_velocity, mission_duration
                )
            elif self.method == OptimizationMethod.HYBRID_APPROACH:
                trajectory = self.optimize_hybrid_approach(
                    initial_state, target_position, target_velocity, mission_duration
                )
            else:
                logger.error(f"Unknown optimization method: {self.method}")

        except Exception as e:
            logger.error(f"Trajectory optimization failed: {e}")
            trajectory = []

        optimization_time = time.time() - start_time

        # Update optimization history
        with self.optimization_lock:
            if trajectory:
                cost = self.evaluate_trajectory_cost(trajectory, target_position, target_velocity)

                self.optimization_history.append({
                    'method': self.method.value,
                    'cost': cost,
                    'optimization_time': optimization_time,
                    'success': True,
                    'trajectory_points': len(trajectory)
                })

                if cost < self.best_cost:
                    self.best_cost = cost
                    self.best_trajectory = trajectory.copy()

                logger.info(f"Optimization completed in {optimization_time:.2f}s, cost: {cost:.2f}")
            else:
                self.optimization_history.append({
                    'method': self.method.value,
                    'cost': float('inf'),
                    'optimization_time': optimization_time,
                    'success': False,
                    'trajectory_points': 0
                })
                logger.error("Optimization failed to produce valid trajectory")

        return trajectory

    def real_time_reoptimize(self,
                           current_state: np.ndarray,
                           target_position: np.ndarray,
                           target_velocity: np.ndarray,
                           remaining_time: float,
                           disturbances: Optional[np.ndarray] = None) -> List[TrajectoryPoint]:
        """Real-time trajectory reoptimization for dynamic conditions."""

        logger.info("Performing real-time trajectory reoptimization")

        # Account for disturbances
        if disturbances is not None:
            current_state = current_state.copy()
            current_state[3:] += disturbances  # Add velocity disturbances

        # Use faster optimization method for real-time
        original_method = self.method
        self.method = OptimizationMethod.NEURAL_OPTIMIZER  # Fastest method

        try:
            new_trajectory = self.optimize_trajectory(
                current_state, target_position, target_velocity, remaining_time
            )
        finally:
            self.method = original_method  # Restore original method

        return new_trajectory

    def validate_trajectory(self, trajectory: List[TrajectoryPoint]) -> Dict[str, Any]:
        """Comprehensive trajectory validation."""

        validation_results = {
            'valid': True,
            'violations': [],
            'warnings': [],
            'metrics': {}
        }

        if not trajectory:
            validation_results['valid'] = False
            validation_results['violations'].append("Empty trajectory")
            return validation_results

        try:
            # Check constraints
            max_thrust = max(np.linalg.norm(point.thrust) for point in trajectory)
            max_velocity = max(np.linalg.norm(point.velocity) for point in trajectory)
            total_fuel = trajectory[-1].fuel_consumed
            mission_time = trajectory[-1].time

            # Thrust constraint
            if max_thrust > self.constraints.max_thrust * 1.01:  # 1% tolerance
                validation_results['valid'] = False
                validation_results['violations'].append(
                    f"Maximum thrust exceeded: {max_thrust:.1f} > {self.constraints.max_thrust}"
                )

            # Velocity constraint
            if max_velocity > self.constraints.velocity_limit * 1.01:
                validation_results['valid'] = False
                validation_results['violations'].append(
                    f"Maximum velocity exceeded: {max_velocity:.1f} > {self.constraints.velocity_limit}"
                )

            # Fuel constraint
            if total_fuel > self.constraints.fuel_limit * 1.01:
                validation_results['valid'] = False
                validation_results['violations'].append(
                    f"Fuel limit exceeded: {total_fuel:.1f} > {self.constraints.fuel_limit}"
                )

            # Time constraint
            if mission_time > self.constraints.time_limit * 1.01:
                validation_results['warnings'].append(
                    f"Mission time extended: {mission_time:.1f} > {self.constraints.time_limit}"
                )

            # Collision detection
            min_distance = float('inf')
            for point in trajectory:
                distance = np.linalg.norm(point.position)
                min_distance = min(min_distance, distance)

            if min_distance < self.constraints.collision_radius:
                validation_results['valid'] = False
                validation_results['violations'].append(
                    f"Collision risk: minimum distance {min_distance:.1f} < {self.constraints.collision_radius}"
                )

            # Calculate trajectory metrics
            validation_results['metrics'] = {
                'max_thrust': max_thrust,
                'max_velocity': max_velocity,
                'total_fuel': total_fuel,
                'mission_time': mission_time,
                'min_distance': min_distance,
                'trajectory_length': len(trajectory)
            }

        except Exception as e:
            validation_results['valid'] = False
            validation_results['violations'].append(f"Validation error: {e}")

        return validation_results

    def export_trajectory(self, trajectory: List[TrajectoryPoint],
                         filename: str, format: str = 'json') -> bool:
        """Export trajectory to file in various formats."""

        if not trajectory:
            logger.error("Cannot export empty trajectory")
            return False

        try:
            if format == 'json':
                data = {
                    'metadata': {
                        'optimization_method': self.method.value,
                        'constraints': {
                            'max_thrust': self.constraints.max_thrust,
                            'fuel_limit': self.constraints.fuel_limit,
                            'time_limit': self.constraints.time_limit
                        },
                        'num_points': len(trajectory)
                    },
                    'trajectory': [
                        {
                            'time': point.time,
                            'position': point.position.tolist(),
                            'velocity': point.velocity.tolist(),
                            'thrust': point.thrust.tolist(),
                            'mass': point.mass,
                            'fuel_consumed': point.fuel_consumed
                        }
                        for point in trajectory
                    ]
                }

                with open(filename, 'w') as f:
                    json.dump(data, f, indent=2)

            elif format == 'csv':
                import csv
                with open(filename, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'time', 'pos_x', 'pos_y', 'pos_z',
                        'vel_x', 'vel_y', 'vel_z',
                        'thrust_x', 'thrust_y', 'thrust_z',
                        'mass', 'fuel_consumed'
                    ])

                    for point in trajectory:
                        writer.writerow([
                            point.time,
                            point.position[0], point.position[1], point.position[2],
                            point.velocity[0], point.velocity[1], point.velocity[2],
                            point.thrust[0], point.thrust[1], point.thrust[2],
                            point.mass, point.fuel_consumed
                        ])

            else:
                logger.error(f"Unsupported export format: {format}")
                return False

            logger.info(f"Trajectory exported to {filename}")
            return True

        except Exception as e:
            logger.error(f"Failed to export trajectory: {e}")
            return False

    def visualize_trajectory(self, trajectory: List[TrajectoryPoint],
                           target_position: Optional[np.ndarray] = None,
                           save_path: Optional[str] = None) -> bool:
        """Generate 3D visualization of trajectory."""

        if not trajectory:
            logger.error("Cannot visualize empty trajectory")
            return False

        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D

            fig = plt.figure(figsize=(15, 10))

            # 3D trajectory plot
            ax1 = fig.add_subplot(221, projection='3d')
            positions = np.array([point.position for point in trajectory])
            ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, label='Trajectory')
            ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 2], c='green', s=100, label='Start')
            ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], c='red', s=100, label='End')

            if target_position is not None:
                ax1.scatter(target_position[0], target_position[1], target_position[2],
                           c='orange', s=150, marker='*', label='Target')

            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title('3D Trajectory')
            ax1.legend()

            # Thrust profile
            ax2 = fig.add_subplot(222)
            times = [point.time for point in trajectory]
            thrust_mags = [np.linalg.norm(point.thrust) for point in trajectory]
            ax2.plot(times, thrust_mags, 'r-', linewidth=2)
            ax2.axhline(y=self.constraints.max_thrust, color='red', linestyle='--', alpha=0.5, label='Max Thrust')
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Thrust Magnitude (N)')
            ax2.set_title('Thrust Profile')
            ax2.grid(True)
            ax2.legend()

            # Velocity profile
            ax3 = fig.add_subplot(223)
            velocities = np.array([point.velocity for point in trajectory])
            velocity_mags = [np.linalg.norm(vel) for vel in velocities]
            ax3.plot(times, velocity_mags, 'g-', linewidth=2)
            ax3.axhline(y=self.constraints.velocity_limit, color='red', linestyle='--', alpha=0.5, label='Max Velocity')
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Velocity Magnitude (m/s)')
            ax3.set_title('Velocity Profile')
            ax3.grid(True)
            ax3.legend()

            # Fuel consumption
            ax4 = fig.add_subplot(224)
            fuel_consumed = [point.fuel_consumed for point in trajectory]
            ax4.plot(times, fuel_consumed, 'm-', linewidth=2)
            ax4.axhline(y=self.constraints.fuel_limit, color='red', linestyle='--', alpha=0.5, label='Fuel Limit')
            ax4.set_xlabel('Time (s)')
            ax4.set_ylabel('Fuel Consumed (kg)')
            ax4.set_title('Fuel Consumption')
            ax4.grid(True)
            ax4.legend()

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Trajectory visualization saved to {save_path}")
            else:
                plt.show()

            return True

        except Exception as e:
            logger.error(f"Trajectory visualization failed: {e}")
            return False

    def get_optimization_statistics(self) -> Dict[str, Any]:
        """Get comprehensive optimization statistics."""

        if not self.optimization_history:
            return {'message': 'No optimization history available'}

        successful_runs = [run for run in self.optimization_history if run['success']]

        if not successful_runs:
            return {'message': 'No successful optimizations recorded'}

        costs = [run['cost'] for run in successful_runs]
        times = [run['optimization_time'] for run in successful_runs]

        stats = {
            'total_optimizations': len(self.optimization_history),
            'successful_optimizations': len(successful_runs),
            'success_rate': len(successful_runs) / len(self.optimization_history),
            'best_cost': min(costs),
            'average_cost': np.mean(costs),
            'worst_cost': max(costs),
            'average_optimization_time': np.mean(times),
            'fastest_optimization': min(times),
            'slowest_optimization': max(times),
            'cost_std': np.std(costs),
            'time_std': np.std(times)
        }

        # Method-specific statistics
        methods = {}
        for run in successful_runs:
            method = run['method']
            if method not in methods:
                methods[method] = {'costs': [], 'times': []}
            methods[method]['costs'].append(run['cost'])
            methods[method]['times'].append(run['optimization_time'])

        method_stats = {}
        for method, data in methods.items():
            method_stats[method] = {
                'count': len(data['costs']),
                'average_cost': np.mean(data['costs']),
                'average_time': np.mean(data['times']),
                'best_cost': min(data['costs']),
                'success_rate': len(data['costs']) / sum(1 for run in self.optimization_history if run['method'] == method)
            }

        stats['method_statistics'] = method_stats

        return stats

    def cleanup(self):
        """Cleanup resources."""
        if self.executor:
            self.executor.shutdown(wait=True)
            logger.info("Trajectory optimizer resources cleaned up")


# Utility functions for trajectory analysis
def analyze_trajectory_efficiency(trajectory: List[TrajectoryPoint]) -> Dict[str, float]:
    """Analyze trajectory efficiency metrics."""

    if not trajectory:
        return {}

    try:
        total_distance = 0.0
        total_delta_v = 0.0

        for i in range(1, len(trajectory)):
            # Distance traveled
            position_delta = trajectory[i].position - trajectory[i-1].position
            total_distance += np.linalg.norm(position_delta)

            # Delta-V calculation
            velocity_delta = trajectory[i].velocity - trajectory[i-1].velocity
            total_delta_v += np.linalg.norm(velocity_delta)

        # Efficiency metrics
        straight_line_distance = np.linalg.norm(
            trajectory[-1].position - trajectory[0].position
        )

        efficiency = {
            'total_distance': total_distance,
            'straight_line_distance': straight_line_distance,
            'path_efficiency': straight_line_distance / total_distance if total_distance > 0 else 0,
            'total_delta_v': total_delta_v,
            'fuel_efficiency': total_delta_v / trajectory[-1].fuel_consumed if trajectory[-1].fuel_consumed > 0 else 0,
            'mission_duration': trajectory[-1].time,
            'average_velocity': total_distance / trajectory[-1].time if trajectory[-1].time > 0 else 0
        }

        return efficiency

    except Exception as e:
        logger.error(f"Trajectory efficiency analysis failed: {e}")
        return {}


def compare_trajectories(trajectories: Dict[str, List[TrajectoryPoint]],
                        target_position: np.ndarray,
                        target_velocity: np.ndarray) -> Dict[str, Any]:
    """Compare multiple trajectories and rank them."""

    comparison_results = {}

    for name, trajectory in trajectories.items():
        if not trajectory:
            continue

        try:
            # Calculate metrics
            final_point = trajectory[-1]
            position_error = np.linalg.norm(final_point.position - target_position)
            velocity_error = np.linalg.norm(final_point.velocity - target_velocity)

            efficiency = analyze_trajectory_efficiency(trajectory)

            comparison_results[name] = {
                'position_accuracy': position_error,
                'velocity_accuracy': velocity_error,
                'fuel_consumed': final_point.fuel_consumed,
                'mission_time': final_point.time,
                'path_efficiency': efficiency.get('path_efficiency', 0),
                'total_distance': efficiency.get('total_distance', 0),
                'total_delta_v': efficiency.get('total_delta_v', 0),
                'trajectory_points': len(trajectory)
            }

        except Exception as e:
            logger.error(f"Failed to analyze trajectory {name}: {e}")
            comparison_results[name] = {'error': str(e)}

    # Rank trajectories by composite score
    ranking = []
    for name, metrics in comparison_results.items():
        if 'error' not in metrics:
            # Composite score (lower is better)
            score = (metrics['position_accuracy'] +
                    metrics['velocity_accuracy'] * 0.1 +
                    metrics['fuel_consumed'] * 0.01 +
                    metrics['mission_time'] * 0.0001 +
                    (1 - metrics['path_efficiency']) * 100)

            ranking.append((name, score, metrics))

    # Sort by score (ascending)
    ranking.sort(key=lambda x: x[1])

    return {
        'detailed_results': comparison_results,
        'ranking': [(name, score) for name, score, _ in ranking],
        'best_trajectory': ranking[0][0] if ranking else None,
        'best_metrics': ranking[0][2] if ranking else None
    }


if __name__ == "__main__":
    # Example usage and testing
    import os

    # Test trajectory optimizer
    optimizer = TrajectoryOptimizer(method=OptimizationMethod.HYBRID_APPROACH)

    # Example mission scenario
    initial_state = np.array([1000.0, 500.0, 200.0, 10.0, 5.0, 2.0])  # [pos, vel]
    target_position = np.array([0.0, 0.0, 0.0])  # Dock at origin
    target_velocity = np.array([0.0, 0.0, 0.0])  # Zero relative velocity
    mission_duration = 300.0  # 5 minutes

    print("🚀 Testing Trajectory Optimizer")
    print("=" * 50)

    # Optimize trajectory
    trajectory = optimizer.optimize_trajectory(
        initial_state, target_position, target_velocity, mission_duration
    )

    if trajectory:
        # Validate trajectory
        validation = optimizer.validate_trajectory(trajectory)
        print(f"\n✅ Trajectory Validation: {'PASSED' if validation['valid'] else 'FAILED'}")

        if validation['violations']:
            print("⚠️  Violations:", validation['violations'])
        if validation['warnings']:
            print("⚠️  Warnings:", validation['warnings'])

        print(f"\n📊 Trajectory Metrics:")
        for key, value in validation['metrics'].items():
            print(f"  {key}: {value:.2f}")

        # Analyze efficiency
        efficiency = analyze_trajectory_efficiency(trajectory)
        print(f"\n⚡ Efficiency Analysis:")
        for key, value in efficiency.items():
            print(f"  {key}: {value:.2f}")

        # Export trajectory
        export_success = optimizer.export_trajectory(trajectory, "test_trajectory.json")
        print(f"\n💾 Export Success: {export_success}")

        # Get optimization statistics
        stats = optimizer.get_optimization_statistics()
        print(f"\n📈 Optimization Statistics:")
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for subkey, subvalue in value.items():
                    print(f"    {subkey}: {subvalue}")
            else:
                print(f"  {key}: {value}")

    else:
        print("❌ Trajectory optimization failed")

    # Cleanup
    optimizer.cleanup()
    print("\n🧹 Cleanup completed")
