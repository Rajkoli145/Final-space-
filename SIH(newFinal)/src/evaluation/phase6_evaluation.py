#!/usr/bin/env python3
"""
Phase 6 Model Evaluation and Benchmarking System
Spacecraft Docking AI Comprehensive Performance Analysis

This module provides comprehensive evaluation and benchmarking capabilities for Phase 6:
- Performance comparison against baseline controllers
- Success rate analysis across multiple scenarios
- Fuel efficiency and time performance metrics
- Robustness evaluation under disturbances
- Statistical significance testing
- Comprehensive reporting and visualization

Part of Phase 6: Integration & Testing
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import logging
import time
import json
import os
import pickle
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from collections import defaultdict
import warnings
from scipy import stats
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import concurrent.futures
from contextlib import contextmanager

# Suppress matplotlib warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

try:
    from ..interfaces.universal_adapter import UniversalSimulationAdapter, create_universal_adapter
    from ..interfaces.realtime_inference import RealTimeInferencePipeline, InferenceConfig, create_inference_pipeline
    from ..interfaces.base_interface import SpacecraftAction, SpacecraftObservation
    from ..environments.spacecraft_docking_env import SpacecraftDockingEnv, create_spacecraft_env
except ImportError as e:
    print(f"Import warning: {e}")


class ControllerType(Enum):
    """Types of controllers for comparison."""
    AI_AGENT = "ai_agent"
    PID_CONTROLLER = "pid_controller"
    PROPORTIONAL = "proportional"
    RANDOM = "random"
    HUMAN_BASELINE = "human_baseline"


class EvaluationMetric(Enum):
    """Evaluation metrics."""
    SUCCESS_RATE = "success_rate"
    FUEL_EFFICIENCY = "fuel_efficiency"
    TIME_TO_DOCK = "time_to_dock"
    TRAJECTORY_SMOOTHNESS = "trajectory_smoothness"
    SAFETY_SCORE = "safety_score"
    ROBUSTNESS_SCORE = "robustness_score"


@dataclass
class EvaluationScenario:
    """Configuration for evaluation scenario."""
    name: str
    difficulty: str
    initial_distance_range: Tuple[float, float]
    initial_velocity_range: Tuple[float, float]
    fuel_level_range: Tuple[float, float]
    disturbances: List[str]
    max_episode_steps: int
    success_threshold: float = 1.0  # meters
    num_episodes: int = 100


@dataclass
class EpisodeResult:
    """Results from a single episode."""
    episode_id: int
    scenario_name: str
    controller_type: ControllerType
    success: bool
    final_distance: float
    time_to_dock: float
    fuel_used: float
    total_reward: float
    trajectory_length: float
    safety_violations: int
    collision_risk_max: float
    inference_time_avg: float
    actions_taken: List[SpacecraftAction]
    observations: List[SpacecraftObservation]
    rewards: List[float]
    metadata: Dict[str, Any]


@dataclass
class ControllerPerformance:
    """Performance summary for a controller."""
    controller_type: ControllerType
    scenario_name: str
    num_episodes: int
    success_rate: float
    avg_time_to_dock: float
    std_time_to_dock: float
    avg_fuel_efficiency: float
    std_fuel_efficiency: float
    avg_trajectory_smoothness: float
    avg_safety_score: float
    avg_inference_time: float
    total_safety_violations: int
    performance_metrics: Dict[str, float]


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    timestamp: str
    scenarios: List[str]
    controllers: List[ControllerType]
    episode_results: List[EpisodeResult]
    controller_performances: List[ControllerPerformance]
    statistical_tests: Dict[str, Dict[str, float]]
    summary_statistics: Dict[str, Any]
    configuration: Dict[str, Any]


class BaselineController:
    """Base class for baseline controllers."""

    def __init__(self, controller_type: ControllerType):
        self.controller_type = controller_type
        self.logger = logging.getLogger(f"{controller_type.value}_controller")

    def get_action(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Get control action for given observation."""
        raise NotImplementedError

    def reset(self):
        """Reset controller state."""
        pass


class PIDController(BaselineController):
    """PID controller for spacecraft docking."""

    def __init__(self):
        super().__init__(ControllerType.PID_CONTROLLER)

        # PID gains
        self.kp_pos = 0.1
        self.ki_pos = 0.01
        self.kd_pos = 0.05

        self.kp_att = 0.2
        self.ki_att = 0.02
        self.kd_att = 0.1

        # State variables
        self.pos_error_integral = np.zeros(3)
        self.pos_error_prev = np.zeros(3)

        self.att_error_integral = np.zeros(3)
        self.att_error_prev = np.zeros(3)

        self.dt = 0.1  # Assume 10 Hz control

    def reset(self):
        """Reset PID controller state."""
        self.pos_error_integral = np.zeros(3)
        self.pos_error_prev = np.zeros(3)
        self.att_error_integral = np.zeros(3)
        self.att_error_prev = np.zeros(3)

    def get_action(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """PID control action."""
        # Position control
        pos_error = observation.target_position - observation.position
        self.pos_error_integral += pos_error * self.dt
        pos_error_derivative = (pos_error - self.pos_error_prev) / self.dt

        thrust_command = (
            self.kp_pos * pos_error +
            self.ki_pos * self.pos_error_integral +
            self.kd_pos * pos_error_derivative
        )

        # Limit thrust
        thrust_magnitude = np.linalg.norm(thrust_command)
        if thrust_magnitude > 1.0:
            thrust_command = thrust_command / thrust_magnitude

        # Attitude control (simple damping)
        torque_command = -self.kp_att * observation.angular_velocity

        # Limit torque
        torque_magnitude = np.linalg.norm(torque_command)
        if torque_magnitude > 1.0:
            torque_command = torque_command / torque_magnitude

        self.pos_error_prev = pos_error

        return SpacecraftAction(
            thrust_command=thrust_command,
            torque_command=torque_command
        )


class ProportionalController(BaselineController):
    """Simple proportional controller."""

    def __init__(self):
        super().__init__(ControllerType.PROPORTIONAL)
        self.kp_pos = 0.05
        self.kp_vel = 0.1

    def get_action(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Proportional control action."""
        # Calculate desired velocity toward target
        distance = observation.distance_to_target

        if distance > 10.0:
            # Far away - move toward target
            desired_velocity = (observation.target_position - observation.position) / distance * 2.0
        elif distance > 2.0:
            # Medium distance - careful approach
            desired_velocity = (observation.target_position - observation.position) / distance * 0.5
        else:
            # Close - stop
            desired_velocity = np.zeros(3)

        # Velocity error
        velocity_error = desired_velocity - observation.velocity

        # Thrust command
        thrust_command = self.kp_vel * velocity_error

        # Limit thrust
        thrust_magnitude = np.linalg.norm(thrust_command)
        if thrust_magnitude > 1.0:
            thrust_command = thrust_command / thrust_magnitude

        # Simple attitude damping
        torque_command = -0.1 * observation.angular_velocity

        return SpacecraftAction(
            thrust_command=thrust_command,
            torque_command=torque_command
        )


class RandomController(BaselineController):
    """Random controller for comparison."""

    def __init__(self):
        super().__init__(ControllerType.RANDOM)
        self.action_scale = 0.1  # Small random actions

    def get_action(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Random control action."""
        return SpacecraftAction(
            thrust_command=np.random.randn(3) * self.action_scale,
            torque_command=np.random.randn(3) * self.action_scale * 0.5
        )


class PerformanceAnalyzer:
    """Analyzes controller performance metrics."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def calculate_fuel_efficiency(self, actions: List[SpacecraftAction],
                                initial_fuel: float, final_fuel: float) -> float:
        """Calculate fuel efficiency score."""
        fuel_used = initial_fuel - final_fuel

        # Calculate total thrust applied
        total_thrust = sum(np.linalg.norm(action.thrust_command) for action in actions)

        if fuel_used <= 0 or total_thrust <= 0:
            return 0.0

        # Efficiency = useful work / fuel consumed
        # Higher is better
        return total_thrust / fuel_used

    def calculate_trajectory_smoothness(self, actions: List[SpacecraftAction]) -> float:
        """Calculate trajectory smoothness score."""
        if len(actions) < 2:
            return 1.0

        # Calculate action variation
        thrust_changes = []
        for i in range(1, len(actions)):
            thrust_change = np.linalg.norm(
                actions[i].thrust_command - actions[i-1].thrust_command
            )
            thrust_changes.append(thrust_change)

        # Smoothness = 1 / (1 + variance)
        smoothness = 1.0 / (1.0 + np.var(thrust_changes))
        return smoothness

    def calculate_safety_score(self, observations: List[SpacecraftObservation],
                             actions: List[SpacecraftAction]) -> Tuple[float, int]:
        """Calculate safety score and count violations."""
        if not observations:
            return 1.0, 0

        safety_violations = 0
        risk_scores = []

        for obs, action in zip(observations, actions):
            # Check collision risk
            if obs.distance_to_target < 2.0:  # Close approach
                velocity_toward_target = np.dot(
                    obs.velocity,
                    (obs.target_position - obs.position) / obs.distance_to_target
                )

                if velocity_toward_target > 1.0:  # Too fast approach
                    safety_violations += 1

            # Check excessive thrust
            thrust_magnitude = np.linalg.norm(action.thrust_command)
            if thrust_magnitude > 0.8:
                safety_violations += 1

            # Calculate risk score
            distance_risk = max(0, (5.0 - obs.distance_to_target) / 5.0)
            velocity_risk = min(1.0, np.linalg.norm(obs.velocity) / 5.0)
            thrust_risk = min(1.0, thrust_magnitude)

            risk_score = (distance_risk + velocity_risk + thrust_risk) / 3.0
            risk_scores.append(risk_score)

        avg_risk = np.mean(risk_scores) if risk_scores else 0.0
        safety_score = max(0.0, 1.0 - avg_risk)

        return safety_score, safety_violations

    def calculate_robustness_metrics(self, results: List[EpisodeResult]) -> Dict[str, float]:
        """Calculate robustness metrics across episodes."""
        if not results:
            return {}

        success_rates = [r.success for r in results]
        fuel_efficiencies = [r.fuel_used for r in results if r.fuel_used > 0]
        dock_times = [r.time_to_dock for r in results if r.success]

        return {
            'success_rate_mean': np.mean(success_rates),
            'success_rate_std': np.std(success_rates),
            'fuel_efficiency_cv': np.std(fuel_efficiencies) / np.mean(fuel_efficiencies) if fuel_efficiencies else 0,
            'dock_time_cv': np.std(dock_times) / np.mean(dock_times) if dock_times else 0,
            'performance_consistency': 1.0 - np.std([r.total_reward for r in results]) / (np.mean([abs(r.total_reward) for r in results]) + 1e-6)
        }


class StatisticalAnalyzer:
    """Performs statistical analysis and significance testing."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def compare_controllers(self, results_a: List[EpisodeResult],
                          results_b: List[EpisodeResult],
                          metric: str = 'total_reward') -> Dict[str, float]:
        """Compare two controllers statistically."""
        values_a = [getattr(r, metric) for r in results_a]
        values_b = [getattr(r, metric) for r in results_b]

        # T-test
        t_stat, t_p_value = stats.ttest_ind(values_a, values_b)

        # Mann-Whitney U test (non-parametric)
        u_stat, u_p_value = stats.mannwhitneyu(values_a, values_b, alternative='two-sided')

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(values_a) - 1) * np.var(values_a, ddof=1) +
                             (len(values_b) - 1) * np.var(values_b, ddof=1)) /
                            (len(values_a) + len(values_b) - 2))
        cohens_d = (np.mean(values_a) - np.mean(values_b)) / (pooled_std + 1e-8)

        return {
            't_statistic': t_stat,
            't_p_value': t_p_value,
            'mannwhitney_u': u_stat,
            'mannwhitney_p': u_p_value,
            'cohens_d': cohens_d,
            'mean_difference': np.mean(values_a) - np.mean(values_b),
            'significant_at_05': min(t_p_value, u_p_value) < 0.05
        }

    def bootstrap_confidence_interval(self, data: List[float],
                                    statistic: Callable = np.mean,
                                    confidence_level: float = 0.95,
                                    n_bootstrap: int = 1000) -> Tuple[float, float]:
        """Calculate bootstrap confidence interval."""
        bootstrap_stats = []

        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(data, size=len(data), replace=True)
            bootstrap_stats.append(statistic(bootstrap_sample))

        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        ci_lower = np.percentile(bootstrap_stats, lower_percentile)
        ci_upper = np.percentile(bootstrap_stats, upper_percentile)

        return ci_lower, ci_upper


class DisturbanceGenerator:
    """Generates disturbances for robustness testing."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def generate_sensor_noise(self, observation: SpacecraftObservation,
                            noise_level: float = 0.1) -> SpacecraftObservation:
        """Add sensor noise to observation."""
        noisy_obs = SpacecraftObservation(
            position=observation.position + np.random.normal(0, noise_level, 3),
            velocity=observation.velocity + np.random.normal(0, noise_level * 0.1, 3),
            attitude=observation.attitude + np.random.normal(0, noise_level * 0.01, 4),
            angular_velocity=observation.angular_velocity + np.random.normal(0, noise_level * 0.01, 3),
            target_position=observation.target_position,
            distance_to_target=max(0.1, observation.distance_to_target + np.random.normal(0, noise_level)),
            fuel_level=np.clip(observation.fuel_level + np.random.normal(0, noise_level * 0.01), 0, 1),
            solar_panel_efficiency=np.clip(observation.solar_panel_efficiency + np.random.normal(0, noise_level * 0.01), 0, 1),
            communication_quality=np.clip(observation.communication_quality + np.random.normal(0, noise_level * 0.01), 0, 1)
        )

        return noisy_obs

    def generate_thruster_failure(self, action: SpacecraftAction,
                                failure_prob: float = 0.01) -> SpacecraftAction:
        """Simulate thruster failure."""
        if np.random.random() < failure_prob:
            # Random thruster failure
            failed_axis = np.random.randint(0, 3)
            modified_thrust = action.thrust_command.copy()
            modified_thrust[failed_axis] *= 0.5  # 50% thrust loss

            return SpacecraftAction(
                thrust_command=modified_thrust,
                torque_command=action.torque_command
            )

        return action


class ModelEvaluationFramework:
    """Comprehensive model evaluation framework."""

    def __init__(self, output_dir: str = "evaluation_results"):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Analysis components
        self.performance_analyzer = PerformanceAnalyzer()
        self.statistical_analyzer = StatisticalAnalyzer()
        self.disturbance_generator = DisturbanceGenerator()

        # Controllers
        self.controllers = {
            ControllerType.PID_CONTROLLER: PIDController(),
            ControllerType.PROPORTIONAL: ProportionalController(),
            ControllerType.RANDOM: RandomController()
        }

        # Default evaluation scenarios
        self.default_scenarios = [
            EvaluationScenario(
                name="basic_docking",
                difficulty="basic",
                initial_distance_range=(50.0, 100.0),
                initial_velocity_range=(-1.0, 1.0),
                fuel_level_range=(0.8, 1.0),
                disturbances=[],
                max_episode_steps=500,
                num_episodes=50
            ),
            EvaluationScenario(
                name="challenging_docking",
                difficulty="advanced",
                initial_distance_range=(100.0, 200.0),
                initial_velocity_range=(-2.0, 2.0),
                fuel_level_range=(0.5, 1.0),
                disturbances=["sensor_noise"],
                max_episode_steps=1000,
                num_episodes=30
            ),
            EvaluationScenario(
                name="fuel_limited",
                difficulty="advanced",
                initial_distance_range=(80.0, 120.0),
                initial_velocity_range=(-1.0, 1.0),
                fuel_level_range=(0.3, 0.6),
                disturbances=[],
                max_episode_steps=800,
                num_episodes=40
            ),
            EvaluationScenario(
                name="noisy_environment",
                difficulty="intermediate",
                initial_distance_range=(60.0, 100.0),
                initial_velocity_range=(-1.5, 1.5),
                fuel_level_range=(0.7, 1.0),
                disturbances=["sensor_noise", "thruster_failure"],
                max_episode_steps=600,
                num_episodes=50
            )
        ]

    def evaluate_controller(self, controller, scenario: EvaluationScenario,
                          platform: str = "mock") -> List[EpisodeResult]:
        """Evaluate a single controller on a scenario."""
        self.logger.info(f"Evaluating {controller.controller_type.value} on {scenario.name}")

        results = []

        # Create environment
        adapter = create_universal_adapter(platform)

        for episode in range(scenario.num_episodes):
            try:
                # Initialize episode
                scenario_config = self._generate_scenario_config(scenario)
                adapter.initialize_simulation(scenario_config)

                controller.reset()
                observation = adapter.reset_simulation()

                # Episode data
                actions_taken = []
                observations = []
                rewards = []
                safety_violations = 0
                inference_times = []

                initial_fuel = observation.fuel_level
                start_time = time.time()

                # Run episode
                for step in range(scenario.max_episode_steps):
                    # Apply disturbances
                    if "sensor_noise" in scenario.disturbances:
                        observation = self.disturbance_generator.generate_sensor_noise(
                            observation, noise_level=0.05
                        )

                    # Get action
                    inference_start = time.time()
                    action = controller.get_action(observation)
                    inference_time = time.time() - inference_start
                    inference_times.append(inference_time)

                    # Apply disturbances to action
                    if "thruster_failure" in scenario.disturbances:
                        action = self.disturbance_generator.generate_thruster_failure(
                            action, failure_prob=0.005
                        )

                    # Execute action
                    next_observation, reward, done, info = adapter.step_simulation(action)

                    # Store data
                    observations.append(observation)
                    actions_taken.append(action)
                    rewards.append(reward)

                    # Update for next step
                    observation = next_observation

                    if done:
                        break

                # Calculate episode metrics
                episode_time = time.time() - start_time
                final_fuel = observation.fuel_level
                success = info.get('is_docked', False)

                # Calculate performance metrics
                fuel_efficiency = self.performance_analyzer.calculate_fuel_efficiency(
                    actions_taken, initial_fuel, final_fuel
                )

                trajectory_smoothness = self.performance_analyzer.calculate_trajectory_smoothness(
                    actions_taken
                )

                safety_score, safety_violations = self.performance_analyzer.calculate_safety_score(
                    observations, actions_taken
                )

                # Create episode result
                result = EpisodeResult(
                    episode_id=episode,
                    scenario_name=scenario.name,
                    controller_type=controller.controller_type,
                    success=success,
                    final_distance=observation.distance_to_target,
                    time_to_dock=episode_time if success else float('inf'),
                    fuel_used=initial_fuel - final_fuel,
                    total_reward=sum(rewards),
                    trajectory_length=len(actions_taken),
                    safety_violations=safety_violations,
                    collision_risk_max=0.0,  # Would need to track this
                    inference_time_avg=np.mean(inference_times) if inference_times else 0.0,
                    actions_taken=actions_taken,
                    observations=observations,
                    rewards=rewards,
                    metadata={
                        'scenario_config': scenario_config,
                        'fuel_efficiency': fuel_efficiency,
                        'trajectory_smoothness': trajectory_smoothness,
                        'safety_score': safety_score
                    }
                )

                results.append(result)

                if episode % 10 == 0:
                    self.logger.info(f"Episode {episode}/{scenario.num_episodes} completed")

            except Exception as e:
                self.logger.error(f"Episode {episode} failed: {e}")
                continue

        adapter.close_simulation()
        self.logger.info(f"Completed evaluation: {len(results)} episodes")

        return results

    def evaluate_ai_agent(self, model_path: str, scenario: EvaluationScenario,
                         platform: str = "mock") -> List[EpisodeResult]:
        """Evaluate AI agent on a scenario."""
        self.logger.info(f"Evaluating AI agent on {scenario.name}")

        try:
            # Create inference pipeline
            inference_config = InferenceConfig(
                model_path=model_path,
                device="cpu",  # Use CPU for evaluation consistency
                safety_checks=True
            )

            pipeline = create_inference_pipeline(model_path, device="cpu")
            if not pipeline.load_model():
                raise RuntimeError("Failed to load AI model")

            results = []
            adapter = create_universal_adapter(platform)

            for episode in range(scenario.num_episodes):
                try:
                    # Initialize episode
                    scenario_config = self._generate_scenario_config(scenario)
                    adapter.initialize_simulation(scenario_config)

                    observation = adapter.reset_simulation()

                    # Episode data
                    actions_taken = []
                    observations = []
                    rewards = []
                    inference_times = []

                    initial_fuel = observation.fuel_level
                    start_time = time.time()

                    # Run episode
                    for step in range(scenario.max_episode_steps):
                        # Apply disturbances
                        if "sensor_noise" in scenario.disturbances:
                            observation = self.disturbance_generator.generate_sensor_noise(
                                observation, noise_level=0.05
                            )

                        # Get action from AI
                        inference_start = time.time()
                        action = pipeline.predict(observation)
                        inference_time = time.time() - inference_start
                        inference_times.append(inference_time)

                        # Apply disturbances to action
                        if "thruster_failure" in scenario.disturbances:
                            action = self.disturbance_generator.generate_thruster_failure(
                                action, failure_prob=0.005
                            )

                        # Execute action
                        next_observation, reward, done, info = adapter.step_simulation(action)

                        # Store data
                        observations.append(observation)
                        actions_taken.append(action)
                        rewards.append(reward)

                        # Update for next step
                        observation = next_observation

                        if done:
                            break

                    # Calculate episode metrics
                    episode_time = time.time() - start_time
                    final_fuel = observation.fuel_level
                    success = info.get('is_docked', False)

                    # Calculate performance metrics
                    fuel_efficiency = self.performance_analyzer.calculate_fuel_efficiency(
                        actions_taken, initial_fuel, final_fuel
                    )

                    trajectory_smoothness = self.performance_analyzer.calculate_trajectory_smoothness(
                        actions_taken
                    )

                    safety_score, safety_violations = self.performance_analyzer.calculate_safety_score(
                        observations, actions_taken
                    )

                    # Create episode result
                    result = EpisodeResult(
                        episode_id=episode,
                        scenario_name=scenario.name,
                        controller_type=ControllerType.AI_AGENT,
                        success=success,
                        final_distance=observation.distance_to_target,
                        time_to_dock=episode_time if success else float('inf'),
                        fuel_used=initial_fuel - final_fuel,
                        total_reward=sum(rewards),
                        trajectory_length=len(actions_taken),
                        safety_violations=safety_violations,
                        collision_risk_max=0.0,
                        inference_time_avg=np.mean(inference_times) if inference_times else 0.0,
                        actions_taken=actions_taken,
                        observations=observations,
                        rewards=rewards,
                        metadata={
                            'scenario_config': scenario_config,
                            'fuel_efficiency': fuel_efficiency,
                            'trajectory_smoothness': trajectory_smoothness,
                            'safety_score': safety_score
                        }
                    )

                    results.append(result)

                    if episode % 10 == 0:
                        self.logger.info(f"AI Agent Episode {episode}/{scenario.num_episodes} completed")

                except Exception as e:
                    self.logger.error(f"AI Agent Episode {episode} failed: {e}")
                    continue

            adapter.close_simulation()

        except Exception as e:
            self.logger.error(f"AI agent evaluation failed: {e}")
            return []

        return results

    def run_comprehensive_benchmark(self, model_path: Optional[str] = None,
                                  scenarios: Optional[List[EvaluationScenario]] = None,
                                  platform: str = "mock") -> BenchmarkResults:
        """Run comprehensive benchmark across all controllers and scenarios."""
        self.logger.info("Starting comprehensive benchmark")

        scenarios = scenarios or self.default_scenarios
        all_results = []
        controller_performances = []

        # Evaluate baseline controllers
        for controller_type, controller in self.controllers.items():
            for scenario in scenarios:
                results = self.evaluate_controller(controller, scenario, platform)
                all_results.extend(results)

                # Calculate performance summary
                performance = self._calculate_controller_performance(results, controller_type, scenario.name)
                controller_performances.append(performance)

        # Evaluate AI agent if model provided
        if model_path and os.path.exists(model_path):
            for scenario in scenarios:
                results = self.evaluate_ai_agent(model_path, scenario, platform)
                all_results.extend(results)

                # Calculate performance summary
                performance = self._calculate_controller_performance(results, ControllerType.AI_AGENT, scenario.name)
                controller_performances.append(performance)

        # Statistical analysis
        statistical_tests = self._perform_statistical_analysis(all_results)

        # Summary statistics
        summary_stats = self._calculate_summary_statistics(all_results)

        # Create benchmark results
        benchmark_results = BenchmarkResults(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            scenarios=[s.name for s in scenarios],
            controllers=list(set([r.controller_type for r in all_results])),
            episode_results=all_results,
            controller_performances=controller_performances,
            statistical_tests=statistical_tests,
            summary_statistics=summary_stats,
            configuration={
                'platform': platform,
                'model_path': model_path,
                'num_scenarios': len(scenarios),
                'total_episodes': len(all_results)
            }
        )

        # Save results
        self._save_benchmark_results(benchmark_results)

        self.logger.info("Comprehensive benchmark completed")
        return benchmark_results

    def _generate_scenario_config(self, scenario: EvaluationScenario) -> Dict[str, Any]:
        """Generate random scenario configuration within specified ranges."""
        return {
            'initial_distance': np.random.uniform(*scenario.initial_distance_range),
            'initial_velocity': np.random.uniform(*scenario.initial_velocity_range, size=3),
            'initial_fuel': np.random.uniform(*scenario.fuel_level_range),
            'difficulty': scenario.difficulty,
            'max_episode_steps': scenario.max_episode_steps
        }

    def _calculate_controller_performance(self, results: List[EpisodeResult],
                                        controller_type: ControllerType,
                                        scenario_name: str) -> ControllerPerformance:
        """Calculate performance summary for a controller."""
        if not results:
            return ControllerPerformance(
                controller_type=controller_type,
                scenario_name=scenario_name,
                num_episodes=0,
                success_rate=0.0,
                avg_time_to_dock=float('inf'),
                std_time_to_dock=0.0,
                avg_fuel_efficiency=0.0,
                std_fuel_efficiency=0.0,
                avg_trajectory_smoothness=0.0,
                avg_safety_score=0.0,
                avg_inference_time=0.0,
                total_safety_violations=0,
                performance_metrics={}
            )

        # Calculate metrics
        successes = [r.success for r in results]
        success_rate = np.mean(successes)

        successful_results = [r for r in results if r.success]
        dock_times = [r.time_to_dock for r in successful_results]

        fuel_efficiencies = [r.metadata.get('fuel_efficiency', 0) for r in results]
        trajectory_smoothness = [r.metadata.get('trajectory_smoothness', 0) for r in results]
        safety_scores = [r.metadata.get('safety_score', 0) for r in results]
        inference_times = [r.inference_time_avg for r in results]

        performance = ControllerPerformance(
            controller_type=controller_type,
            scenario_name=scenario_name,
            num_episodes=len(results),
            success_rate=success_rate,
            avg_time_to_dock=np.mean(dock_times) if dock_times else float('inf'),
            std_time_to_dock=np.std(dock_times) if dock_times else 0.0,
            avg_fuel_efficiency=np.mean(fuel_efficiencies) if fuel_efficiencies else 0.0,
            std_fuel_efficiency=np.std(fuel_efficiencies) if fuel_efficiencies else 0.0,
            avg_trajectory_smoothness=np.mean(trajectory_smoothness) if trajectory_smoothness else 0.0,
            avg_safety_score=np.mean(safety_scores) if safety_scores else 0.0,
            avg_inference_time=np.mean(inference_times) if inference_times else 0.0,
            total_safety_violations=sum(r.safety_violations for r in results),
            performance_metrics={
                'avg_reward': np.mean([r.total_reward for r in results]),
                'std_reward': np.std([r.total_reward for r in results]),
                'avg_episode_length': np.mean([r.trajectory_length for r in results]),
                'fuel_usage': np.mean([r.fuel_used for r in results]),
                'robustness_metrics': self.performance_analyzer.calculate_robustness_metrics(results)
            }
        )

        return performance

    def _perform_statistical_analysis(self, results: List[EpisodeResult]) -> Dict[str, Dict[str, float]]:
        """Perform statistical analysis comparing controllers."""
        statistical_tests = {}

        # Group results by controller type
        controller_results = defaultdict(list)
        for result in results:
            controller_results[result.controller_type].append(result)

        # Compare all pairs of controllers
        controller_types = list(controller_results.keys())
        for i, controller_a in enumerate(controller_types):
            for controller_b in controller_types[i+1:]:
                comparison_key = f"{controller_a.value}_vs_{controller_b.value}"

                # Compare on multiple metrics
                metrics_to_compare = ['total_reward', 'fuel_used', 'time_to_dock']

                for metric in metrics_to_compare:
                    try:
                        comparison = self.statistical_analyzer.compare_controllers(
                            controller_results[controller_a],
                            controller_results[controller_b],
                            metric
                        )
                        statistical_tests[f"{comparison_key}_{metric}"] = comparison
                    except Exception as e:
                        self.logger.warning(f"Statistical comparison failed for {comparison_key} on {metric}: {e}")

        return statistical_tests

    def _calculate_summary_statistics(self, results: List[EpisodeResult]) -> Dict[str, Any]:
        """Calculate summary statistics across all results."""
        if not results:
            return {}

        # Overall performance
        total_episodes = len(results)
        total_successes = sum(r.success for r in results)
        overall_success_rate = total_successes / total_episodes if total_episodes > 0 else 0

        # Controller-wise statistics
        controller_stats = {}
        controller_results = defaultdict(list)
        for result in results:
            controller_results[result.controller_type].append(result)

        for controller_type, controller_res in controller_results.items():
            success_rate = np.mean([r.success for r in controller_res])
            avg_reward = np.mean([r.total_reward for r in controller_res])

            controller_stats[controller_type.value] = {
                'episodes': len(controller_res),
                'success_rate': success_rate,
                'avg_reward': avg_reward,
                'avg_fuel_used': np.mean([r.fuel_used for r in controller_res]),
                'avg_inference_time': np.mean([r.inference_time_avg for r in controller_res])
            }

        # Scenario-wise statistics
        scenario_stats = {}
        scenario_results = defaultdict(list)
        for result in results:
            scenario_results[result.scenario_name].append(result)

        for scenario_name, scenario_res in scenario_results.items():
            success_rate = np.mean([r.success for r in scenario_res])
            avg_reward = np.mean([r.total_reward for r in scenario_res])

            scenario_stats[scenario_name] = {
                'episodes': len(scenario_res),
                'success_rate': success_rate,
                'avg_reward': avg_reward
            }

        return {
            'overall': {
                'total_episodes': total_episodes,
                'overall_success_rate': overall_success_rate,
                'avg_reward': np.mean([r.total_reward for r in results]),
                'std_reward': np.std([r.total_reward for r in results])
            },
            'by_controller': controller_stats,
            'by_scenario': scenario_stats
        }

    def _save_benchmark_results(self, results: BenchmarkResults):
        """Save benchmark results to files."""
        timestamp_str = results.timestamp.replace(' ', '_').replace(':', '-')

        # Save detailed results as pickle
        results_file = os.path.join(self.output_dir, f"benchmark_results_{timestamp_str}.pkl")
        with open(results_file, 'wb') as f:
            pickle.dump(results, f)

        # Save summary as JSON
        summary_file = os.path.join(self.output_dir, f"benchmark_summary_{timestamp_str}.json")
        summary_data = {
            'timestamp': results.timestamp,
            'scenarios': results.scenarios,
            'controllers': [c.value for c in results.controllers],
            'summary_statistics': results.summary_statistics,
            'configuration': results.configuration
        }

        with open(summary_file, 'w') as f:
            json.dump(summary_data, f, indent=2)

        # Save performance comparison
        comparison_file = os.path.join(self.output_dir, f"controller_comparison_{timestamp_str}.csv")
        self._save_performance_comparison(results.controller_performances, comparison_file)

        self.logger.info(f"Results saved to {self.output_dir}")

    def _save_performance_comparison(self, performances: List[ControllerPerformance], filename: str):
        """Save controller performance comparison as CSV."""
        data = []
        for perf in performances:
            data.append({
                'Controller': perf.controller_type.value,
                'Scenario': perf.scenario_name,
                'Episodes': perf.num_episodes,
                'Success Rate': perf.success_rate,
                'Avg Time to Dock': perf.avg_time_to_dock,
                'Avg Fuel Efficiency': perf.avg_fuel_efficiency,
                'Avg Safety Score': perf.avg_safety_score,
                'Avg Inference Time': perf.avg_inference_time,
                'Safety Violations': perf.total_safety_violations
            })

        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)

    def generate_evaluation_report(self, results: BenchmarkResults) -> str:
        """Generate comprehensive evaluation report."""
        report_lines = []

        # Header
        report_lines.extend([
            "=" * 80,
            "SPACECRAFT DOCKING AI - PHASE 6 EVALUATION REPORT",
            "=" * 80,
            f"Generated: {results.timestamp}",
            f"Platform: {results.configuration.get('platform', 'Unknown')}",
            f"Total Episodes: {results.configuration.get('total_episodes', 0)}",
            f"Scenarios: {', '.join(results.scenarios)}",
            ""
        ])

        # Overall Performance Summary
        overall_stats = results.summary_statistics.get('overall', {})
        report_lines.extend([
            "📊 OVERALL PERFORMANCE SUMMARY",
            "-" * 40,
            f"Overall Success Rate: {overall_stats.get('overall_success_rate', 0):.2%}",
            f"Average Reward: {overall_stats.get('avg_reward', 0):.2f} ± {overall_stats.get('std_reward', 0):.2f}",
            ""
        ])

        # Controller Performance Comparison
        report_lines.extend([
            "🤖 CONTROLLER PERFORMANCE COMPARISON",
            "-" * 50
        ])

        controller_stats = results.summary_statistics.get('by_controller', {})
        for controller_name, stats in controller_stats.items():
            report_lines.extend([
                f"{controller_name.upper()}:",
                f"  Episodes: {stats.get('episodes', 0)}",
                f"  Success Rate: {stats.get('success_rate', 0):.2%}",
                f"  Average Reward: {stats.get('avg_reward', 0):.2f}",
                f"  Average Fuel Used: {stats.get('avg_fuel_used', 0):.3f}",
                f"  Average Inference Time: {stats.get('avg_inference_time', 0):.4f}s",
                ""
            ])

        # Scenario Analysis
        report_lines.extend([
            "🎯 SCENARIO ANALYSIS",
            "-" * 30
        ])

        scenario_stats = results.summary_statistics.get('by_scenario', {})
        for scenario_name, stats in scenario_stats.items():
            report_lines.extend([
                f"{scenario_name.upper()}:",
                f"  Episodes: {stats.get('episodes', 0)}",
                f"  Success Rate: {stats.get('success_rate', 0):.2%}",
                f"  Average Reward: {stats.get('avg_reward', 0):.2f}",
                ""
            ])

        # Statistical Significance
        if results.statistical_tests:
            report_lines.extend([
                "📈 STATISTICAL SIGNIFICANCE TESTS",
                "-" * 40
            ])

            for test_name, test_results in list(results.statistical_tests.items())[:5]:  # Show first 5
                if test_results.get('significant_at_05', False):
                    significance = "SIGNIFICANT"
                else:
                    significance = "Not Significant"

                report_lines.extend([
                    f"{test_name}:",
                    f"  P-value: {test_results.get('t_p_value', 0):.4f}",
                    f"  Cohen's d: {test_results.get('cohens_d', 0):.3f}",
                    f"  Result: {significance}",
                    ""
                ])

        # Performance Rankings
        report_lines.extend([
            "🏆 PERFORMANCE RANKINGS",
            "-" * 35
        ])

        # Sort controllers by success rate
        sorted_controllers = sorted(
            controller_stats.items(),
            key=lambda x: x[1].get('success_rate', 0),
            reverse=True
        )

        for rank, (controller_name, stats) in enumerate(sorted_controllers, 1):
            report_lines.append(
                f"{rank}. {controller_name}: {stats.get('success_rate', 0):.2%} success rate"
            )

        report_lines.extend([
            "",
            "=" * 80,
            "Report Generation Complete",
            "=" * 80
        ])

        return "\n".join(report_lines)

    def create_visualization_plots(self, results: BenchmarkResults):
        """Create visualization plots for the benchmark results."""
        plt.style.use('default')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Spacecraft Docking AI - Phase 6 Evaluation Results', fontsize=16)

        # 1. Success Rate by Controller
        ax1 = axes[0, 0]
        controller_stats = results.summary_statistics.get('by_controller', {})
        controllers = list(controller_stats.keys())
        success_rates = [stats.get('success_rate', 0) * 100 for stats in controller_stats.values()]

        ax1.bar(controllers, success_rates, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax1.set_title('Success Rate by Controller')
        ax1.set_ylabel('Success Rate (%)')
        ax1.set_ylim(0, 100)
        ax1.tick_params(axis='x', rotation=45)

        # 2. Average Reward by Controller
        ax2 = axes[0, 1]
        avg_rewards = [stats.get('avg_reward', 0) for stats in controller_stats.values()]
        ax2.bar(controllers, avg_rewards, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax2.set_title('Average Reward by Controller')
        ax2.set_ylabel('Average Reward')
        ax2.tick_params(axis='x', rotation=45)

        # 3. Fuel Efficiency Comparison
        ax3 = axes[0, 2]
        fuel_usage = [stats.get('avg_fuel_used', 0) for stats in controller_stats.values()]
        ax3.bar(controllers, fuel_usage, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax3.set_title('Average Fuel Usage by Controller')
        ax3.set_ylabel('Average Fuel Used')
        ax3.tick_params(axis='x', rotation=45)

        # 4. Success Rate by Scenario
        ax4 = axes[1, 0]
        scenario_stats = results.summary_statistics.get('by_scenario', {})
        scenarios = list(scenario_stats.keys())
        scenario_success_rates = [stats.get('success_rate', 0) * 100 for stats in scenario_stats.values()]

        ax4.bar(scenarios, scenario_success_rates, color='lightblue')
        ax4.set_title('Success Rate by Scenario')
        ax4.set_ylabel('Success Rate (%)')
        ax4.set_ylim(0, 100)
        ax4.tick_params(axis='x', rotation=45)

        # 5. Performance Distribution
        ax5 = axes[1, 1]
        all_rewards = [r.total_reward for r in results.episode_results]
        ax5.hist(all_rewards, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        ax5.set_title('Reward Distribution (All Episodes)')
        ax5.set_xlabel('Total Reward')
        ax5.set_ylabel('Frequency')

        # 6. Inference Time Comparison
        ax6 = axes[1, 2]
        inference_times = [stats.get('avg_inference_time', 0) * 1000 for stats in controller_stats.values()]  # Convert to ms
        ax6.bar(controllers, inference_times, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax6.set_title('Average Inference Time by Controller')
        ax6.set_ylabel('Inference Time (ms)')
        ax6.tick_params(axis='x', rotation=45)

        plt.tight_layout()

        # Save the plot
        timestamp_str = results.timestamp.replace(' ', '_').replace(':', '-')
        plot_file = os.path.join(self.output_dir, f"evaluation_plots_{timestamp_str}.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"Visualization plots saved to {plot_file}")


def run_phase6_evaluation(model_path: Optional[str] = None,
                         output_dir: str = "phase6_evaluation_results",
                         platform: str = "mock") -> BenchmarkResults:
    """Run complete Phase 6 evaluation suite."""
    print("🚀 PHASE 6 MODEL EVALUATION & BENCHMARKING")
    print("=" * 60)

    # Setup logging
    logging.basicConfig(level=logging.INFO)

    # Create evaluation framework
    evaluator = ModelEvaluationFramework(output_dir)

    try:
        # Run comprehensive benchmark
        print("Running comprehensive benchmark...")
        results = evaluator.run_comprehensive_benchmark(
            model_path=model_path,
            platform=platform
        )

        # Generate report
        print("Generating evaluation report...")
        report = evaluator.generate_evaluation_report(results)

        # Save report
        timestamp_str = results.timestamp.replace(' ', '_').replace(':', '-')
        report_file = os.path.join(output_dir, f"evaluation_report_{timestamp_str}.txt")
        with open(report_file, 'w') as f:
            f.write(report)

        # Create visualizations
        print("Creating visualization plots...")
        evaluator.create_visualization_plots(results)

        print("\n" + "=" * 60)
        print("📊 PHASE 6 EVALUATION SUMMARY")
        print("=" * 60)

        overall_stats = results.summary_statistics.get('overall', {})
        print(f"Total Episodes: {overall_stats.get('total_episodes', 0)}")
        print(f"Overall Success Rate: {overall_stats.get('overall_success_rate', 0):.2%}")
        print(f"Average Reward: {overall_stats.get('avg_reward', 0):.2f}")

        print(f"\nResults saved to: {output_dir}")
        print(f"Full report: {report_file}")

        print("\n🎉 Phase 6 Evaluation Complete!")

        return results

    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        logging.error(f"Evaluation error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 6 Model Evaluation")
    parser.add_argument("--model", type=str, help="Path to AI model file")
    parser.add_argument("--output", type=str, default="phase6_evaluation",
                       help="Output directory for results")
    parser.add_argument("--platform", type=str, default="mock",
                       help="Simulation platform to use")

    args = parser.parse_args()

    # Run evaluation
    results = run_phase6_evaluation(
        model_path=args.model,
        output_dir=args.output,
        platform=args.platform
    )
