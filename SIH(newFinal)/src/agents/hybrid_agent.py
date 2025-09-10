#!/usr/bin/env python3
"""
Hybrid Transformer-Diffusion Spacecraft Agent

This module integrates the transformer-based decision making system with
diffusion-based trajectory planning for revolutionary autonomous spacecraft
control. It represents the complete NEW PHASE 2 Week 2 implementation.

Features:
- Transformer attention for real-time control decisions
- Diffusion models for strategic trajectory planning
- Hierarchical planning: Strategic (diffusion) + Tactical (transformer)
- Physics-informed constraints throughout the pipeline
- Multi-objective optimization (fuel, safety, mission success)
- Real-time performance optimized for spacecraft operations

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 Week 2 - Transformer-Diffusion Integration
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass
from collections import deque
import threading
import queue

# Import transformer and diffusion components
from .transformer_agent import TransformerSpacecraftAgent, TransformerAgentConfig
from ..networks.diffusion_networks import (
    TrajectoryDiffusionPlanner,
    DiffusionConfig,
    create_diffusion_planner
)
from ..networks.transformer_networks import TRANSFORMER_CONFIG


@dataclass
class HybridAgentConfig:
    """Configuration for hybrid transformer-diffusion agent."""

    # Transformer configuration
    transformer_config: TransformerAgentConfig = None

    # Diffusion configuration
    diffusion_config: DiffusionConfig = None

    # Hybrid system parameters
    planning_horizon: int = 20          # Timesteps to plan ahead
    replanning_frequency: int = 10      # Replan every N steps
    trajectory_length: int = 10         # Length of generated trajectories
    num_trajectory_candidates: int = 5   # Number of diffusion samples

    # Integration parameters
    strategic_weight: float = 0.6       # Weight for diffusion planning
    tactical_weight: float = 0.4        # Weight for transformer control
    uncertainty_threshold: float = 0.8   # Threshold for replanning

    # Performance parameters
    async_planning: bool = True         # Enable asynchronous trajectory planning
    real_time_mode: bool = True         # Optimize for real-time constraints
    max_planning_time: float = 0.1      # Maximum planning time (seconds)

    # Safety parameters
    safety_override: bool = True        # Enable safety override system
    constraint_violation_threshold: float = 0.9
    emergency_fallback: bool = True     # Fallback to transformer-only mode

    def __post_init__(self):
        """Initialize default configurations if not provided."""
        if self.transformer_config is None:
            from .transformer_agent import STANDARD_TRANSFORMER_CONFIG
            self.transformer_config = STANDARD_TRANSFORMER_CONFIG

        if self.diffusion_config is None:
            self.diffusion_config = DiffusionConfig()


class TrajectoryBuffer:
    """Buffer for storing and managing planned trajectories."""

    def __init__(self, max_trajectories: int = 10):
        self.max_trajectories = max_trajectories
        self.trajectories = deque(maxlen=max_trajectories)
        self.timestamps = deque(maxlen=max_trajectories)
        self.scores = deque(maxlen=max_trajectories)
        self.current_index = 0

    def add_trajectory(self, trajectory: np.ndarray, timestamp: float, score: float):
        """Add a new trajectory to the buffer."""
        self.trajectories.append(trajectory.copy())
        self.timestamps.append(timestamp)
        self.scores.append(score)

    def get_current_trajectory(self) -> Optional[np.ndarray]:
        """Get the current active trajectory."""
        if len(self.trajectories) == 0:
            return None
        return self.trajectories[-1]  # Most recent trajectory

    def get_trajectory_at_time(self, relative_time: int) -> Optional[np.ndarray]:
        """Get trajectory waypoint at specific relative time."""
        trajectory = self.get_current_trajectory()
        if trajectory is None or relative_time >= trajectory.shape[0]:
            return None
        return trajectory[relative_time]

    def is_trajectory_valid(self, max_age: float = 5.0) -> bool:
        """Check if current trajectory is still valid (not too old)."""
        if len(self.timestamps) == 0:
            return False
        return (time.time() - self.timestamps[-1]) < max_age

    def clear(self):
        """Clear all trajectories."""
        self.trajectories.clear()
        self.timestamps.clear()
        self.scores.clear()
        self.current_index = 0


class AsyncTrajectoryPlanner:
    """Asynchronous trajectory planning system."""

    def __init__(self, diffusion_planner: TrajectoryDiffusionPlanner, config: HybridAgentConfig):
        self.diffusion_planner = diffusion_planner
        self.config = config
        self.planning_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=5)
        self.planning_thread = None
        self.is_planning = False
        self.stop_planning = threading.Event()

        # Start planning thread if async mode enabled
        if config.async_planning:
            self.start_planning_thread()

    def start_planning_thread(self):
        """Start the asynchronous planning thread."""
        if self.planning_thread is None or not self.planning_thread.is_alive():
            self.stop_planning.clear()
            self.planning_thread = threading.Thread(target=self._planning_worker)
            self.planning_thread.daemon = True
            self.planning_thread.start()

    def stop_planning_thread(self):
        """Stop the asynchronous planning thread."""
        self.stop_planning.set()
        if self.planning_thread is not None:
            self.planning_thread.join(timeout=1.0)

    def request_planning(self, spacecraft_state: np.ndarray, mission_context: Dict[str, Any]):
        """Request trajectory planning (non-blocking)."""
        if not self.planning_queue.full():
            try:
                self.planning_queue.put_nowait({
                    'state': spacecraft_state.copy(),
                    'context': mission_context.copy(),
                    'timestamp': time.time()
                })
            except queue.Full:
                pass  # Drop request if queue is full

    def get_latest_trajectory(self) -> Optional[Tuple[np.ndarray, float]]:
        """Get the latest planned trajectory (non-blocking)."""
        try:
            result = self.result_queue.get_nowait()
            return result['trajectory'], result['score']
        except queue.Empty:
            return None

    def _planning_worker(self):
        """Worker thread for trajectory planning."""
        while not self.stop_planning.is_set():
            try:
                # Get planning request with timeout
                request = self.planning_queue.get(timeout=0.1)

                # Perform trajectory planning
                start_time = time.time()
                trajectory = self.diffusion_planner.plan_trajectory(
                    spacecraft_state=request['state'],
                    mission_objective=request['context'].get('mission_objective', 'docking'),
                    num_candidates=self.config.num_trajectory_candidates,
                    trajectory_length=self.config.trajectory_length
                )
                planning_time = time.time() - start_time

                # Score trajectory (simplified)
                score = self._score_trajectory(trajectory, request['state'])

                # Store result
                result = {
                    'trajectory': trajectory,
                    'score': score,
                    'planning_time': planning_time,
                    'timestamp': time.time()
                }

                # Add to result queue (overwrite oldest if full)
                try:
                    self.result_queue.put_nowait(result)
                except queue.Full:
                    try:
                        self.result_queue.get_nowait()  # Remove oldest
                        self.result_queue.put_nowait(result)
                    except queue.Empty:
                        pass

                self.planning_queue.task_done()

            except queue.Empty:
                continue  # Timeout, check stop condition
            except Exception as e:
                logging.warning(f"Trajectory planning error: {e}")

    def _score_trajectory(self, trajectory: np.ndarray, state: np.ndarray) -> float:
        """Score trajectory quality (simplified implementation)."""
        # Smoothness score
        if trajectory.shape[0] > 1:
            smoothness = -np.var(np.diff(trajectory, axis=0))
        else:
            smoothness = 0.0

        # Fuel efficiency (minimize velocity changes)
        if trajectory.shape[1] >= 6:  # Has velocity components
            fuel_efficiency = -np.mean(np.linalg.norm(trajectory[:, 3:6], axis=1))
        else:
            fuel_efficiency = 0.0

        return smoothness + fuel_efficiency


class HybridSpacecraftAgent:
    """Hybrid transformer-diffusion spacecraft agent."""

    def __init__(self, config: HybridAgentConfig):
        """Initialize hybrid agent."""
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize transformer agent
        self.transformer_agent = TransformerSpacecraftAgent(config.transformer_config)

        # Initialize diffusion planner
        self.diffusion_planner = create_diffusion_planner("fast")

        # Initialize trajectory management
        self.trajectory_buffer = TrajectoryBuffer()
        self.async_planner = AsyncTrajectoryPlanner(self.diffusion_planner, config)

        # Control state
        self.step_count = 0
        self.last_planning_step = 0
        self.current_mission_objective = "docking"
        self.safety_override_active = False

        # Performance monitoring
        self.performance_metrics = {
            'planning_times': deque(maxlen=100),
            'inference_times': deque(maxlen=100),
            'trajectory_scores': deque(maxlen=100),
            'safety_interventions': 0,
            'planning_requests': 0,
            'planning_successes': 0
        }

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.logger.info(f"Hybrid Agent initialized - Transformer: {self.transformer_agent._count_parameters():,} params")

    def get_action(self, observation: np.ndarray,
                   mission_context: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Get action using hybrid transformer-diffusion planning."""
        start_time = time.time()

        # Update mission context
        if mission_context is None:
            mission_context = {'mission_objective': self.current_mission_objective}

        # Check if replanning is needed
        needs_replanning = self._should_replan()

        # Request trajectory planning if needed
        if needs_replanning:
            self._request_trajectory_planning(observation, mission_context)

        # Get strategic guidance from trajectory planner
        strategic_action = self._get_strategic_action(observation)

        # Get tactical action from transformer
        tactical_action, tactical_info = self.transformer_agent.get_action(observation)

        # Combine strategic and tactical actions
        combined_action = self._combine_actions(strategic_action, tactical_action)

        # Apply safety constraints
        safe_action = self._apply_safety_constraints(combined_action, observation)

        # Update state
        self.step_count += 1

        # Performance monitoring
        inference_time = time.time() - start_time
        self.performance_metrics['inference_times'].append(inference_time)

        # Prepare info dictionary
        info = {
            **tactical_info,
            'strategic_action': strategic_action,
            'tactical_action': tactical_action,
            'combined_action': combined_action,
            'safety_override': not np.array_equal(combined_action, safe_action),
            'trajectory_valid': self.trajectory_buffer.is_trajectory_valid(),
            'planning_active': self.async_planner.is_planning,
            'hybrid_inference_time': inference_time,
            'step_count': self.step_count
        }

        return safe_action, info

    def _should_replan(self) -> bool:
        """Determine if trajectory replanning is needed."""
        # Check replanning frequency
        if (self.step_count - self.last_planning_step) >= self.config.replanning_frequency:
            return True

        # Check trajectory validity
        if not self.trajectory_buffer.is_trajectory_valid():
            return True

        # Check uncertainty threshold (simplified)
        # In practice, this would use transformer attention entropy or other uncertainty measures
        uncertainty = np.random.random()  # Placeholder
        if uncertainty > self.config.uncertainty_threshold:
            return True

        return False

    def _request_trajectory_planning(self, observation: np.ndarray, mission_context: Dict[str, Any]):
        """Request trajectory planning from async planner."""
        if self.config.async_planning:
            self.async_planner.request_planning(observation, mission_context)
            self.performance_metrics['planning_requests'] += 1
            self.last_planning_step = self.step_count
        else:
            # Synchronous planning
            self._plan_trajectory_sync(observation, mission_context)

    def _plan_trajectory_sync(self, observation: np.ndarray, mission_context: Dict[str, Any]):
        """Synchronous trajectory planning."""
        start_time = time.time()

        try:
            trajectory = self.diffusion_planner.plan_trajectory(
                spacecraft_state=observation,
                mission_objective=mission_context.get('mission_objective', 'docking'),
                num_candidates=self.config.num_trajectory_candidates,
                trajectory_length=self.config.trajectory_length
            )

            planning_time = time.time() - start_time
            score = self.async_planner._score_trajectory(trajectory, observation)

            # Add to trajectory buffer
            self.trajectory_buffer.add_trajectory(trajectory, time.time(), score)

            # Update metrics
            self.performance_metrics['planning_times'].append(planning_time)
            self.performance_metrics['trajectory_scores'].append(score)
            self.performance_metrics['planning_successes'] += 1

            self.last_planning_step = self.step_count

        except Exception as e:
            self.logger.warning(f"Synchronous planning failed: {e}")

    def _get_strategic_action(self, observation: np.ndarray) -> np.ndarray:
        """Get strategic action from current trajectory plan."""
        # Try to get updated trajectory from async planner
        if self.config.async_planning:
            result = self.async_planner.get_latest_trajectory()
            if result is not None:
                trajectory, score = result
                self.trajectory_buffer.add_trajectory(trajectory, time.time(), score)
                self.performance_metrics['trajectory_scores'].append(score)
                self.performance_metrics['planning_successes'] += 1

        # Get current trajectory waypoint
        relative_time = min(self.step_count % self.config.trajectory_length,
                           self.config.trajectory_length - 1)
        waypoint = self.trajectory_buffer.get_trajectory_at_time(relative_time)

        if waypoint is not None and len(waypoint) >= 6:
            # Extract velocity command from waypoint (simplified)
            strategic_action = waypoint[3:6]  # Use velocity components
            # Pad or truncate to match action dimension
            if len(strategic_action) < 6:
                strategic_action = np.pad(strategic_action, (0, 6 - len(strategic_action)))
            else:
                strategic_action = strategic_action[:6]
        else:
            # No valid trajectory - return neutral action
            strategic_action = np.zeros(6)

        return strategic_action

    def _combine_actions(self, strategic_action: np.ndarray, tactical_action: np.ndarray) -> np.ndarray:
        """Combine strategic and tactical actions with weighted fusion."""
        # Weighted combination
        combined = (self.config.strategic_weight * strategic_action +
                   self.config.tactical_weight * tactical_action)

        # Ensure action bounds
        combined = np.clip(combined, -1.0, 1.0)

        return combined

    def _apply_safety_constraints(self, action: np.ndarray, observation: np.ndarray) -> np.ndarray:
        """Apply safety constraints and emergency fallback."""
        if not self.config.safety_override:
            return action

        # Check for constraint violations (simplified)
        # In practice, this would check collision risks, fuel limits, etc.
        position = observation[:3] if len(observation) >= 3 else np.zeros(3)
        velocity = observation[3:6] if len(observation) >= 6 else np.zeros(3)

        # Safety checks
        position_risk = np.linalg.norm(position) < 0.1  # Too close to target
        velocity_risk = np.linalg.norm(velocity) > 5.0   # Too fast
        action_risk = np.linalg.norm(action) > 0.9       # Too aggressive

        constraint_violation = position_risk or velocity_risk or action_risk

        if constraint_violation:
            self.performance_metrics['safety_interventions'] += 1
            self.safety_override_active = True

            if self.config.emergency_fallback:
                # Fallback to transformer-only control with safety scaling
                safe_action, _ = self.transformer_agent.get_action(observation, deterministic=True)
                safe_action = 0.5 * safe_action  # Scale down for safety
                return safe_action
            else:
                # Apply conservative scaling
                return 0.3 * action
        else:
            self.safety_override_active = False
            return action

    def reset_episode(self):
        """Reset agent state for new episode."""
        self.step_count = 0
        self.last_planning_step = 0
        self.safety_override_active = False
        self.trajectory_buffer.clear()
        self.transformer_agent.reset_sequence_buffer()

        # Clear async planning queues
        try:
            while not self.async_planner.planning_queue.empty():
                self.async_planner.planning_queue.get_nowait()
                self.async_planner.planning_queue.task_done()
        except:
            pass

        try:
            while not self.async_planner.result_queue.empty():
                self.async_planner.result_queue.get_nowait()
        except:
            pass

    def set_mission_objective(self, objective: str):
        """Set current mission objective."""
        self.current_mission_objective = objective

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get hybrid agent performance metrics."""
        transformer_metrics = self.transformer_agent.get_transformer_metrics()

        metrics = {
            **transformer_metrics,
            'hybrid_inference_times': list(self.performance_metrics['inference_times']),
            'planning_times': list(self.performance_metrics['planning_times']),
            'trajectory_scores': list(self.performance_metrics['trajectory_scores']),
            'safety_interventions': self.performance_metrics['safety_interventions'],
            'planning_requests': self.performance_metrics['planning_requests'],
            'planning_successes': self.performance_metrics['planning_successes'],
            'planning_success_rate': (self.performance_metrics['planning_successes'] /
                                    max(1, self.performance_metrics['planning_requests'])),
            'avg_hybrid_inference_time': np.mean(self.performance_metrics['inference_times']) if self.performance_metrics['inference_times'] else 0,
            'avg_planning_time': np.mean(self.performance_metrics['planning_times']) if self.performance_metrics['planning_times'] else 0,
            'trajectory_buffer_size': len(self.trajectory_buffer.trajectories),
            'safety_override_active': self.safety_override_active
        }

        return metrics

    def save_model(self, filepath: Union[str, Path]):
        """Save hybrid agent model."""
        filepath = Path(filepath)

        # Save transformer component
        transformer_path = filepath.parent / f"{filepath.stem}_transformer.pth"
        self.transformer_agent.save_model(transformer_path)

        # Save diffusion component
        diffusion_path = filepath.parent / f"{filepath.stem}_diffusion.pth"
        self.diffusion_planner.save_model(str(diffusion_path))

        # Save hybrid configuration and state
        hybrid_state = {
            'config': self.config,
            'step_count': self.step_count,
            'last_planning_step': self.last_planning_step,
            'current_mission_objective': self.current_mission_objective,
            'performance_metrics': dict(self.performance_metrics)
        }

        torch.save(hybrid_state, filepath)
        self.logger.info(f"Hybrid model saved to {filepath}")

    def load_model(self, filepath: Union[str, Path]):
        """Load hybrid agent model."""
        filepath = Path(filepath)

        # Load transformer component
        transformer_path = filepath.parent / f"{filepath.stem}_transformer.pth"
        if transformer_path.exists():
            self.transformer_agent.load_model(transformer_path)

        # Load diffusion component
        diffusion_path = filepath.parent / f"{filepath.stem}_diffusion.pth"
        if diffusion_path.exists():
            self.diffusion_planner.load_model(str(diffusion_path))

        # Load hybrid state
        if filepath.exists():
            hybrid_state = torch.load(filepath, map_location='cpu')
            self.config = hybrid_state.get('config', self.config)
            self.step_count = hybrid_state.get('step_count', 0)
            self.last_planning_step = hybrid_state.get('last_planning_step', 0)
            self.current_mission_objective = hybrid_state.get('current_mission_objective', 'docking')

            # Restore performance metrics
            saved_metrics = hybrid_state.get('performance_metrics', {})
            for key, value in saved_metrics.items():
                if key in self.performance_metrics and isinstance(value, list):
                    self.performance_metrics[key] = deque(value, maxlen=self.performance_metrics[key].maxlen)
                elif key in self.performance_metrics:
                    self.performance_metrics[key] = value

        self.logger.info(f"Hybrid model loaded from {filepath}")

    def shutdown(self):
        """Shutdown hybrid agent and cleanup resources."""
        self.async_planner.stop_planning_thread()


def create_hybrid_agent(config_name: str = "standard") -> HybridSpacecraftAgent:
    """Factory function to create hybrid agent with different configurations."""

    if config_name == "standard":
        config = HybridAgentConfig()
    elif config_name == "high_performance":
        config = HybridAgentConfig(
            planning_horizon=30,
            trajectory_length=15,
            num_trajectory_candidates=8,
            strategic_weight=0.7,
            tactical_weight=0.3,
            async_planning=True
        )
    elif config_name == "safe":
        config = HybridAgentConfig(
            planning_horizon=15,
            trajectory_length=8,
            num_trajectory_candidates=3,
            strategic_weight=0.5,
            tactical_weight=0.5,
            safety_override=True,
            emergency_fallback=True,
            constraint_violation_threshold=0.7
        )
    elif config_name == "fast":
        config = HybridAgentConfig(
            planning_horizon=10,
            trajectory_length=5,
            num_trajectory_candidates=3,
            replanning_frequency=15,
            max_planning_time=0.05,
            async_planning=False  # Synchronous for speed
        )
    else:
        config = HybridAgentConfig()

    return HybridSpacecraftAgent(config)


# Example usage and testing
if __name__ == "__main__":
    print("🚀 Testing Hybrid Transformer-Diffusion Agent...")

    # Create hybrid agent
    agent = create_hybrid_agent("standard")
    print(f"✅ Hybrid agent created successfully")

    # Test inference
    observation = np.random.randn(21)
    action, info = agent.get_action(observation)

    print(f"✅ Hybrid inference successful")
    print(f"Action shape: {action.shape}")
    print(f"Inference time: {info['hybrid_inference_time']*1000:.2f}ms")
    print(f"Strategic action: {info['strategic_action'][:3]}")
    print(f"Tactical action: {info['tactical_action'][:3]}")

    # Test episode reset
    agent.reset_episode()
    print(f"✅ Episode reset successful")

    # Get performance metrics
    metrics = agent.get_performance_metrics()
    print(f"✅ Performance metrics: {len(metrics)} items")

    # Shutdown
    agent.shutdown()
    print(f"✅ Agent shutdown successful")

    print("\n🌟 Hybrid Transformer-Diffusion Agent Ready for NEW PHASE 2 Week 2!")
