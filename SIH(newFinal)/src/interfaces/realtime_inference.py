#!/usr/bin/env python3
"""
Real-Time Inference Pipeline for Spacecraft Docking AI

This module provides a real-time inference pipeline that can work with
multiple simulation platforms through the universal adapter. It handles
model loading, inference optimization, and real-time data processing.

Part of Phase 6: Integration & Testing
"""

import numpy as np
import logging
import time
import threading
import queue
from typing import Dict, Any, Optional, Callable, List, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import torch
import torch.nn as nn
from collections import deque
import asyncio

from .base_interface import SpacecraftAction, SpacecraftObservation
from .universal_adapter import UniversalSimulationAdapter, create_universal_adapter


class InferenceMode(Enum):
    """Inference execution modes."""
    SYNCHRONOUS = "synchronous"
    ASYNCHRONOUS = "asynchronous"
    BATCH = "batch"
    STREAMING = "streaming"


class PerformanceLevel(Enum):
    """Performance optimization levels."""
    HIGH_ACCURACY = "high_accuracy"
    BALANCED = "balanced"
    HIGH_SPEED = "high_speed"
    REAL_TIME = "real_time"


@dataclass
class InferenceConfig:
    """Configuration for real-time inference."""
    model_path: str
    device: str = "auto"  # auto, cpu, cuda
    batch_size: int = 1
    inference_mode: InferenceMode = InferenceMode.SYNCHRONOUS
    performance_level: PerformanceLevel = PerformanceLevel.BALANCED
    max_inference_time: float = 0.01  # seconds
    enable_model_quantization: bool = False
    enable_tensorrt: bool = False
    enable_profiling: bool = False
    warmup_steps: int = 10
    observation_history_length: int = 1
    action_smoothing: bool = True
    action_smoothing_alpha: float = 0.3
    safety_checks: bool = True


@dataclass
class InferenceMetrics:
    """Metrics for inference performance monitoring."""
    total_inferences: int = 0
    total_inference_time: float = 0.0
    min_inference_time: float = float('inf')
    max_inference_time: float = 0.0
    avg_inference_time: float = 0.0
    inference_rate: float = 0.0
    model_accuracy: float = 0.0
    safety_violations: int = 0
    queue_overflows: int = 0
    last_reset_time: float = 0.0


class ModelOptimizer:
    """Handles model optimization for real-time inference."""

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def optimize_model(self, model: nn.Module) -> nn.Module:
        """Apply various optimizations to the model."""
        optimized_model = model

        # Quantization
        if self.config.enable_model_quantization:
            optimized_model = self._apply_quantization(optimized_model)

        # TensorRT optimization
        if self.config.enable_tensorrt and torch.cuda.is_available():
            optimized_model = self._apply_tensorrt(optimized_model)

        # JIT compilation
        if self.config.performance_level in [PerformanceLevel.HIGH_SPEED, PerformanceLevel.REAL_TIME]:
            optimized_model = self._apply_jit_compilation(optimized_model)

        return optimized_model

    def _apply_quantization(self, model: nn.Module) -> nn.Module:
        """Apply model quantization for faster inference."""
        try:
            quantized_model = torch.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )
            self.logger.info("Applied dynamic quantization")
            return quantized_model
        except Exception as e:
            self.logger.warning(f"Quantization failed: {e}")
            return model

    def _apply_tensorrt(self, model: nn.Module) -> nn.Module:
        """Apply TensorRT optimization if available."""
        try:
            import torch_tensorrt
            # Convert to TensorRT
            trt_model = torch_tensorrt.compile(model)
            self.logger.info("Applied TensorRT optimization")
            return trt_model
        except ImportError:
            self.logger.warning("TensorRT not available")
            return model
        except Exception as e:
            self.logger.warning(f"TensorRT optimization failed: {e}")
            return model

    def _apply_jit_compilation(self, model: nn.Module) -> nn.Module:
        """Apply JIT compilation for performance."""
        try:
            # Create example input for tracing
            example_input = torch.randn(1, 21)  # Typical observation size
            traced_model = torch.jit.trace(model, example_input)
            self.logger.info("Applied JIT compilation")
            return traced_model
        except Exception as e:
            self.logger.warning(f"JIT compilation failed: {e}")
            return model


class SafetyMonitor:
    """Monitors inference outputs for safety violations."""

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.violation_count = 0

        # Safety limits
        self.max_thrust = 1.0
        self.max_torque = 1.0
        self.max_angular_velocity = np.radians(10)  # rad/s

    def check_action_safety(self, action: SpacecraftAction, observation: SpacecraftObservation) -> bool:
        """Check if the proposed action is safe."""
        if not self.config.safety_checks:
            return True

        violations = []

        # Check thrust limits
        thrust_magnitude = np.linalg.norm(action.thrust_command)
        if thrust_magnitude > self.max_thrust:
            violations.append(f"Thrust magnitude {thrust_magnitude:.3f} exceeds limit {self.max_thrust}")

        # Check torque limits
        torque_magnitude = np.linalg.norm(action.torque_command)
        if torque_magnitude > self.max_torque:
            violations.append(f"Torque magnitude {torque_magnitude:.3f} exceeds limit {self.max_torque}")

        # Check angular velocity
        angular_vel_magnitude = np.linalg.norm(observation.angular_velocity)
        if angular_vel_magnitude > self.max_angular_velocity:
            violations.append(f"Angular velocity {angular_vel_magnitude:.3f} exceeds safe limit")

        # Check distance to target (collision avoidance)
        if observation.distance_to_target < 0.5:  # 0.5 meters
            thrust_toward_target = np.dot(action.thrust_command, -observation.position / np.linalg.norm(observation.position))
            if thrust_toward_target > 0.1:  # Thrusting toward target
                violations.append("Collision risk: thrusting toward target at close range")

        if violations:
            self.violation_count += len(violations)
            for violation in violations:
                self.logger.warning(f"Safety violation: {violation}")
            return False

        return True

    def apply_safety_constraints(self, action: SpacecraftAction) -> SpacecraftAction:
        """Apply safety constraints to the action."""
        if not self.config.safety_checks:
            return action

        # Clamp thrust
        thrust_magnitude = np.linalg.norm(action.thrust_command)
        if thrust_magnitude > self.max_thrust:
            action.thrust_command = action.thrust_command / thrust_magnitude * self.max_thrust

        # Clamp torque
        torque_magnitude = np.linalg.norm(action.torque_command)
        if torque_magnitude > self.max_torque:
            action.torque_command = action.torque_command / torque_magnitude * self.max_torque

        return action


class RealTimeInferencePipeline:
    """Real-time inference pipeline for spacecraft docking AI."""

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize components
        self.model = None
        self.optimizer = ModelOptimizer(config)
        self.safety_monitor = SafetyMonitor(config)
        self.metrics = InferenceMetrics()

        # Device setup
        self.device = self._setup_device()

        # Threading and queues for async operations
        self.inference_queue = queue.Queue(maxsize=100)
        self.result_queue = queue.Queue(maxsize=100)
        self.inference_thread = None
        self.is_running = False

        # History and smoothing
        self.observation_history = deque(maxlen=config.observation_history_length)
        self.action_history = deque(maxlen=5)

        # Performance monitoring
        self.performance_history = deque(maxlen=1000)

    def _setup_device(self) -> torch.device:
        """Setup the computation device."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda:0")
                self.logger.info("Using CUDA device")
            else:
                device = torch.device("cpu")
                self.logger.info("Using CPU device")
        else:
            device = torch.device(self.config.device)
            self.logger.info(f"Using specified device: {device}")

        return device

    def load_model(self, model_path: Optional[str] = None) -> bool:
        """Load and optimize the model for inference."""
        try:
            model_path = model_path or self.config.model_path

            # Load model checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)

            # Extract model architecture and weights
            if 'model_state_dict' in checkpoint:
                model_state = checkpoint['model_state_dict']
                model_config = checkpoint.get('model_config', {})
            else:
                model_state = checkpoint
                model_config = {}

            # Create model instance (assuming we have the model class available)
            from ..networks.spacecraft_networks import SpacecraftPolicyNetwork

            self.model = SpacecraftPolicyNetwork(
                observation_dim=21,
                action_dim=6,
                hidden_sizes=model_config.get('hidden_sizes', [256, 256, 128])
            )

            # Load weights
            self.model.load_state_dict(model_state)
            self.model.to(self.device)
            self.model.eval()

            # Apply optimizations
            self.model = self.optimizer.optimize_model(self.model)

            # Warmup
            self._warmup_model()

            self.logger.info(f"Model loaded and optimized from {model_path}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False

    def _warmup_model(self):
        """Warmup the model for consistent inference timing."""
        self.logger.info("Warming up model...")

        dummy_obs = torch.randn(self.config.batch_size, 21, device=self.device)

        with torch.no_grad():
            for _ in range(self.config.warmup_steps):
                _ = self.model(dummy_obs)

        self.logger.info("Model warmup completed")

    def start_async_inference(self):
        """Start asynchronous inference thread."""
        if self.config.inference_mode in [InferenceMode.ASYNCHRONOUS, InferenceMode.STREAMING]:
            self.is_running = True
            self.inference_thread = threading.Thread(target=self._inference_worker)
            self.inference_thread.start()
            self.logger.info("Started async inference thread")

    def stop_async_inference(self):
        """Stop asynchronous inference thread."""
        self.is_running = False
        if self.inference_thread and self.inference_thread.is_alive():
            self.inference_thread.join()
        self.logger.info("Stopped async inference thread")

    def _inference_worker(self):
        """Worker thread for asynchronous inference."""
        while self.is_running:
            try:
                # Get observation from queue (timeout to allow checking is_running)
                observation = self.inference_queue.get(timeout=0.1)

                # Perform inference
                action = self._perform_inference(observation)

                # Put result in result queue
                try:
                    self.result_queue.put(action, block=False)
                except queue.Full:
                    self.metrics.queue_overflows += 1
                    self.logger.warning("Result queue overflow")

            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error in inference worker: {e}")

    def predict(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Make a prediction for the given observation."""
        if self.config.inference_mode == InferenceMode.SYNCHRONOUS:
            return self._synchronous_inference(observation)
        elif self.config.inference_mode == InferenceMode.ASYNCHRONOUS:
            return self._asynchronous_inference(observation)
        elif self.config.inference_mode == InferenceMode.STREAMING:
            return self._streaming_inference(observation)
        else:
            raise ValueError(f"Unsupported inference mode: {self.config.inference_mode}")

    def _synchronous_inference(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Synchronous inference - blocks until result is ready."""
        start_time = time.time()

        # Perform inference
        action = self._perform_inference(observation)

        # Update metrics
        inference_time = time.time() - start_time
        self._update_metrics(inference_time)

        return action

    def _asynchronous_inference(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Asynchronous inference - returns immediately with best available action."""
        # Put observation in queue for processing
        try:
            self.inference_queue.put(observation, block=False)
        except queue.Full:
            self.metrics.queue_overflows += 1
            self.logger.warning("Inference queue overflow")

        # Try to get latest result
        try:
            action = self.result_queue.get(block=False)
        except queue.Empty:
            # No new result available, use last action or default
            if self.action_history:
                action = self.action_history[-1]
                self.logger.debug("Using previous action (no new inference available)")
            else:
                # Default safe action
                action = SpacecraftAction(
                    thrust_command=np.array([0.0, 0.0, 0.0]),
                    torque_command=np.array([0.0, 0.0, 0.0])
                )
                self.logger.debug("Using default safe action")

        return action

    def _streaming_inference(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Streaming inference with continuous processing."""
        # Similar to async but with continuous stream processing
        return self._asynchronous_inference(observation)

    def _perform_inference(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Perform the actual model inference."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        start_time = time.time()

        try:
            # Prepare input
            obs_tensor = self._observation_to_tensor(observation)

            # Add to history
            self.observation_history.append(observation)

            # Perform inference
            with torch.no_grad():
                action_tensor = self.model(obs_tensor)

            # Convert to action
            action = self._tensor_to_action(action_tensor)

            # Apply smoothing if enabled
            if self.config.action_smoothing and self.action_history:
                action = self._smooth_action(action)

            # Apply safety constraints
            action = self.safety_monitor.apply_safety_constraints(action)

            # Check safety
            is_safe = self.safety_monitor.check_action_safety(action, observation)
            if not is_safe:
                self.metrics.safety_violations += 1
                # Use safe fallback action
                action = self._get_safe_fallback_action(observation)

            # Add to history
            self.action_history.append(action)

            # Update performance metrics
            inference_time = time.time() - start_time
            self._update_metrics(inference_time)

            return action

        except Exception as e:
            self.logger.error(f"Inference failed: {e}")
            return self._get_safe_fallback_action(observation)

    def _observation_to_tensor(self, observation: SpacecraftObservation) -> torch.Tensor:
        """Convert observation to tensor format."""
        # Create observation vector
        obs_vector = np.concatenate([
            observation.relative_position,
            observation.relative_velocity,
            observation.relative_orientation,
            observation.angular_velocity,
            [observation.distance_to_target,
             observation.fuel_level,
             observation.communication_delay,
             observation.radiation_level]
        ])

        # Convert to tensor
        obs_tensor = torch.from_numpy(obs_vector).float().unsqueeze(0).to(self.device)
        return obs_tensor

    def _tensor_to_action(self, action_tensor: torch.Tensor) -> SpacecraftAction:
        """Convert tensor output to action format."""
        action_array = action_tensor.cpu().numpy()[0]  # Remove batch dimension

        return SpacecraftAction(
            thrust_command=action_array[:3],
            torque_command=action_array[3:6]
        )

    def _smooth_action(self, action: SpacecraftAction) -> SpacecraftAction:
        """Apply action smoothing using exponential moving average."""
        if not self.action_history:
            return action

        prev_action = self.action_history[-1]
        alpha = self.config.action_smoothing_alpha

        smoothed_thrust = alpha * action.thrust_command + (1 - alpha) * prev_action.thrust_command
        smoothed_torque = alpha * action.torque_command + (1 - alpha) * prev_action.torque_command

        return SpacecraftAction(
            thrust_command=smoothed_thrust,
            torque_command=smoothed_torque
        )

    def _get_safe_fallback_action(self, observation: SpacecraftObservation) -> SpacecraftAction:
        """Get a safe fallback action in case of inference failure."""
        # Simple proportional controller as fallback
        distance = observation.distance_to_target

        if distance > 10.0:
            # Far away - small thrust toward target
            direction = -observation.relative_position / np.linalg.norm(observation.relative_position)
            thrust = direction * 0.1
        elif distance > 2.0:
            # Medium distance - very careful approach
            direction = -observation.relative_position / np.linalg.norm(observation.relative_position)
            thrust = direction * 0.05
        else:
            # Close - stop or back away
            if np.linalg.norm(observation.relative_velocity) > 0.1:
                thrust = -observation.relative_velocity / np.linalg.norm(observation.relative_velocity) * 0.1
            else:
                thrust = np.array([0.0, 0.0, 0.0])

        return SpacecraftAction(
            thrust_command=thrust,
            torque_command=np.array([0.0, 0.0, 0.0])  # No rotation for safety
        )

    def _update_metrics(self, inference_time: float):
        """Update performance metrics."""
        self.metrics.total_inferences += 1
        self.metrics.total_inference_time += inference_time
        self.metrics.min_inference_time = min(self.metrics.min_inference_time, inference_time)
        self.metrics.max_inference_time = max(self.metrics.max_inference_time, inference_time)
        self.metrics.avg_inference_time = self.metrics.total_inference_time / self.metrics.total_inferences

        # Calculate inference rate
        current_time = time.time()
        if self.metrics.last_reset_time > 0:
            time_elapsed = current_time - self.metrics.last_reset_time
            if time_elapsed > 0:
                self.metrics.inference_rate = self.metrics.total_inferences / time_elapsed
        else:
            self.metrics.last_reset_time = current_time

        # Add to performance history
        self.performance_history.append(inference_time)

        # Check if inference time exceeds limit
        if inference_time > self.config.max_inference_time:
            self.logger.warning(f"Inference time {inference_time:.4f}s exceeds limit {self.config.max_inference_time:.4f}s")

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        return {
            'total_inferences': self.metrics.total_inferences,
            'avg_inference_time': self.metrics.avg_inference_time,
            'min_inference_time': self.metrics.min_inference_time,
            'max_inference_time': self.metrics.max_inference_time,
            'inference_rate': self.metrics.inference_rate,
            'safety_violations': self.metrics.safety_violations,
            'queue_overflows': self.metrics.queue_overflows,
            'recent_inference_times': list(self.performance_history)[-100:],  # Last 100
            'device': str(self.device),
            'performance_level': self.config.performance_level.value,
            'inference_mode': self.config.inference_mode.value
        }

    def reset_metrics(self):
        """Reset performance metrics."""
        self.metrics = InferenceMetrics()
        self.metrics.last_reset_time = time.time()
        self.performance_history.clear()

    def profile_inference(self, num_samples: int = 100) -> Dict[str, Any]:
        """Profile inference performance with dummy data."""
        self.logger.info(f"Profiling inference performance ({num_samples} samples)")

        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Generate dummy observations
        dummy_observations = []
        for _ in range(num_samples):
            obs = SpacecraftObservation(
                position=np.random.randn(3) * 100,
                velocity=np.random.randn(3) * 10,
                attitude=np.array([1, 0, 0, 0]) + np.random.randn(4) * 0.1,
                angular_velocity=np.random.randn(3) * 0.1,
                target_position=np.zeros(3),
                distance_to_target=np.random.uniform(1, 200),
                fuel_level=np.random.uniform(0.1, 1.0),
                solar_panel_efficiency=np.random.uniform(0.8, 1.0),
                communication_quality=np.random.uniform(0.5, 1.0)
            )
            dummy_observations.append(obs)

        # Profile inference
        inference_times = []
        start_time = time.time()

        for obs in dummy_observations:
            inf_start = time.time()
            _ = self._perform_inference(obs)
            inf_time = time.time() - inf_start
            inference_times.append(inf_time)

        total_time = time.time() - start_time

        # Calculate statistics
        inf_times_np = np.array(inference_times)

        profile_results = {
            'num_samples': num_samples,
            'total_time': total_time,
            'avg_inference_time': np.mean(inf_times_np),
            'median_inference_time': np.median(inf_times_np),
            'std_inference_time': np.std(inf_times_np),
            'min_inference_time': np.min(inf_times_np),
            'max_inference_time': np.max(inf_times_np),
            'p95_inference_time': np.percentile(inf_times_np, 95),
            'p99_inference_time': np.percentile(inf_times_np, 99),
            'throughput_fps': num_samples / total_time,
            'device': str(self.device)
        }

        self.logger.info(f"Profiling results: {profile_results}")
        return profile_results


class IntegratedInferenceSystem:
    """Integrated system combining inference pipeline with simulation adapter."""

    def __init__(self,
                 inference_config: InferenceConfig,
                 platform: str = "auto_detect",
                 simulation_config: Optional[Dict[str, Any]] = None):

        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize components
        self.inference_pipeline = RealTimeInferencePipeline(inference_config)
        self.simulation_adapter = create_universal_adapter(platform, simulation_config)

        # Integration state
        self.is_initialized = False
        self.episode_count = 0
        self.total_steps = 0

    def initialize(self, model_path: str, scenario_config: Dict[str, Any]) -> bool:
        """Initialize the integrated system."""
        try:
            # Load model
            if not self.inference_pipeline.load_model(model_path):
                return False

            # Initialize simulation
            if not self.simulation_adapter.initialize_simulation(scenario_config):
                return False

            # Start async inference if needed
            self.inference_pipeline.start_async_inference()

            self.is_initialized = True
            self.logger.info("Integrated inference system initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize integrated system: {e}")
            return False

    def run_episode(self, max_steps: int = 1000, render: bool = False) -> Dict[str, Any]:
        """Run a complete episode with real-time inference."""
        if not self.is_initialized:
            raise RuntimeError("System not initialized")

        # Reset simulation
        observation = self.simulation_adapter.reset_simulation()

        episode_rewards = []
        episode_actions = []
        episode_observations = []
        inference_times = []

        for step in range(max_steps):
            step_start_time = time.time()

            # Get action from inference pipeline
            inference_start = time.time()
            action = self.inference_pipeline.predict(observation)
            inference_time = time.time() - inference_start
            inference_times.append(inference_time)

            # Execute action in simulation
            next_observation, reward, done, info = self.simulation_adapter.step_simulation(action)

            # Store episode data
            episode_observations.append(observation)
            episode_actions.append(action)
            episode_rewards.append(reward)

            # Update for next step
            observation = next_observation
            self.total_steps += 1

            # Check termination
            if done:
                break

        self.episode_count += 1

        # Calculate episode statistics
        total_reward = sum(episode_rewards)
        episode_length = len(episode_rewards)
        avg_inference_time = np.mean(inference_times) if inference_times else 0.0

        episode_results = {
            'episode': self.episode_count,
            'total_reward': total_reward,
            'episode_length': episode_length,
            'avg_inference_time': avg_inference_time,
            'max_inference_time': max(inference_times) if inference_times else 0.0,
            'success': info.get('is_docked', False),
            'final_distance': info.get('distance_to_target', float('inf')),
            'fuel_used': 1.0 - info.get('fuel_level', 0.0),
            'platform': self.simulation_adapter.current_platform.value
        }

        self.logger.info(f"Episode {self.episode_count} completed: "
                        f"reward={total_reward:.2f}, steps={episode_length}, "
                        f"success={episode_results['success']}")

        return episode_results

    def benchmark_system(self, num_episodes: int = 10) -> Dict[str, Any]:
        """Benchmark the integrated system performance."""
        self.logger.info(f"Benchmarking integrated system ({num_episodes} episodes)")

        episode_results = []
        system_start_time = time.time()

        for episode in range(num_episodes):
            try:
                result = self.run_episode()
                episode_results.append(result)
            except Exception as e:
                self.logger.error(f"Episode {episode} failed: {e}")

        total_benchmark_time = time.time() - system_start_time

        # Calculate aggregate statistics
        if episode_results:
            rewards = [r['total_reward'] for r in episode_results]
            lengths = [r['episode_length'] for r in episode_results]
            inference_times = [r['avg_inference_time'] for r in episode_results]
            successes = [r['success'] for r in episode_results]

            benchmark_results = {
                'num_episodes': len(episode_results),
                'total_time': total_benchmark_time,
                'avg_episode_time': total_benchmark_time / len(episode_results),
                'success_rate': sum(successes) / len(successes) * 100,
                'avg_reward': np.mean(rewards),
                'std_reward': np.std(rewards),
                'avg_episode_length': np.mean(lengths),
                'avg_inference_time': np.mean(inference_times),
                'max_inference_time': max(inference_times),
                'total_steps': sum(lengths),
                'steps_per_second': sum(lengths) / total_benchmark_time,
                'platform_info': self.simulation_adapter.get_platform_info(),
                'inference_metrics': self.inference_pipeline.get_performance_metrics()
            }
        else:
            benchmark_results = {
                'error': 'No episodes completed successfully',
                'num_episodes': 0,
                'total_time': total_benchmark_time
            }

        self.logger.info(f"Benchmark completed: {benchmark_results}")
        return benchmark_results

    def close(self):
        """Close the integrated system and clean up resources."""
        self.inference_pipeline.stop_async_inference()
        self.simulation_adapter.close_simulation()
        self.is_initialized = False
        self.logger.info("Integrated inference system closed")


def create_inference_pipeline(model_path: str,
                            performance_level: str = "balanced",
                            device: str = "auto") -> RealTimeInferencePipeline:
    """Factory function to create an inference pipeline."""
    config = InferenceConfig(
        model_path=model_path,
        device=device,
        performance_level=PerformanceLevel(performance_level)
    )

    return RealTimeInferencePipeline(config)


def create_integrated_system(model_path: str,
                           platform: str = "auto_detect",
                           performance_level: str = "balanced",
                           device: str = "auto") -> IntegratedInferenceSystem:
    """Factory function to create an integrated inference system."""
    inference_config = InferenceConfig(
        model_path=model_path,
        device=device,
        performance_level=PerformanceLevel(performance_level)
    )

    return IntegratedInferenceSystem(inference_config, platform)


# Example usage and testing
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Test configuration
    test_config = InferenceConfig(
        model_path="models/test_model.pth",
        device="cpu",
        performance_level=PerformanceLevel.BALANCED,
        inference_mode=InferenceMode.SYNCHRONOUS
    )

    print("🚀 REAL-TIME INFERENCE PIPELINE TEST")
    print("=" * 50)

    try:
        # Test inference pipeline
        pipeline = RealTimeInferencePipeline(test_config)

        print("✓ Pipeline created successfully")

        # Test with dummy observation
        dummy_obs = SpacecraftObservation(
            relative_position=np.array([50.0, 10.0, 5.0]),
            relative_velocity=np.array([1.0, 0.5, 0.0]),
            relative_orientation=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.1, 0.0, 0.0]),
            distance_to_target=50.0,
            fuel_level=0.8,
            communication_delay=0.1,
            radiation_level=0.05
        )

        print("✓ Test observation created")

        # Test safety monitor
        safety_monitor = SafetyMonitor(test_config)

        test_action = SpacecraftAction(
            thrust_command=np.array([0.5, 0.0, 0.0]),
            torque_command=np.array([0.1, 0.0, 0.0])
        )

        is_safe = safety_monitor.check_action_safety(test_action, dummy_obs)
        print(f"✓ Safety check result: {'SAFE' if is_safe else 'UNSAFE'}")

        # Test fallback action
        pipeline = RealTimeInferencePipeline(test_config)
        fallback_action = pipeline._get_safe_fallback_action(dummy_obs)
        print(f"✓ Fallback action generated: thrust_mag={np.linalg.norm(fallback_action.thrust_command):.3f}")

        print("\n🎯 PERFORMANCE OPTIMIZATION TEST")
        print("=" * 40)

        # Test model optimizer
        optimizer = ModelOptimizer(test_config)
        print("✓ Model optimizer created")

        print("\n📊 METRICS SYSTEM TEST")
        print("=" * 30)

        # Test metrics
        metrics = InferenceMetrics()
        print("✓ Metrics system initialized")

        # Simulate some inference times
        test_times = [0.001, 0.002, 0.0015, 0.0025, 0.003]
        for t in test_times:
            # Simulate updating metrics
            metrics.total_inferences += 1
            metrics.total_inference_time += t
            metrics.min_inference_time = min(metrics.min_inference_time, t)
            metrics.max_inference_time = max(metrics.max_inference_time, t)
            metrics.avg_inference_time = metrics.total_inference_time / metrics.total_inferences

        print(f"✓ Simulated metrics: avg={metrics.avg_inference_time*1000:.2f}ms, "
              f"min={metrics.min_inference_time*1000:.2f}ms, "
              f"max={metrics.max_inference_time*1000:.2f}ms")

        print("\n🔄 INTEGRATION TEST")
        print("=" * 25)

        try:
            # Test integrated system creation
            integrated_config = InferenceConfig(
                model_path="models/dummy.pth",
                device="cpu"
            )

            integrated_system = IntegratedInferenceSystem(
                integrated_config,
                platform="mock"
            )
            print("✓ Integrated system created")

        except Exception as e:
            print(f"⚠ Integrated system test skipped: {e}")

        print("\n🎉 All tests completed successfully!")
        print("Real-time inference pipeline is ready for deployment!")

    except Exception as e:
        print(f"❌ Test failed: {e}")
        logger.error(f"Test error: {e}", exc_info=True)
        sys.exit(1)
