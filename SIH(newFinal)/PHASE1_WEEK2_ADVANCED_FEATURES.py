#!/usr/bin/env python3
"""
PHASE 1 - WEEK 2: ADVANCED FEATURES IMPLEMENTATION PLAN
AUTONOMOUS SPACECRAFT AI - INTELLIGENCE AMPLIFICATION

This module provides the comprehensive implementation plan for Week 2 of Phase 1,
focusing on advanced AI features that enhance the spacecraft's autonomous capabilities
beyond basic docking operations.

Week 2 Objectives:
- Meta-Learning for rapid mission adaptation
- Predictive sensor fusion and failure detection
- Advanced mission planning with hierarchical decomposition
- Continual learning without catastrophic forgetting
- Multi-objective optimization with dynamic priorities

Target Capabilities:
- Adapt to new mission types in <10 examples
- Predict sensor failures 30 seconds before occurrence
- Plan multi-stage missions autonomously
- Learn continuously without performance degradation
- Handle conflicting objectives with intelligent trade-offs

Author: Autonomous Spacecraft AI Team
Date: January 2025
Phase: 1 - Core Optimization & Production Readiness
Week: 2 - Advanced Features Implementation
Status: INTELLIGENCE AMPLIFICATION
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
import time
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime, timedelta
from collections import deque, defaultdict
from abc import ABC, abstractmethod
import threading
import queue
from enum import Enum
import warnings

# Advanced ML imports
try:
    import torch.distributions as dist
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    ADVANCED_ML_AVAILABLE = True
except ImportError:
    ADVANCED_ML_AVAILABLE = False
    warnings.warn("Advanced ML features not available")

# Memory efficient implementations
try:
    from torch.utils.checkpoint import checkpoint
    MEMORY_EFFICIENT_AVAILABLE = True
except ImportError:
    MEMORY_EFFICIENT_AVAILABLE = False


class MissionType(Enum):
    """Enumeration of different mission types for adaptation."""
    DOCKING = "docking"
    ORBITAL_INSERTION = "orbital_insertion"
    DEBRIS_AVOIDANCE = "debris_avoidance"
    FORMATION_FLYING = "formation_flying"
    ASTEROID_MINING = "asteroid_mining"
    DEEP_SPACE_CRUISE = "deep_space_cruise"
    EMERGENCY_MANEUVER = "emergency_maneuver"
    MAINTENANCE_OPERATION = "maintenance_operation"


@dataclass
class MetaLearningConfig:
    """Configuration for meta-learning system."""

    # Meta-learning parameters
    inner_learning_rate: float = 0.01
    outer_learning_rate: float = 0.001
    num_inner_steps: int = 5
    num_tasks_per_batch: int = 8
    support_set_size: int = 10
    query_set_size: int = 15

    # Model architecture
    meta_hidden_dim: int = 256
    task_embedding_dim: int = 64
    adaptation_layers: List[str] = field(default_factory=lambda: ["policy_head", "value_head"])

    # Training settings
    max_adaptation_steps: int = 10
    adaptation_threshold: float = 0.1
    memory_buffer_size: int = 1000

    # Advanced features
    enable_gradient_checkpointing: bool = True
    enable_second_order_gradients: bool = True
    enable_task_curriculum: bool = True


@dataclass
class SensorFusionConfig:
    """Configuration for predictive sensor fusion."""

    # Sensor types and parameters
    sensor_types: List[str] = field(default_factory=lambda: [
        "camera", "lidar", "radar", "imu", "star_tracker", "magnetometer"
    ])
    prediction_horizon: int = 30  # seconds
    fusion_update_rate: float = 10.0  # Hz

    # Failure prediction
    failure_prediction_window: int = 100  # time steps
    failure_threshold: float = 0.7
    uncertainty_threshold: float = 0.8

    # Adaptive parameters
    enable_adaptive_fusion: bool = True
    enable_sensor_selection: bool = True
    enable_quality_assessment: bool = True

    # Robustness settings
    min_sensors_required: int = 3
    max_sensor_failures: int = 2
    graceful_degradation: bool = True


@dataclass
class MissionPlanningConfig:
    """Configuration for advanced mission planning."""

    # Planning parameters
    planning_horizon: int = 1000  # time steps
    replanning_frequency: float = 1.0  # Hz
    max_planning_depth: int = 5

    # Hierarchical decomposition
    enable_hierarchical_planning: bool = True
    abstraction_levels: int = 3
    temporal_abstraction: bool = True

    # Multi-objective optimization
    objectives: List[str] = field(default_factory=lambda: [
        "fuel_efficiency", "time_optimality", "safety", "mission_success"
    ])
    objective_weights: Dict[str, float] = field(default_factory=lambda: {
        "fuel_efficiency": 0.3,
        "time_optimality": 0.2,
        "safety": 0.4,
        "mission_success": 0.1
    })

    # Constraint handling
    hard_constraints: List[str] = field(default_factory=lambda: [
        "collision_avoidance", "fuel_limits", "communication_windows"
    ])
    soft_constraints: List[str] = field(default_factory=lambda: [
        "power_consumption", "thermal_limits", "attitude_constraints"
    ])


class MetaLearningAgent(nn.Module):
    """
    Meta-Learning Agent for Rapid Mission Adaptation

    Implements Model-Agnostic Meta-Learning (MAML) for spacecraft missions.
    Enables rapid adaptation to new mission types with minimal examples.
    """

    def __init__(self, config: MetaLearningConfig, base_model: nn.Module):
        super().__init__()
        self.config = config
        self.base_model = base_model
        self.logger = logging.getLogger("MetaLearningAgent")

        # Meta-learning components
        self.task_encoder = self._build_task_encoder()
        self.adaptation_network = self._build_adaptation_network()

        # Memory for experiences
        self.task_memory = defaultdict(list)
        self.adaptation_history = deque(maxlen=config.memory_buffer_size)

        # Performance tracking
        self.adaptation_metrics = {
            "tasks_learned": 0,
            "avg_adaptation_steps": 0.0,
            "adaptation_success_rate": 0.0,
            "transfer_efficiency": 0.0
        }

        self.logger.info("Meta-learning agent initialized")

    def _build_task_encoder(self) -> nn.Module:
        """Build task encoder for mission type classification."""

        class TaskEncoder(nn.Module):
            def __init__(self, input_dim: int, embedding_dim: int):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, embedding_dim)
                )

            def forward(self, task_data):
                return self.encoder(task_data)

        return TaskEncoder(21, self.config.task_embedding_dim)

    def _build_adaptation_network(self) -> nn.Module:
        """Build adaptation network for fast parameter updates."""

        class AdaptationNetwork(nn.Module):
            def __init__(self, base_params: int, hidden_dim: int):
                super().__init__()
                self.adaptation_layers = nn.Sequential(
                    nn.Linear(base_params + 64, hidden_dim),  # +64 for task embedding
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, base_params)
                )

            def forward(self, base_params, task_embedding):
                combined = torch.cat([base_params, task_embedding], dim=-1)
                return self.adaptation_layers(combined)

        # Count base model parameters
        base_param_count = sum(p.numel() for p in self.base_model.parameters())

        return AdaptationNetwork(base_param_count, self.config.meta_hidden_dim)

    def adapt_to_mission(self, mission_type: MissionType,
                        support_data: List[Tuple[torch.Tensor, torch.Tensor]],
                        max_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Rapidly adapt to new mission type using few examples.

        Args:
            mission_type: Type of mission to adapt to
            support_data: List of (observation, action) pairs for adaptation
            max_steps: Maximum adaptation steps (uses config default if None)

        Returns:
            Dictionary with adaptation results and metrics
        """

        self.logger.info(f"Adapting to mission type: {mission_type.value}")

        adaptation_start = time.time()
        max_steps = max_steps or self.config.max_adaptation_steps

        # Encode task
        task_embedding = self._encode_mission_type(mission_type, support_data)

        # Store original parameters
        original_params = parameters_to_vector(self.base_model.parameters()).clone()

        # Adaptation loop
        adaptation_losses = []
        best_loss = float('inf')
        best_params = original_params.clone()

        for step in range(max_steps):
            # Inner loop: adapt on support set
            adapted_params = self._inner_adaptation_step(
                original_params, task_embedding, support_data
            )

            # Evaluate on support set (in real implementation, use separate query set)
            adaptation_loss = self._evaluate_adaptation(adapted_params, support_data)
            adaptation_losses.append(adaptation_loss)

            # Track best adaptation
            if adaptation_loss < best_loss:
                best_loss = adaptation_loss
                best_params = adapted_params.clone()

            # Early stopping
            if adaptation_loss < self.config.adaptation_threshold:
                self.logger.info(f"Adaptation converged at step {step}")
                break

        # Apply best adapted parameters
        vector_to_parameters(best_params, self.base_model.parameters())

        # Record adaptation metrics
        adaptation_time = time.time() - adaptation_start
        adaptation_result = {
            "mission_type": mission_type.value,
            "adaptation_steps": step + 1,
            "final_loss": best_loss,
            "adaptation_time": adaptation_time,
            "convergence_curve": adaptation_losses,
            "success": best_loss < self.config.adaptation_threshold
        }

        # Update memory and metrics
        self.adaptation_history.append(adaptation_result)
        self._update_adaptation_metrics(adaptation_result)

        self.logger.info(f"Adaptation completed in {adaptation_time:.2f}s with loss {best_loss:.4f}")

        return adaptation_result

    def _encode_mission_type(self, mission_type: MissionType,
                           support_data: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Encode mission type and support data into task embedding."""

        # Simple approach: average support observations as task representation
        if support_data:
            observations = torch.stack([obs for obs, _ in support_data])
            task_representation = observations.mean(dim=0)
        else:
            # Fallback: zero vector
            task_representation = torch.zeros(21)

        # Encode task
        task_embedding = self.task_encoder(task_representation.unsqueeze(0))

        return task_embedding.squeeze(0)

    def _inner_adaptation_step(self, base_params: torch.Tensor,
                             task_embedding: torch.Tensor,
                             support_data: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Perform one inner adaptation step."""

        # Generate parameter updates using adaptation network
        param_updates = self.adaptation_network(base_params.unsqueeze(0), task_embedding.unsqueeze(0))

        # Apply updates with learning rate
        adapted_params = base_params + self.config.inner_learning_rate * param_updates.squeeze(0)

        return adapted_params

    def _evaluate_adaptation(self, adapted_params: torch.Tensor,
                           support_data: List[Tuple[torch.Tensor, torch.Tensor]]) -> float:
        """Evaluate adaptation quality on support data."""

        # Temporarily apply adapted parameters
        original_params = parameters_to_vector(self.base_model.parameters()).clone()
        vector_to_parameters(adapted_params, self.base_model.parameters())

        total_loss = 0.0

        try:
            self.base_model.eval()
            with torch.no_grad():
                for obs, target_action in support_data:
                    pred_action = self.base_model(obs.unsqueeze(0))
                    loss = F.mse_loss(pred_action, target_action.unsqueeze(0))
                    total_loss += loss.item()

        finally:
            # Restore original parameters
            vector_to_parameters(original_params, self.base_model.parameters())

        return total_loss / len(support_data) if support_data else float('inf')

    def _update_adaptation_metrics(self, result: Dict[str, Any]):
        """Update adaptation performance metrics."""

        self.adaptation_metrics["tasks_learned"] += 1

        # Update running averages
        n = self.adaptation_metrics["tasks_learned"]
        old_avg_steps = self.adaptation_metrics["avg_adaptation_steps"]
        self.adaptation_metrics["avg_adaptation_steps"] = (
            old_avg_steps * (n - 1) + result["adaptation_steps"]
        ) / n

        # Update success rate
        successes = sum(1 for r in self.adaptation_history if r["success"])
        self.adaptation_metrics["adaptation_success_rate"] = successes / len(self.adaptation_history)

    def get_adaptation_report(self) -> Dict[str, Any]:
        """Generate comprehensive adaptation performance report."""

        return {
            "timestamp": datetime.now().isoformat(),
            "metrics": self.adaptation_metrics.copy(),
            "recent_adaptations": list(self.adaptation_history)[-10:],  # Last 10
            "mission_type_coverage": self._get_mission_coverage(),
            "performance_trends": self._analyze_adaptation_trends()
        }

    def _get_mission_coverage(self) -> Dict[str, int]:
        """Get coverage of different mission types."""

        coverage = defaultdict(int)
        for result in self.adaptation_history:
            coverage[result["mission_type"]] += 1

        return dict(coverage)

    def _analyze_adaptation_trends(self) -> Dict[str, Any]:
        """Analyze trends in adaptation performance."""

        if len(self.adaptation_history) < 5:
            return {"status": "insufficient_data"}

        recent_losses = [r["final_loss"] for r in list(self.adaptation_history)[-10:]]
        recent_times = [r["adaptation_time"] for r in list(self.adaptation_history)[-10:]]

        return {
            "avg_recent_loss": np.mean(recent_losses),
            "avg_recent_time": np.mean(recent_times),
            "loss_trend": "improving" if recent_losses[-1] < recent_losses[0] else "degrading",
            "time_trend": "faster" if recent_times[-1] < recent_times[0] else "slower"
        }


class PredictiveSensorFusion(nn.Module):
    """
    Predictive Sensor Fusion System

    Performs multi-modal sensor fusion with predictive failure detection
    and adaptive sensor selection for robust spacecraft operations.
    """

    def __init__(self, config: SensorFusionConfig):
        super().__init__()
        self.config = config
        self.logger = logging.getLogger("PredictiveSensorFusion")

        # Sensor fusion architecture
        self.sensor_encoders = self._build_sensor_encoders()
        self.fusion_network = self._build_fusion_network()
        self.failure_predictor = self._build_failure_predictor()
        self.uncertainty_estimator = self._build_uncertainty_estimator()

        # Sensor state tracking
        self.sensor_health = {sensor: 1.0 for sensor in config.sensor_types}
        self.sensor_history = {sensor: deque(maxlen=config.failure_prediction_window)
                              for sensor in config.sensor_types}
        self.failure_predictions = {sensor: deque(maxlen=100)
                                  for sensor in config.sensor_types}

        # Performance metrics
        self.fusion_metrics = {
            "fusion_accuracy": 0.0,
            "prediction_accuracy": 0.0,
            "false_positive_rate": 0.0,
            "early_warning_success": 0.0
        }

        self.logger.info("Predictive sensor fusion system initialized")

    def _build_sensor_encoders(self) -> nn.ModuleDict:
        """Build individual encoders for each sensor type."""

        encoders = nn.ModuleDict()

        for sensor_type in self.config.sensor_types:
            if sensor_type == "camera":
                # Vision encoder (simplified)
                encoders[sensor_type] = nn.Sequential(
                    nn.Linear(64, 32),  # Assume preprocessed features
                    nn.ReLU(),
                    nn.Linear(32, 16)
                )
            elif sensor_type in ["lidar", "radar"]:
                # Point cloud encoder
                encoders[sensor_type] = nn.Sequential(
                    nn.Linear(32, 24),
                    nn.ReLU(),
                    nn.Linear(24, 16)
                )
            elif sensor_type in ["imu", "magnetometer"]:
                # Inertial sensor encoder
                encoders[sensor_type] = nn.Sequential(
                    nn.Linear(6, 12),
                    nn.ReLU(),
                    nn.Linear(12, 8)
                )
            elif sensor_type == "star_tracker":
                # Attitude sensor encoder
                encoders[sensor_type] = nn.Sequential(
                    nn.Linear(4, 8),  # Quaternion input
                    nn.ReLU(),
                    nn.Linear(8, 6)
                )

        return encoders

    def _build_fusion_network(self) -> nn.Module:
        """Build multi-modal fusion network with attention."""

        class AttentionFusionNetwork(nn.Module):
            def __init__(self, num_sensors: int, feature_dim: int = 16):
                super().__init__()
                self.num_sensors = num_sensors
                self.feature_dim = feature_dim

                # Attention mechanism
                self.attention = nn.MultiheadAttention(
                    embed_dim=feature_dim,
                    num_heads=4,
                    batch_first=True
                )

                # Fusion layers
                self.fusion_layers = nn.Sequential(
                    nn.Linear(feature_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 21),  # Output state dimension
                    nn.Tanh()
                )

            def forward(self, sensor_features: Dict[str, torch.Tensor],
                       sensor_weights: Dict[str, float]):
                # Combine features with weights
                weighted_features = []
                for sensor, features in sensor_features.items():
                    weight = sensor_weights.get(sensor, 1.0)
                    weighted_features.append(features * weight)

                # Stack for attention
                if weighted_features:
                    stacked_features = torch.stack(weighted_features, dim=1)  # [batch, sensors, features]

                    # Apply attention
                    attended_features, attention_weights = self.attention(
                        stacked_features, stacked_features, stacked_features
                    )

                    # Pool attended features
                    fused_features = attended_features.mean(dim=1)
                else:
                    # Fallback: zero features
                    fused_features = torch.zeros(1, self.feature_dim)

                # Generate final state estimate
                state_estimate = self.fusion_layers(fused_features)

                return state_estimate, attention_weights if weighted_features else None

        return AttentionFusionNetwork(len(self.config.sensor_types))

    def _build_failure_predictor(self) -> nn.Module:
        """Build sensor failure prediction network."""

        class FailurePredictor(nn.Module):
            def __init__(self, history_length: int = 100):
                super().__init__()
                self.history_length = history_length

                # LSTM for temporal pattern recognition
                self.lstm = nn.LSTM(
                    input_size=8,  # Sensor health metrics
                    hidden_size=32,
                    num_layers=2,
                    batch_first=True
                )

                # Classification head
                self.classifier = nn.Sequential(
                    nn.Linear(32, 16),
                    nn.ReLU(),
                    nn.Linear(16, 1),
                    nn.Sigmoid()
                )

            def forward(self, sensor_history: torch.Tensor):
                lstm_out, _ = self.lstm(sensor_history)
                failure_prob = self.classifier(lstm_out[:, -1, :])  # Last timestep
                return failure_prob

        return FailurePredictor(self.config.failure_prediction_window)

    def _build_uncertainty_estimator(self) -> nn.Module:
        """Build uncertainty estimation network."""

        class UncertaintyEstimator(nn.Module):
            def __init__(self, input_dim: int = 21):
                super().__init__()
                self.uncertainty_head = nn.Sequential(
                    nn.Linear(input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 16),
                    nn.ReLU(),
                    nn.Linear(16, input_dim),
                    nn.Softplus()  # Ensure positive uncertainty
                )

            def forward(self, state_estimate: torch.Tensor):
                uncertainty = self.uncertainty_head(state_estimate)
                return uncertainty

        return UncertaintyEstimator()

    def process_sensors(self, sensor_data: Dict[str, torch.Tensor],
                       predict_failures: bool = True) -> Dict[str, Any]:
        """
        Process multi-modal sensor data with fusion and failure prediction.

        Args:
            sensor_data: Dictionary of sensor measurements
            predict_failures: Whether to run failure prediction

        Returns:
            Dictionary with fused state estimate and diagnostics
        """

        processing_start = time.time()

        # Encode sensor data
        sensor_features = {}
        sensor_health_current = {}

        for sensor_type, data in sensor_data.items():
            if sensor_type in self.sensor_encoders:
                # Encode sensor data
                features = self.sensor_encoders[sensor_type](data)
                sensor_features[sensor_type] = features

                # Assess sensor health (simplified)
                health = self._assess_sensor_health(sensor_type, data, features)
                sensor_health_current[sensor_type] = health
                self.sensor_health[sensor_type] = health

                # Update sensor history
                self.sensor_history[sensor_type].append({
                    "timestamp": time.time(),
                    "health": health,
                    "data_quality": self._assess_data_quality(data),
                    "noise_level": self._estimate_noise_level(data)
                })

        # Predict sensor failures
        failure_predictions = {}
        if predict_failures:
            failure_predictions = self._predict_sensor_failures()

        # Compute sensor weights based on health and predictions
        sensor_weights = self._compute_sensor_weights(sensor_health_current, failure_predictions)

        # Perform sensor fusion
        fused_state, attention_weights = self.fusion_network(sensor_features, sensor_weights)

        # Estimate uncertainty
        state_uncertainty = self.uncertainty_estimator(fused_state)

        # Update performance metrics
        processing_time = time.time() - processing_start

        result = {
            "fused_state": fused_state,
            "state_uncertainty": state_uncertainty,
            "sensor_health": sensor_health_current,
            "failure_predictions": failure_predictions,
            "sensor_weights": sensor_weights,
            "attention_weights": attention_weights,
            "processing_time_ms": processing_time * 1000,
            "active_sensors": list(sensor_features.keys()),
            "degraded_sensors": [s for s, h in sensor_health_current.items() if h < 0.8]
        }

        return result

    def _assess_sensor_health(self, sensor_type: str, raw_data: torch.Tensor,
                            features: torch.Tensor) -> float:
        """Assess current health of a sensor."""

        # Simple heuristics for sensor health
        health = 1.0

        # Check for NaN or infinite values
        if torch.isnan(raw_data).any() or torch.isinf(raw_data).any():
            health *= 0.1

        # Check data range (sensor-specific)
        data_range = raw_data.max() - raw_data.min()
        if data_range < 0.01:  # Too little variation
            health *= 0.7
        elif data_range > 100:  # Too much variation
            health *= 0.8

        # Check feature quality
        if torch.isnan(features).any():
            health *= 0.5

        return max(0.0, min(1.0, health))

    def _assess_data_quality(self, data: torch.Tensor) -> float:
        """Assess quality of sensor data."""

        if data.numel() == 0:
            return 0.0

        # SNR estimation
        signal_power = data.var()
        noise_estimate = (data[1:] - data[:-1]).var() if data.numel() > 1 else 0.1
        snr = signal_power / (noise_estimate + 1e-8)

        # Convert to quality score
        quality = torch.tanh(snr / 10.0).item()

        return max(0.0, min(1.0, quality))

    def _estimate_noise_level(self, data: torch.Tensor) -> float:
        """Estimate noise level in sensor data."""

        if data.numel() <= 1:
            return 0.5

        # Estimate noise using high-frequency content
        diff = data[1:] - data[:-1]
        noise_level = diff.std().item()

        return max(0.0, min(1.0, noise_level))

    def _predict_sensor_failures(self) -> Dict[str, Dict[str, Any]]:
        """Predict potential sensor failures."""

        predictions = {}

        for sensor_type, history in self.sensor_history.items():
            if len(history) < 10:  # Need minimum history
                predictions[sensor_type] = {
                    "failure_probability": 0.0,
                    "time_to_failure": float('inf'),
                    "confidence": 0.0
                }
                continue

            # Prepare history tensor
            history_data = []
            for entry in list(history)[-50:]:  # Last 50 entries
                history_data.append([
                    entry["health"],
                    entry["data_quality"],
                    entry["noise_level"],
                    1.0,  # Placeholder for additional metrics
                    0.0, 0.0, 0.0, 0.0  # Padding to 8 features
                ])

            if len(history_data) < 5:
                predictions[sensor_type] = {
                    "failure_probability": 0.0,
                    "time_to_failure": float('inf'),
                    "confidence": 0.0
                }
                continue

            history_tensor = torch.tensor(history_data).unsqueeze(0)  # Add batch dim

            # Predict failure probability
            failure_prob = self.failure_predictor(history_tensor).item()

            # Estimate time to failure (simplified)
            if failure_prob > self.config.failure_threshold:
                # Exponential decay model
                health_trend = np.diff([entry["health"] for entry in list(history)[-10:]])
                avg_degradation = np.mean(health_trend) if len(health_trend) > 0 else 0.0

                if avg_degradation < -0.001:  # Degrading
                    time_to_failure = max(1.0, -0.1 / avg_degradation)  # When health hits 0.1
                else:
                    time_to_failure = float('inf')
            else:
                time_to_failure = float('inf')

            predictions[sensor_type] = {
                "failure_probability": failure_prob,
                "time_to_failure": time_to_failure,
                "confidence": min(1.0, len(history_data) / 50.0)
            }

            # Store prediction for metrics
            self.failure_predictions[sensor_type].append({
                "timestamp": time.time(),
                "prediction": failure_prob,
                "actual_health": self.sensor_health[sensor_type]
            })

        return predictions

    def _compute_sensor_weights(self, current_health: Dict[str, float],
                              failure_predictions: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        """Compute adaptive weights for sensor fusion."""

        weights = {}

        for sensor_type in self.config.sensor_types:
            health = current_health.get(sensor_type, 0.0)
            failure_prob = failure_predictions.get(sensor_type, {}).get("failure_probability", 0.0)

            # Base weight from health
            weight = health

            # Reduce weight based on failure prediction
            weight *= (1.0 - failure_prob)

            # Minimum weight for active sensors
            if health > 0.1:
                weight = max(weight, 0.1)

            weights[sensor_type] = weight

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}

        return weights

    def get_sensor_report(self) -> Dict[str, Any]:
        """Generate comprehensive sensor system report."""

        return {
            "timestamp": datetime.now().isoformat(),
            "sensor_health": self.sensor_health.copy(),
            "active_sensors": [s for s, h in self.sensor_health.items() if h > 0.5],
