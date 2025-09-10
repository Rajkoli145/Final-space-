#!/usr/bin/env python3
"""
Advanced Sensor Processing for Deep Space Spacecraft Docking

This module implements sophisticated sensor processing and fusion systems
specifically designed for spacecraft operating in deep space environments
where sensor degradation, radiation effects, and equipment failures are
common challenges.

Key Features:
- Multi-modal sensor fusion (camera, LiDAR, radar, IMU, star trackers)
- Radiation-induced noise modeling and compensation
- Adaptive sensor weighting based on reliability assessment
- Sensor failure detection and compensation
- Kalman filtering for predictive state estimation
- Uncertainty quantification for sensor measurements
- Real-time sensor calibration drift compensation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass
import math


@dataclass
class SensorConfig:
    """Configuration for sensor processing systems."""

    # Sensor types and dimensions
    camera_features: int = 512  # CNN features from camera
    lidar_points: int = 1024   # Number of LiDAR points
    radar_features: int = 128  # Radar processing features
    imu_dim: int = 6          # IMU acceleration + gyroscope
    star_tracker_dim: int = 4  # Quaternion orientation

    # Fusion network configuration
    fusion_hidden_dim: int = 256
    fusion_layers: int = 3
    attention_heads: int = 8

    # Kalman filter configuration
    state_dim: int = 12       # Position, velocity, orientation, angular velocity
    process_noise: float = 0.01
    measurement_noise: float = 0.1

    # Failure detection
    failure_threshold: float = 0.3
    min_reliable_sensors: int = 2

    # Radiation effects
    radiation_sensitivity: Dict[str, float] = None
    max_radiation_level: float = 1.0

    def __post_init__(self):
        if self.radiation_sensitivity is None:
            self.radiation_sensitivity = {
                'camera': 0.8,      # High sensitivity
                'lidar': 0.3,       # Medium sensitivity
                'radar': 0.1,       # Low sensitivity
                'imu': 0.2,         # Low sensitivity
                'star_tracker': 0.6  # Medium-high sensitivity
            }


class SensorReliabilityEstimator(nn.Module):
    """Estimates the reliability of each sensor in real-time."""

    def __init__(self, config: SensorConfig):
        super().__init__()
        self.config = config

        # Individual sensor reliability networks
        self.camera_reliability = self._create_reliability_network(config.camera_features)
        self.lidar_reliability = self._create_reliability_network(config.lidar_points)
        self.radar_reliability = self._create_reliability_network(config.radar_features)
        self.imu_reliability = self._create_reliability_network(config.imu_dim)
        self.star_tracker_reliability = self._create_reliability_network(config.star_tracker_dim)

        # Cross-sensor consistency checker
        total_features = (config.camera_features + config.lidar_points +
                         config.radar_features + config.imu_dim + config.star_tracker_dim)

        self.consistency_checker = nn.Sequential(
            nn.Linear(total_features, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.fusion_hidden_dim // 2, 5),  # One score per sensor type
            nn.Sigmoid()
        )

        # Temporal reliability tracker
        self.temporal_tracker = nn.LSTM(
            input_size=5,  # Reliability scores for 5 sensor types
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

    def _create_reliability_network(self, input_dim: int) -> nn.Module:
        """Create a reliability estimation network for a specific sensor."""
        return nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, sensor_data: Dict[str, torch.Tensor],
                radiation_level: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size = list(sensor_data.values())[0].shape[0]
        device = list(sensor_data.values())[0].device

        # Individual sensor reliability scores
        reliabilities = {}
        all_features = []

        for sensor_name, data in sensor_data.items():
            if sensor_name in ['camera', 'lidar', 'radar', 'imu', 'star_tracker']:
                reliability_net = getattr(self, f"{sensor_name}_reliability")
                base_reliability = reliability_net(data)

                # Apply radiation degradation
                radiation_sensitivity = self.config.radiation_sensitivity[sensor_name]
                radiation_factor = 1.0 - (radiation_level * radiation_sensitivity)
                radiation_factor = torch.clamp(radiation_factor, 0.1, 1.0)  # Never completely fail

                adjusted_reliability = base_reliability * radiation_factor
                reliabilities[sensor_name] = adjusted_reliability
                all_features.append(data)

        # Concatenate all sensor features for consistency check
        combined_features = torch.cat(all_features, dim=-1)
        consistency_scores = self.consistency_checker(combined_features)

        # Temporal consistency using LSTM
        reliability_values = []
        for sensor_name in ['camera', 'lidar', 'radar', 'imu', 'star_tracker']:
            rel_val = reliabilities[sensor_name]
            reliability_values.append(rel_val.squeeze(-1))  # Remove last dim

        reliability_sequence = torch.stack(reliability_values, dim=-1)  # [batch_size, 5]

        # Add sequence dimension for LSTM (assuming single timestep for now)
        reliability_sequence = reliability_sequence.unsqueeze(1)  # [batch_size, 1, 5]
        temporal_output, _ = self.temporal_tracker(reliability_sequence)
        temporal_consistency = temporal_output.squeeze(1)  # [batch_size, 5]

        # Combine individual and consistency scores
        sensor_names = ['camera', 'lidar', 'radar', 'imu', 'star_tracker']
        final_reliabilities = {}

        for i, sensor_name in enumerate(sensor_names):
            individual_score = reliabilities[sensor_name]
            consistency_score = consistency_scores[:, i:i+1]
            temporal_score = temporal_consistency[:, i:i+1]

            # Weighted combination
            final_reliability = (0.5 * individual_score +
                               0.3 * consistency_score +
                               0.2 * temporal_score)
            final_reliabilities[sensor_name] = final_reliability

        # Detect failed sensors
        failed_sensors = {}
        for sensor_name, reliability in final_reliabilities.items():
            failed_sensors[sensor_name] = (reliability < self.config.failure_threshold).squeeze(-1)

        # Stack final reliabilities properly for overall health
        reliability_stack = []
        for sensor_name in sensor_names:
            reliability_stack.append(final_reliabilities[sensor_name].squeeze(-1))
        overall_health = torch.stack(reliability_stack, dim=-1).mean(dim=-1, keepdim=True)

        return {
            'reliabilities': final_reliabilities,
            'consistency_scores': consistency_scores,
            'failed_sensors': failed_sensors,
            'overall_health': overall_health
        }


class AdaptiveSensorFusion(nn.Module):
    """Adaptive multi-modal sensor fusion with attention mechanisms."""

    def __init__(self, config: SensorConfig):
        super().__init__()
        self.config = config

        # Sensor preprocessing networks
        self.camera_processor = nn.Sequential(
            nn.Linear(config.camera_features, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim)
        )

        self.lidar_processor = nn.Sequential(
            nn.Linear(config.lidar_points, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim)
        )

        self.radar_processor = nn.Sequential(
            nn.Linear(config.radar_features, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim)
        )

        self.imu_processor = nn.Sequential(
            nn.Linear(config.imu_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim)
        )

        self.star_tracker_processor = nn.Sequential(
            nn.Linear(config.star_tracker_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim)
        )

        # Multi-head attention for sensor fusion
        self.sensor_attention = nn.MultiheadAttention(
            embed_dim=config.fusion_hidden_dim,
            num_heads=config.attention_heads,
            dropout=0.1,
            batch_first=True
        )

        # Fusion layers
        fusion_layers = []
        for i in range(config.fusion_layers):
            fusion_layers.extend([
                nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])

        self.fusion_network = nn.Sequential(*fusion_layers)

        # Output projections
        self.state_projector = nn.Linear(config.fusion_hidden_dim, config.state_dim)
        self.uncertainty_projector = nn.Linear(config.fusion_hidden_dim, config.state_dim)

        # Adaptive weight generator
        self.weight_generator = nn.Sequential(
            nn.Linear(config.fusion_hidden_dim + 5, 64),  # +5 for reliability scores
            nn.ReLU(),
            nn.Linear(64, 5),  # Weights for 5 sensor types
            nn.Softmax(dim=-1)
        )

    def forward(self, sensor_data: Dict[str, torch.Tensor],
                reliability_scores: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:

        batch_size = list(sensor_data.values())[0].shape[0]
        device = list(sensor_data.values())[0].device

        # Process each sensor type
        processed_sensors = {}
        processed_sensors['camera'] = self.camera_processor(sensor_data['camera'])
        processed_sensors['lidar'] = self.lidar_processor(sensor_data['lidar'])
        processed_sensors['radar'] = self.radar_processor(sensor_data['radar'])
        processed_sensors['imu'] = self.imu_processor(sensor_data['imu'])
        processed_sensors['star_tracker'] = self.star_tracker_processor(sensor_data['star_tracker'])

        # Stack processed sensors for attention
        sensor_stack = torch.stack(list(processed_sensors.values()), dim=1)  # [batch, 5, hidden_dim]

        # Apply self-attention across sensors
        attended_sensors, attention_weights = self.sensor_attention(
            sensor_stack, sensor_stack, sensor_stack
        )

        # Adaptive weighting based on reliability
        reliability_values_list = list(reliability_scores.values())

        # Ensure all reliability values are properly shaped [batch, 1] -> [batch]
        reliability_flat = []
        for rel_val in reliability_values_list:
            if len(rel_val.shape) == 2 and rel_val.shape[1] == 1:
                reliability_flat.append(rel_val.squeeze(-1))  # [batch, 1] -> [batch]
            else:
                reliability_flat.append(rel_val.flatten()[:reliability_values_list[0].shape[0]])  # Take first batch_size elements

        reliability_tensor = torch.stack(reliability_flat, dim=-1)  # [batch, 5]

        # Create context for weight generation
        mean_attended = attended_sensors.mean(dim=1)  # [batch, hidden_dim]
        weight_context = torch.cat([mean_attended, reliability_tensor], dim=-1)
        adaptive_weights = self.weight_generator(weight_context)  # [batch, 5]

        # Apply adaptive weights
        weighted_sensors = attended_sensors * adaptive_weights.unsqueeze(-1)  # [batch, 5, hidden_dim]

        # Fuse weighted sensor information
        fused_representation = weighted_sensors.sum(dim=1)  # [batch, hidden_dim]

        # Process through fusion layers
        fused_features = self.fusion_network(fused_representation)

        # Generate outputs
        fused_state = self.state_projector(fused_features)
        state_uncertainty = F.softplus(self.uncertainty_projector(fused_features))

        return {
            'fused_state': fused_state,
            'state_uncertainty': state_uncertainty,
            'attention_weights': attention_weights,
            'adaptive_weights': adaptive_weights,
            'sensor_contributions': weighted_sensors
        }


class PredictiveKalmanFilter(nn.Module):
    """Neural Kalman filter for predictive state estimation."""

    def __init__(self, config: SensorConfig):
        super().__init__()
        self.config = config
        self.state_dim = config.state_dim

        # Learned system dynamics
        self.dynamics_network = nn.Sequential(
            nn.Linear(config.state_dim + 6, config.fusion_hidden_dim),  # +6 for control actions
            nn.ReLU(),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.fusion_hidden_dim, config.state_dim)
        )

        # Learned measurement model
        self.measurement_network = nn.Sequential(
            nn.Linear(config.state_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.fusion_hidden_dim, config.state_dim)
        )

        # Adaptive noise estimation
        self.process_noise_estimator = nn.Sequential(
            nn.Linear(config.state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, config.state_dim),
            nn.Softplus()
        )

        self.measurement_noise_estimator = nn.Sequential(
            nn.Linear(config.state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, config.state_dim),
            nn.Softplus()
        )

        # Initialize covariance matrices
        self.register_buffer('eye', torch.eye(config.state_dim))

    def forward(self, previous_state: torch.Tensor, previous_covariance: torch.Tensor,
                control_input: torch.Tensor, measurement: torch.Tensor,
                measurement_uncertainty: torch.Tensor) -> Dict[str, torch.Tensor]:

        batch_size = previous_state.shape[0]
        device = previous_state.device

        # Prediction step
        # Predict next state using learned dynamics
        dynamics_input = torch.cat([previous_state, control_input], dim=-1)
        predicted_state = self.dynamics_network(dynamics_input)

        # Estimate process noise adaptively
        process_noise_diag = self.process_noise_estimator(previous_state)
        process_noise = torch.diag_embed(process_noise_diag)

        # Predict covariance (simplified - assumes identity state transition)
        predicted_covariance = previous_covariance + process_noise

        # Update step
        # Predict measurement
        predicted_measurement = self.measurement_network(predicted_state)

        # Estimate measurement noise
        measurement_noise_diag = self.measurement_noise_estimator(predicted_state)
        # Incorporate sensor uncertainty
        total_measurement_noise = measurement_noise_diag + measurement_uncertainty
        measurement_noise = torch.diag_embed(total_measurement_noise)

        # Innovation
        innovation = measurement - predicted_measurement

        # Innovation covariance
        innovation_covariance = predicted_covariance + measurement_noise

        # Kalman gain (simplified computation)
        try:
            innovation_covariance_inv = torch.inverse(innovation_covariance)
            kalman_gain = predicted_covariance @ innovation_covariance_inv
        except:
            # Fallback to pseudo-inverse if singular
            kalman_gain = predicted_covariance @ torch.pinverse(innovation_covariance)

        # Update state and covariance
        updated_state = predicted_state + (kalman_gain @ innovation.unsqueeze(-1)).squeeze(-1)
        identity = self.eye.expand(batch_size, -1, -1)
        updated_covariance = (identity - kalman_gain) @ predicted_covariance

        return {
            'predicted_state': predicted_state,
            'updated_state': updated_state,
            'predicted_covariance': predicted_covariance,
            'updated_covariance': updated_covariance,
            'innovation': innovation,
            'kalman_gain': kalman_gain
        }


class SensorCalibrationModule(nn.Module):
    """Real-time sensor calibration drift compensation."""

    def __init__(self, config: SensorConfig):
        super().__init__()
        self.config = config

        # Calibration drift estimators for each sensor
        self.camera_calibration = self._create_calibration_network(config.camera_features)
        self.lidar_calibration = self._create_calibration_network(config.lidar_points)
        self.radar_calibration = self._create_calibration_network(config.radar_features)
        self.imu_calibration = self._create_calibration_network(config.imu_dim)
        self.star_tracker_calibration = self._create_calibration_network(config.star_tracker_dim)

        # Reference state tracker
        self.reference_tracker = nn.LSTM(
            input_size=config.state_dim,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

    def _create_calibration_network(self, input_dim: int) -> nn.Module:
        """Create calibration compensation network."""
        return nn.Sequential(
            nn.Linear(input_dim + 64, 128),  # +64 for reference context
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)  # Output calibration adjustment
        )

    def forward(self, sensor_data: Dict[str, torch.Tensor],
                reference_state: torch.Tensor) -> Dict[str, torch.Tensor]:

        # Update reference tracker
        reference_context, _ = self.reference_tracker(reference_state.unsqueeze(1))
        reference_context = reference_context.squeeze(1)  # [batch, 64]

        # Apply calibration to each sensor
        calibrated_sensors = {}
        calibration_adjustments = {}

        for sensor_name, data in sensor_data.items():
            if sensor_name in ['camera', 'lidar', 'radar', 'imu', 'star_tracker']:
                calibration_net = getattr(self, f"{sensor_name}_calibration")

                # Combine sensor data with reference context
                calibration_input = torch.cat([data, reference_context], dim=-1)

                # Compute calibration adjustment
                adjustment = calibration_net(calibration_input)
                calibration_adjustments[sensor_name] = adjustment

                # Apply calibration
                calibrated_sensors[sensor_name] = data + adjustment

        return {
            'calibrated_sensors': calibrated_sensors,
            'calibration_adjustments': calibration_adjustments
        }


class ComprehensiveSensorProcessor(nn.Module):
    """
    Complete sensor processing system integrating all components.

    This system handles the complete pipeline from raw sensor data to
    reliable state estimates, including failure detection, adaptive fusion,
    predictive filtering, and calibration compensation.
    """

    def __init__(self, config: SensorConfig):
        super().__init__()
        self.config = config

        # Initialize all components
        self.reliability_estimator = SensorReliabilityEstimator(config)
        self.sensor_fusion = AdaptiveSensorFusion(config)
        self.kalman_filter = PredictiveKalmanFilter(config)
        self.calibration_module = SensorCalibrationModule(config)

        # Initialize Kalman filter state
        self.register_buffer('current_state', torch.zeros(1, config.state_dim))
        self.register_buffer('current_covariance', torch.eye(config.state_dim).unsqueeze(0))

    def forward(self, sensor_data: Dict[str, torch.Tensor],
                control_input: torch.Tensor,
                radiation_level: torch.Tensor,
                return_intermediate: bool = False) -> Dict[str, torch.Tensor]:

        batch_size = list(sensor_data.values())[0].shape[0]
        device = list(sensor_data.values())[0].device

        # Expand state and covariance for batch processing
        if self.current_state.shape[0] != batch_size:
            self.current_state = self.current_state.expand(batch_size, -1).clone()
            self.current_covariance = self.current_covariance.expand(batch_size, -1, -1).clone()

        # Step 1: Estimate sensor reliability
        reliability_output = self.reliability_estimator(sensor_data, radiation_level)

        # Step 2: Apply calibration compensation
        calibration_output = self.calibration_module(sensor_data, self.current_state)
        calibrated_sensors = calibration_output['calibrated_sensors']

        # Step 3: Adaptive sensor fusion
        fusion_output = self.sensor_fusion(calibrated_sensors, reliability_output['reliabilities'])

        # Step 4: Kalman filtering for state estimation
        kalman_output = self.kalman_filter(
            self.current_state,
            self.current_covariance,
            control_input,
            fusion_output['fused_state'],
            fusion_output['state_uncertainty']
        )

        # Update internal state
        self.current_state = kalman_output['updated_state'].detach()
        self.current_covariance = kalman_output['updated_covariance'].detach()

        # Main outputs
        results = {
            'estimated_state': kalman_output['updated_state'],
            'state_uncertainty': torch.diagonal(kalman_output['updated_covariance'], dim1=-2, dim2=-1),
            'sensor_reliabilities': reliability_output['reliabilities'],
            'failed_sensors': reliability_output['failed_sensors'],
            'overall_sensor_health': reliability_output['overall_health'],
            'sensor_weights': fusion_output['adaptive_weights']
        }

        # Include intermediate results if requested
        if return_intermediate:
            results.update({
                'reliability_output': reliability_output,
                'calibration_output': calibration_output,
                'fusion_output': fusion_output,
                'kalman_output': kalman_output
            })

        return results

    def reset_state(self, batch_size: int = 1, device: str = 'cpu'):
        """Reset internal state for new episode."""
        self.current_state = torch.zeros(batch_size, self.config.state_dim, device=device)
        self.current_covariance = torch.eye(self.config.state_dim, device=device).unsqueeze(0).expand(batch_size, -1, -1)

    def get_sensor_diagnostics(self) -> Dict[str, Any]:
        """Get comprehensive sensor system diagnostics."""
        return {
            'current_state': self.current_state.cpu().numpy(),
            'current_uncertainty': torch.diagonal(self.current_covariance, dim1=-2, dim2=-1).cpu().numpy(),
            'system_status': 'operational'
        }


def create_sensor_processor(config: Optional[SensorConfig] = None) -> ComprehensiveSensorProcessor:
    """
    Factory function to create comprehensive sensor processor.

    Args:
        config: Optional sensor configuration (uses default if None)

    Returns:
        Configured sensor processing system
    """
    if config is None:
        config = SensorConfig()

    return ComprehensiveSensorProcessor(config)


# Example usage and testing
if __name__ == "__main__":
    # Test the sensor processing system
    config = SensorConfig()
    processor = create_sensor_processor(config)

    # Create test sensor data
    batch_size = 4
    sensor_data = {
        'camera': torch.randn(batch_size, config.camera_features),
        'lidar': torch.randn(batch_size, config.lidar_points),
        'radar': torch.randn(batch_size, config.radar_features),
        'imu': torch.randn(batch_size, config.imu_dim),
        'star_tracker': torch.randn(batch_size, config.star_tracker_dim)
    }

    control_input = torch.randn(batch_size, 6)  # Thrust and torque commands
    radiation_level = torch.rand(batch_size) * config.max_radiation_level

    # Process sensors
    with torch.no_grad():
        output = processor(sensor_data, control_input, radiation_level, return_intermediate=True)

    print("Sensor Processing Test:")
    print(f"Estimated state shape: {output['estimated_state'].shape}")
    print(f"State uncertainty shape: {output['state_uncertainty'].shape}")
    print(f"Sensor weights shape: {output['sensor_weights'].shape}")
    print(f"Overall sensor health: {output['overall_sensor_health'].mean().item():.3f}")

    # Check for failed sensors
    failed_count = sum(output['failed_sensors'][sensor].sum().item()
                      for sensor in output['failed_sensors'])
    print(f"Failed sensor instances: {failed_count} out of {batch_size * 5}")

    print("✅ Sensor processing test completed successfully!")
