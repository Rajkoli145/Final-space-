"""
NEW PHASE 3 - Advanced Telemetry Processor
Real-time spacecraft telemetry processing, analysis, and anomaly detection system.

This module provides comprehensive telemetry processing capabilities for spacecraft
docking missions including data validation, trend analysis, predictive alerts,
and performance optimization.
"""

import asyncio
import json
import logging
import time
import threading
import statistics
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import redis
import sqlite3
import queue
import warnings
warnings.filterwarnings('ignore')


class TelemetryStatus(Enum):
    """Telemetry data quality status"""
    VALID = "valid"
    DEGRADED = "degraded"
    INVALID = "invalid"
    MISSING = "missing"
    STALE = "stale"


class AnalysisType(Enum):
    """Type of telemetry analysis"""
    TREND = "trend"
    ANOMALY = "anomaly"
    PERFORMANCE = "performance"
    PREDICTION = "prediction"
    CORRELATION = "correlation"


class AlertSeverity(Enum):
    """Alert severity levels"""
    INFO = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    CRITICAL = 5
    EMERGENCY = 6


@dataclass
class TelemetryPoint:
    """Individual telemetry data point"""
    timestamp: float
    parameter: str
    value: Union[float, int, str, bool]
    unit: str = ""
    quality: float = 1.0
    source: str = "unknown"
    status: str = TelemetryStatus.VALID.value


@dataclass
class TelemetryPacket:
    """Complete telemetry packet"""
    timestamp: float
    spacecraft_id: str
    mission_state: str
    sequence_number: int = 0
    packet_type: str = "standard"
    data_points: List[TelemetryPoint] = field(default_factory=list)
    checksum: str = ""
    transmission_delay: float = 0.0
    signal_strength: float = 1.0
    data_integrity: float = 1.0


@dataclass
class TelemetryAlert:
    """Telemetry alert/anomaly detection result"""
    alert_id: str
    timestamp: float
    spacecraft_id: str
    parameter: str
    severity: int
    message: str
    value: Any
    threshold: Any
    trend_data: Optional[List[float]] = None
    predicted_value: Optional[float] = None
    confidence: float = 1.0
    recommended_action: str = ""


@dataclass
class AnalysisResult:
    """Telemetry analysis result"""
    analysis_id: str
    timestamp: float
    analysis_type: str
    parameter: str
    spacecraft_id: str
    result_data: Dict[str, Any]
    confidence_score: float
    alerts: List[TelemetryAlert] = field(default_factory=list)


class TelemetryBuffer:
    """High-performance telemetry data buffer with time-series capabilities"""

    def __init__(self, max_size: int = 100000, retention_hours: float = 24):
        self.max_size = max_size
        self.retention_seconds = retention_hours * 3600
        self.data = defaultdict(lambda: deque(maxlen=max_size))
        self.lock = threading.RLock()
        self.logger = logging.getLogger(__name__)

        # Statistics cache
        self.stats_cache = {}
        self.cache_timeout = 60  # Cache stats for 1 minute

    def add_packet(self, packet: TelemetryPacket):
        """Add telemetry packet to buffer"""
        with self.lock:
            spacecraft_buffer = self.data[packet.spacecraft_id]
            spacecraft_buffer.append(packet)

            # Clear old data
            self._cleanup_old_data(packet.spacecraft_id)

            # Invalidate cache
            self.stats_cache.pop(packet.spacecraft_id, None)

    def add_point(self, spacecraft_id: str, point: TelemetryPoint):
        """Add individual telemetry point"""
        with self.lock:
            # Create minimal packet for single point
            packet = TelemetryPacket(
                timestamp=point.timestamp,
                spacecraft_id=spacecraft_id,
                mission_state="unknown",
                data_points=[point]
            )
            self.add_packet(packet)

    def get_latest(self, spacecraft_id: str, count: int = 1) -> List[TelemetryPacket]:
        """Get latest telemetry packets"""
        with self.lock:
            buffer = self.data.get(spacecraft_id, deque())
            return list(buffer)[-count:] if buffer else []

    def get_parameter_history(self, spacecraft_id: str, parameter: str,
                            duration_seconds: float = 3600) -> List[TelemetryPoint]:
        """Get parameter history for specified duration"""
        with self.lock:
            buffer = self.data.get(spacecraft_id, deque())
            cutoff_time = time.time() - duration_seconds

            points = []
            for packet in buffer:
                if packet.timestamp >= cutoff_time:
                    for point in packet.data_points:
                        if point.parameter == parameter:
                            points.append(point)

            return sorted(points, key=lambda x: x.timestamp)

    def get_time_range(self, spacecraft_id: str, start_time: float,
                      end_time: float) -> List[TelemetryPacket]:
        """Get telemetry packets in time range"""
        with self.lock:
            buffer = self.data.get(spacecraft_id, deque())
            return [p for p in buffer if start_time <= p.timestamp <= end_time]

    def get_statistics(self, spacecraft_id: str, parameter: str,
                      duration_seconds: float = 3600) -> Dict[str, Any]:
        """Get parameter statistics with caching"""
        cache_key = f"{spacecraft_id}_{parameter}_{duration_seconds}"

        # Check cache
        if cache_key in self.stats_cache:
            cache_time, stats = self.stats_cache[cache_key]
            if time.time() - cache_time < self.cache_timeout:
                return stats

        # Calculate statistics
        points = self.get_parameter_history(spacecraft_id, parameter, duration_seconds)

        if not points:
            return {}

        values = [float(p.value) for p in points if isinstance(p.value, (int, float))]

        if not values:
            return {}

        stats = {
            'count': len(values),
            'mean': statistics.mean(values),
            'median': statistics.median(values),
            'std': statistics.stdev(values) if len(values) > 1 else 0,
            'min': min(values),
            'max': max(values),
            'range': max(values) - min(values),
            'latest': values[-1] if values else None,
            'trend': self._calculate_trend(values)
        }

        # Cache result
        self.stats_cache[cache_key] = (time.time(), stats)
        return stats

    def _calculate_trend(self, values: List[float]) -> Dict[str, Any]:
        """Calculate trend information"""
        if len(values) < 2:
            return {'direction': 'stable', 'rate': 0, 'confidence': 0}

        # Linear regression for trend
        x = np.arange(len(values))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)

        # Determine trend direction
        if abs(slope) < std_err:
            direction = 'stable'
        elif slope > 0:
            direction = 'increasing'
        else:
            direction = 'decreasing'

        return {
            'direction': direction,
            'rate': slope,
            'confidence': abs(r_value),
            'p_value': p_value
        }

    def _cleanup_old_data(self, spacecraft_id: str):
        """Remove old data beyond retention period"""
        cutoff_time = time.time() - self.retention_seconds
        buffer = self.data[spacecraft_id]

        # Remove old packets
        while buffer and buffer[0].timestamp < cutoff_time:
            buffer.popleft()


class AnomalyDetector:
    """Advanced anomaly detection system for telemetry data"""

    def __init__(self, sensitivity: float = 0.95):
        self.sensitivity = sensitivity
        self.models = {}  # Per-parameter anomaly detection models
        self.scalers = {}  # Per-parameter data scalers
        self.thresholds = {}  # Static threshold configurations
        self.logger = logging.getLogger(__name__)

        # Initialize default thresholds
        self._load_default_thresholds()

    def _load_default_thresholds(self):
        """Load default threshold configurations"""
        self.thresholds = {
            'position_magnitude': {'warning': 1000, 'critical': 500, 'emergency': 100},
            'velocity_magnitude': {'warning': 5.0, 'critical': 10.0, 'emergency': 15.0},
            'fuel_level': {'warning': 20.0, 'critical': 10.0, 'emergency': 5.0},
            'power_level': {'warning': 30.0, 'critical': 15.0, 'emergency': 10.0},
            'temperature': {'warning': 70.0, 'critical': 85.0, 'emergency': 95.0},
            'system_health': {'warning': 0.8, 'critical': 0.6, 'emergency': 0.4},
            'communication_delay': {'warning': 2.0, 'critical': 5.0, 'emergency': 10.0},
            'attitude_error': {'warning': 0.1, 'critical': 0.2, 'emergency': 0.5}
        }

    def detect_anomalies(self, spacecraft_id: str, parameter: str,
                        values: List[float], timestamps: List[float]) -> List[TelemetryAlert]:
        """Detect anomalies in telemetry data"""
        alerts = []

        if len(values) < 2:
            return alerts

        # Statistical anomaly detection
        stat_alerts = self._detect_statistical_anomalies(
            spacecraft_id, parameter, values, timestamps
        )
        alerts.extend(stat_alerts)

        # Threshold-based detection
        threshold_alerts = self._detect_threshold_violations(
            spacecraft_id, parameter, values, timestamps
        )
        alerts.extend(threshold_alerts)

        # Machine learning-based detection
        if len(values) >= 10:  # Need minimum data for ML
            ml_alerts = self._detect_ml_anomalies(
                spacecraft_id, parameter, values, timestamps
            )
            alerts.extend(ml_alerts)

        # Trend-based detection
        trend_alerts = self._detect_trend_anomalies(
            spacecraft_id, parameter, values, timestamps
        )
        alerts.extend(trend_alerts)

        return alerts

    def _detect_statistical_anomalies(self, spacecraft_id: str, parameter: str,
                                    values: List[float], timestamps: List[float]) -> List[TelemetryAlert]:
        """Detect statistical anomalies using z-score and IQR methods"""
        alerts = []

        if len(values) < 5:
            return alerts

        values_array = np.array(values)

        # Z-score based detection
        mean_val = np.mean(values_array)
        std_val = np.std(values_array)

        if std_val > 0:
            z_scores = np.abs((values_array - mean_val) / std_val)

            for i, (z_score, timestamp, value) in enumerate(zip(z_scores, timestamps, values)):
                if z_score > 3.0:  # 3-sigma rule
                    severity = AlertSeverity.HIGH.value if z_score > 4.0 else AlertSeverity.MEDIUM.value

                    alerts.append(TelemetryAlert(
                        alert_id=f"STAT_{spacecraft_id}_{parameter}_{int(timestamp)}",
                        timestamp=timestamp,
                        spacecraft_id=spacecraft_id,
                        parameter=parameter,
                        severity=severity,
                        message=f"Statistical anomaly detected: z-score {z_score:.2f}",
                        value=value,
                        threshold=3.0,
                        confidence=min(1.0, z_score / 5.0),
                        recommended_action="Investigate parameter behavior"
                    ))

        # IQR-based detection
        q1, q3 = np.percentile(values_array, [25, 75])
        iqr = q3 - q1

        if iqr > 0:
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            for timestamp, value in zip(timestamps, values):
                if value < lower_bound or value > upper_bound:
                    alerts.append(TelemetryAlert(
                        alert_id=f"IQR_{spacecraft_id}_{parameter}_{int(timestamp)}",
                        timestamp=timestamp,
                        spacecraft_id=spacecraft_id,
                        parameter=parameter,
                        severity=AlertSeverity.MEDIUM.value,
                        message=f"IQR outlier detected: {value:.3f} outside [{lower_bound:.3f}, {upper_bound:.3f}]",
                        value=value,
                        threshold={'lower': lower_bound, 'upper': upper_bound},
                        confidence=0.8,
                        recommended_action="Check sensor calibration"
                    ))

        return alerts

    def _detect_threshold_violations(self, spacecraft_id: str, parameter: str,
                                   values: List[float], timestamps: List[float]) -> List[TelemetryAlert]:
        """Detect threshold violations"""
        alerts = []

        thresholds = self.thresholds.get(parameter, {})
        if not thresholds:
            return alerts

        for timestamp, value in zip(timestamps, values):
            # Check emergency threshold
            if 'emergency' in thresholds and value <= thresholds['emergency']:
                alerts.append(TelemetryAlert(
                    alert_id=f"EMERG_{spacecraft_id}_{parameter}_{int(timestamp)}",
                    timestamp=timestamp,
                    spacecraft_id=spacecraft_id,
                    parameter=parameter,
                    severity=AlertSeverity.EMERGENCY.value,
                    message=f"EMERGENCY: {parameter} = {value} below emergency threshold {thresholds['emergency']}",
                    value=value,
                    threshold=thresholds['emergency'],
                    confidence=1.0,
                    recommended_action="IMMEDIATE ACTION REQUIRED"
                ))

            # Check critical threshold
            elif 'critical' in thresholds and value <= thresholds['critical']:
                alerts.append(TelemetryAlert(
                    alert_id=f"CRIT_{spacecraft_id}_{parameter}_{int(timestamp)}",
                    timestamp=timestamp,
                    spacecraft_id=spacecraft_id,
                    parameter=parameter,
                    severity=AlertSeverity.CRITICAL.value,
                    message=f"CRITICAL: {parameter} = {value} below critical threshold {thresholds['critical']}",
                    value=value,
                    threshold=thresholds['critical'],
                    confidence=1.0,
                    recommended_action="Urgent attention required"
                ))

            # Check warning threshold
            elif 'warning' in thresholds and value <= thresholds['warning']:
                alerts.append(TelemetryAlert(
                    alert_id=f"WARN_{spacecraft_id}_{parameter}_{int(timestamp)}",
                    timestamp=timestamp,
                    spacecraft_id=spacecraft_id,
                    parameter=parameter,
                    severity=AlertSeverity.MEDIUM.value,
                    message=f"WARNING: {parameter} = {value} below warning threshold {thresholds['warning']}",
                    value=value,
                    threshold=thresholds['warning'],
                    confidence=0.9,
                    recommended_action="Monitor closely"
                ))

        return alerts

    def _detect_ml_anomalies(self, spacecraft_id: str, parameter: str,
                           values: List[float], timestamps: List[float]) -> List[TelemetryAlert]:
        """Detect anomalies using machine learning"""
        alerts = []

        try:
            # Prepare data for ML model
            model_key = f"{spacecraft_id}_{parameter}"

            # Create or update isolation forest model
            if model_key not in self.models:
                self.models[model_key] = IsolationForest(
                    contamination=1 - self.sensitivity,
                    random_state=42
                )
                self.scalers[model_key] = StandardScaler()

            # Reshape data for sklearn
            X = np.array(values).reshape(-1, 1)

            # Scale data
            X_scaled = self.scalers[model_key].fit_transform(X)

            # Fit model and predict
            self.models[model_key].fit(X_scaled)
            anomaly_scores = self.models[model_key].decision_function(X_scaled)
            predictions = self.models[model_key].predict(X_scaled)

            # Generate alerts for anomalies
            for i, (prediction, score, timestamp, value) in enumerate(
                zip(predictions, anomaly_scores, timestamps, values)
            ):
                if prediction == -1:  # Anomaly detected
                    confidence = 1.0 - (score + 0.5)  # Convert to confidence score

                    alerts.append(TelemetryAlert(
                        alert_id=f"ML_{spacecraft_id}_{parameter}_{int(timestamp)}",
                        timestamp=timestamp,
                        spacecraft_id=spacecraft_id,
                        parameter=parameter,
                        severity=AlertSeverity.MEDIUM.value,
                        message=f"ML anomaly detected: score {score:.3f}",
                        value=value,
                        threshold=score,
                        confidence=confidence,
                        recommended_action="Investigate using ML analysis"
                    ))

        except Exception as e:
            self.logger.error(f"ML anomaly detection failed for {parameter}: {e}")

        return alerts

    def _detect_trend_anomalies(self, spacecraft_id: str, parameter: str,
                              values: List[float], timestamps: List[float]) -> List[TelemetryAlert]:
        """Detect trend-based anomalies"""
        alerts = []

        if len(values) < 10:
            return alerts

        # Calculate rolling statistics
        window_size = min(10, len(values) // 2)

        # Detect rapid changes
        for i in range(window_size, len(values)):
            recent_values = values[i-window_size:i]
            current_value = values[i]

            recent_mean = np.mean(recent_values)
            recent_std = np.std(recent_values)

            if recent_std > 0:
                change_magnitude = abs(current_value - recent_mean) / recent_std

                if change_magnitude > 3.0:  # Significant change
                    alerts.append(TelemetryAlert(
                        alert_id=f"TREND_{spacecraft_id}_{parameter}_{int(timestamps[i])}",
                        timestamp=timestamps[i],
                        spacecraft_id=spacecraft_id,
                        parameter=parameter,
                        severity=AlertSeverity.MEDIUM.value,
                        message=f"Rapid trend change detected: {change_magnitude:.2f} sigma change",
                        value=current_value,
                        threshold=3.0,
                        trend_data=recent_values,
                        confidence=min(1.0, change_magnitude / 5.0),
                        recommended_action="Investigate cause of rapid change"
                    ))

        return alerts


class PredictiveAnalyzer:
    """Predictive analysis system for telemetry trends"""

    def __init__(self):
        self.models = {}
        self.prediction_horizon = 300  # 5 minutes default
        self.logger = logging.getLogger(__name__)

    def predict_parameter(self, spacecraft_id: str, parameter: str,
                         values: List[float], timestamps: List[float],
                         horizon_seconds: float = None) -> Dict[str, Any]:
        """Predict future parameter values"""
        if horizon_seconds is None:
            horizon_seconds = self.prediction_horizon

        if len(values) < 5:
            return {'error': 'Insufficient data for prediction'}

        try:
            # Simple linear extrapolation for now
            # In production, would use more sophisticated models
            x = np.array(timestamps)
            y = np.array(values)

            # Linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

            # Predict future values
            future_time = timestamps[-1] + horizon_seconds
            predicted_value = slope * future_time + intercept

            # Calculate confidence based on R-squared and data quality
            confidence = abs(r_value) * 0.8  # Reduced due to simple model

            # Detect potential issues
            alerts = []
            if confidence > 0.7:  # High confidence prediction
                # Check if predicted value violates thresholds
                thresholds = getattr(self, 'thresholds', {}).get(parameter, {})

                for threshold_type, threshold_value in thresholds.items():
                    if predicted_value <= threshold_value:
                        alerts.append({
                            'type': 'predicted_violation',
                            'severity': threshold_type,
                            'message': f"Predicted {parameter} = {predicted_value:.3f} will violate {threshold_type} threshold {threshold_value}",
                            'time_to_violation': horizon_seconds,
                            'confidence': confidence
                        })

            return {
                'predicted_value': predicted_value,
                'prediction_time': future_time,
                'confidence': confidence,
                'trend_slope': slope,
                'r_squared': r_value ** 2,
                'alerts': alerts,
                'model_type': 'linear_regression'
            }

        except Exception as e:
            self.logger.error(f"Prediction failed for {parameter}: {e}")
            return {'error': str(e)}


class AdvancedTelemetryProcessor:
    """Main telemetry processing system with advanced analytics"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._default_config()
        self.logger = logging.getLogger(__name__)

        # Initialize subsystems
        self.buffer = TelemetryBuffer(
            max_size=self.config['buffer_size'],
            retention_hours=self.config['retention_hours']
        )
        self.anomaly_detector = AnomalyDetector(
            sensitivity=self.config['anomaly_sensitivity']
        )
        self.predictive_analyzer = PredictiveAnalyzer()

        # Processing queues and threads
        self.processing_queue = queue.Queue(maxsize=10000)
        self.alert_queue = queue.Queue(maxsize=1000)

        # Callbacks
        self.alert_callbacks = []
        self.analysis_callbacks = []

        # Statistics
        self.processing_stats = {
            'packets_processed': 0,
            'alerts_generated': 0,
            'processing_errors': 0,
            'average_processing_time': 0.0
        }

        # Start processing threads
        self._start_processing_threads()

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'buffer_size': 100000,
            'retention_hours': 24,
            'anomaly_sensitivity': 0.95,
            'processing_threads': 2,
            'analysis_interval': 30,  # seconds
            'alert_aggregation': True,
            'enable_prediction': True,
            'prediction_horizon': 300
        }

    def _start_processing_threads(self):
        """Start processing threads"""
        # Main processing thread
        for i in range(self.config['processing_threads']):
            thread = threading.Thread(
                target=self._process_telemetry_loop,
                name=f"TelemetryProcessor-{i}",
                daemon=True
            )
            thread.start()

        # Periodic analysis thread
        analysis_thread = threading.Thread(
            target=self._periodic_analysis_loop,
            name="PeriodicAnalysis",
            daemon=True
        )
        analysis_thread.start()

        # Alert processing thread
        alert_thread = threading.Thread(
            target=self._process_alerts_loop,
            name="AlertProcessor",
            daemon=True
        )
        alert_thread.start()

    def add_telemetry_packet(self, packet: TelemetryPacket):
        """Add telemetry packet for processing"""
        try:
            self.processing_queue.put(packet, block=False)
        except queue.Full:
            self.logger.warning("Processing queue full, dropping packet")
            self.processing_stats['processing_errors'] += 1

    def _process_telemetry_loop(self):
        """Main telemetry processing loop"""
        while True:
            try:
                packet = self.processing_queue.get(timeout=1.0)
                start_time = time.time()

                self._process_packet(packet)

                # Update statistics
                processing_time = time.time() - start_time
                self._update_processing_stats(processing_time)

                self.processing_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error processing telemetry: {e}")
                self.processing_stats['processing_errors'] += 1

    def _process_packet(self, packet: TelemetryPacket):
        """Process individual telemetry packet"""
        # Store in buffer
        self.buffer.add_packet(packet)

        # Real-time analysis for each data point
        for point in packet.data_points:
            self._analyze_parameter_real_time(
                packet.spacecraft_id, point.parameter, point.value, point.timestamp
            )

        # Trigger callbacks
        for callback in self.analysis_callbacks:
            try:
                callback(packet)
            except Exception as e:
                self.logger.error(f"Analysis callback error: {e}")

    def _analyze_parameter_real_time(self, spacecraft_id: str, parameter: str,
                                   value: Any, timestamp: float):
        """Perform real-time analysis on parameter"""
        if not isinstance(value, (int, float)):
            return

        # Get recent history for analysis
        history = self.buffer.get_parameter_history(
            spacecraft_id, parameter, duration_seconds=1800  # 30 minutes
        )

        if len(history) < 2:
            return

        values = [float(p.value) for p in history if isinstance(p.value, (int, float))]
        timestamps = [p.timestamp for p in history]

        # Detect anomalies
        alerts = self.anomaly_detector.detect_anomalies(
            spacecraft_id, parameter, values, timestamps
        )

        # Queue alerts
        for alert in alerts:
            self.alert_queue.put(alert)

    def _periodic_analysis_loop(self):
        """Periodic comprehensive analysis"""
        while True:
            try:
                # Get all active spacecraft
                spacecraft_ids = list(self.buffer.data.keys())

                for spacecraft_id in spacecraft_ids:
                    self._perform_comprehensive_analysis(spacecraft_id)

                time.sleep(self.config['analysis_interval'])

            except Exception as e:
                self.logger.error(f"Periodic analysis error: {e}")
                time.sleep(self.config['analysis_interval'])

    def _perform_comprehensive_analysis(self, spacecraft_id: str):
        """Perform comprehensive analysis for spacecraft"""
        try:
            # Get latest telemetry
            latest_packets = self.buffer.get_latest(spacecraft_id, count=10)

            if not latest_packets:
                return

            # Analyze key parameters
            key_parameters = [
                'position_magnitude', 'velocity_magnitude', 'fuel_level',
                'power_level', 'temperature', 'system_health'
            ]

            for parameter in key_parameters:
                history = self.buffer.get_parameter_history(
                    spacecraft_id, parameter, duration_seconds=3600
                )

                if len(history) >= 5:
                    values = [float(p.value) for p in history if isinstance(p.value, (int, float))]
                    timestamps = [p.timestamp for p in history]

                    # Predictive analysis
                    if self.config['enable_prediction']:
                        prediction = self.predictive_analyzer.predict_parameter(
                            spacecraft_id, parameter, values, timestamps,
                            self.config['prediction_horizon']
                        )

                        # Generate predictive alerts
                        if 'alerts' in prediction:
                            for alert_data in prediction['alerts']:
                                alert = TelemetryAlert(
                                    alert_id=f"PRED_{spacecraft_id}_{parameter}_{int(time.time())}",
                                    timestamp=time.time(),
                                    spacecraft_id=spacecraft_id,
                                    parameter=parameter,
                                    severity=AlertSeverity.MEDIUM.value,
                                    message=alert_data['message'],
                                    value=prediction['predicted_value'],
                                    threshold=alert_data.get('threshold'),
                                    predicted_value=prediction['predicted_value'],
                                    confidence=alert_data['confidence'],
                                    recommended_action="Prepare for potential issue"
                                )
                                self.alert_queue.put(alert)

        except Exception as e:
            self.logger.error(f"Comprehensive analysis error for {spacecraft_id}: {e}")

    def _process_alerts_loop(self):
        """Process and dispatch alerts"""
        while True:
            try:
                alert = self.alert_queue.get(timeout=1.0)

                # Process alert
                self._dispatch_alert(alert)
                self.processing_stats['alerts_generated'] += 1

                self.alert_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Alert processing error: {e}")

    def _dispatch_alert(self, alert: TelemetryAlert):
        """Dispatch alert to callbacks"""
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                self.logger.error(f"Alert callback error: {e}")

    def _update_processing_stats(self, processing_time: float):
        """Update processing statistics"""
        self.processing_stats['packets_processed'] += 1
