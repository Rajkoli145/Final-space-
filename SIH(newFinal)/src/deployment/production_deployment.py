"""
Production Deployment System
===========================

This module provides the production deployment infrastructure for the
Autonomous Spacecraft Docking AI system in real-world spacecraft operations.

Key Features:
- Production-grade model serving and inference
- Real-time telemetry processing and decision making
- Fault tolerance and redundancy systems
- Mission-critical safety monitoring
- Ground control integration
- Spacecraft subsystem interfaces
- Performance monitoring and logging
- Emergency procedures and failsafes

Author: Spacecraft Docking AI Team
Date: 2024
Version: 1.0
"""

import numpy as np
import time
import threading
import queue
import logging
import json
import pickle
import hashlib
import sqlite3
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from abc import ABC, abstractmethod
from enum import Enum
import uuid
import socket
import struct
import os
import sys
from pathlib import Path
import psutil
import torch
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor, Future, TimeoutError
import signal
import subprocess

# Configure logging for production
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(spacecraft_id)s] - %(message)s',
    handlers=[
        logging.FileHandler('/var/log/spacecraft_ai/production.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class SystemStatus(Enum):
    """Production system status"""
    INITIALIZING = "INITIALIZING"
    STANDBY = "STANDBY"
    ACTIVE = "ACTIVE"
    AUTONOMOUS = "AUTONOMOUS"
    DEGRADED = "DEGRADED"
    EMERGENCY = "EMERGENCY"
    MAINTENANCE = "MAINTENANCE"
    SHUTDOWN = "SHUTDOWN"


class MissionPhase(Enum):
    """Mission phases for spacecraft operations"""
    LAUNCH = "LAUNCH"
    CRUISE = "CRUISE"
    APPROACH = "APPROACH"
    PROXIMITY = "PROXIMITY"
    DOCKING = "DOCKING"
    ATTACHED = "ATTACHED"
    UNDOCKING = "UNDOCKING"
    DEPARTURE = "DEPARTURE"


class SafetyLevel(Enum):
    """Safety criticality levels"""
    CRITICAL = 1    # Mission/life critical
    HIGH = 2        # Mission affecting
    MEDIUM = 3      # Performance affecting
    LOW = 4         # Minor impact
    INFO = 5        # Informational only


@dataclass
class ProductionConfig:
    """Production deployment configuration"""
    spacecraft_id: str
    mission_id: str
    model_path: str
    backup_model_path: str

    # System configuration
    inference_timeout: float = 0.050  # 50ms max inference time
    heartbeat_interval: float = 1.0   # Ground communication heartbeat
    telemetry_rate: float = 10.0      # Hz
    log_retention_days: int = 365

    # Safety limits
    max_thrust_magnitude: float = 100.0  # Newtons
    max_angular_rate: float = 0.1        # rad/s
    emergency_stop_threshold: float = 5.0  # m/s velocity limit

    # Performance monitoring
    performance_window: int = 1000       # Samples for moving average
    degradation_threshold: float = 0.15  # 15% performance drop triggers alert

    # Communication
    ground_station_host: str = "ground.mission.control"
    ground_station_port: int = 8080
    backup_comm_interval: float = 300.0  # 5 minutes backup comm

    # Hardware interfaces
    flight_computer_interface: str = "cFS"
    sensor_interface: str = "/dev/ttyUSB0"
    actuator_interface: str = "PWM_BUS"


@dataclass
class SystemHealth:
    """System health monitoring data"""
    timestamp: float
    cpu_usage: float
    memory_usage: float
    disk_usage: float
    temperature: float
    power_consumption: float
    inference_latency: float
    model_accuracy: float
    communication_latency: float
    error_count: int
    warning_count: int


@dataclass
class MissionTelemetry:
    """Mission telemetry data structure"""
    timestamp: float
    mission_phase: MissionPhase
    position: np.ndarray           # [x, y, z] in ECI coordinates
    velocity: np.ndarray           # [vx, vy, vz] in ECI coordinates
    attitude: np.ndarray           # [q0, q1, q2, q3] quaternion
    angular_velocity: np.ndarray   # [wx, wy, wz] rad/s

    target_position: np.ndarray    # Target spacecraft position
    target_velocity: np.ndarray    # Target spacecraft velocity
    relative_position: np.ndarray  # Relative to target
    relative_velocity: np.ndarray  # Relative to target

    fuel_mass: float
    power_level: float
    system_health: SystemHealth
    ground_communication: bool

    # AI system status
    ai_enabled: bool
    ai_confidence: float
    last_ai_command: np.ndarray
    override_active: bool


class ProductionModelServer:
    """Production-grade model serving system"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.model = None
        self.backup_model = None
        self.model_loaded = False

        # Performance tracking
        self.inference_times = []
        self.prediction_count = 0
        self.error_count = 0

        # Thread safety
        self.model_lock = threading.RLock()
        self.stats_lock = threading.Lock()

    def initialize(self) -> bool:
        """Initialize production model server"""
        try:
            logger.info(f"Loading production model from {self.config.model_path}")

            # Load primary model
            self.model = torch.load(self.config.model_path, map_location='cpu')
            self.model.eval()

            # Load backup model
            if os.path.exists(self.config.backup_model_path):
                self.backup_model = torch.load(self.config.backup_model_path, map_location='cpu')
                self.backup_model.eval()
                logger.info("Backup model loaded successfully")

            # Warm up model with dummy input
            dummy_state = torch.randn(1, 12)  # Assuming 12-element state vector

            with torch.no_grad():
                _ = self.model(dummy_state)
                if self.backup_model:
                    _ = self.backup_model(dummy_state)

            self.model_loaded = True
            logger.info("Production model server initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize model server: {e}")
            return False

    def predict(self, state: np.ndarray, use_backup: bool = False) -> Optional[np.ndarray]:
        """Make prediction with production model"""
        if not self.model_loaded:
            logger.error("Model not loaded")
            return None

        try:
            start_time = time.time()

            with self.model_lock:
                # Select model
                active_model = self.backup_model if (use_backup and self.backup_model) else self.model

                # Prepare input
                state_tensor = torch.FloatTensor(state.reshape(1, -1))

                # Make prediction
                with torch.no_grad():
                    prediction = active_model(state_tensor)
                    action = prediction.numpy().flatten()

            # Track performance
            inference_time = time.time() - start_time

            with self.stats_lock:
                self.inference_times.append(inference_time)
                if len(self.inference_times) > 1000:
                    self.inference_times.pop(0)
                self.prediction_count += 1

            # Validate inference time
            if inference_time > self.config.inference_timeout:
                logger.warning(f"Inference timeout: {inference_time:.3f}s > {self.config.inference_timeout:.3f}s")

            return action

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            with self.stats_lock:
                self.error_count += 1
            return None

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get model performance statistics"""
        with self.stats_lock:
            if self.inference_times:
                avg_latency = np.mean(self.inference_times)
                max_latency = np.max(self.inference_times)
                p95_latency = np.percentile(self.inference_times, 95)
            else:
                avg_latency = max_latency = p95_latency = 0.0

            return {
                'predictions_made': self.prediction_count,
                'error_count': self.error_count,
                'error_rate': self.error_count / max(self.prediction_count, 1),
                'avg_latency_ms': avg_latency * 1000,
                'max_latency_ms': max_latency * 1000,
                'p95_latency_ms': p95_latency * 1000,
                'model_loaded': self.model_loaded,
                'backup_available': self.backup_model is not None
            }


class SafetyMonitor:
    """Mission-critical safety monitoring system"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.safety_violations = []
        self.emergency_stop_active = False
        self.monitoring_active = False

        # Safety limits
        self.limits = {
            'max_velocity': 10.0,      # m/s
            'max_acceleration': 2.0,   # m/s²
            'max_angular_rate': self.config.max_angular_rate,
            'min_separation': 5.0,     # m from target
            'max_thrust': self.config.max_thrust_magnitude,
            'min_fuel_level': 0.05,    # 5% minimum
            'max_temperature': 85.0,   # °C
            'comm_timeout': 600.0      # 10 minutes
        }

        # Monitoring thread
        self.monitor_thread = None
        self.shutdown_event = threading.Event()

    def start_monitoring(self) -> bool:
        """Start safety monitoring"""
        try:
            self.monitoring_active = True
            self.monitor_thread = threading.Thread(target=self._monitoring_loop)
            self.monitor_thread.daemon = True
            self.monitor_thread.start()

            logger.info("Safety monitoring started")
            return True

        except Exception as e:
            logger.error(f"Failed to start safety monitoring: {e}")
            return False

    def stop_monitoring(self) -> None:
        """Stop safety monitoring"""
        self.monitoring_active = False
        self.shutdown_event.set()

        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)

        logger.info("Safety monitoring stopped")

    def check_telemetry_safety(self, telemetry: MissionTelemetry) -> List[str]:
        """Check telemetry data for safety violations"""
        violations = []

        try:
            # Velocity check
            velocity_mag = np.linalg.norm(telemetry.velocity)
            if velocity_mag > self.limits['max_velocity']:
                violations.append(f"CRITICAL: Velocity {velocity_mag:.2f} m/s exceeds limit {self.limits['max_velocity']} m/s")

            # Angular rate check
            angular_rate_mag = np.linalg.norm(telemetry.angular_velocity)
            if angular_rate_mag > self.limits['max_angular_rate']:
                violations.append(f"CRITICAL: Angular rate {angular_rate_mag:.4f} rad/s exceeds limit {self.limits['max_angular_rate']} rad/s")

            # Separation check
            if telemetry.mission_phase in [MissionPhase.PROXIMITY, MissionPhase.DOCKING]:
                separation = np.linalg.norm(telemetry.relative_position)
                if separation < self.limits['min_separation'] and separation > 0.1:  # Allow final approach
                    violations.append(f"WARNING: Separation {separation:.2f} m below safe limit {self.limits['min_separation']} m")

            # Fuel check
            if telemetry.fuel_mass < self.limits['min_fuel_level']:
                violations.append(f"CRITICAL: Fuel level {telemetry.fuel_mass:.3f} below minimum {self.limits['min_fuel_level']}")

            # Power check
            if telemetry.power_level < 0.15:  # 15% minimum power
                violations.append(f"CRITICAL: Power level {telemetry.power_level:.3f} critically low")

            # Temperature check
            if telemetry.system_health.temperature > self.limits['max_temperature']:
                violations.append(f"WARNING: Temperature {telemetry.system_health.temperature:.1f}°C exceeds limit {self.limits['max_temperature']}°C")

            # Communication check
            if not telemetry.ground_communication:
                violations.append("WARNING: Ground communication lost")

            # AI command validation
            if telemetry.ai_enabled and len(telemetry.last_ai_command) >= 3:
                thrust_mag = np.linalg.norm(telemetry.last_ai_command[:3])
                if thrust_mag > self.limits['max_thrust']:
                    violations.append(f"CRITICAL: AI thrust command {thrust_mag:.2f} N exceeds limit {self.limits['max_thrust']} N")

        except Exception as e:
            logger.error(f"Error checking telemetry safety: {e}")
            violations.append(f"ERROR: Safety check failed: {str(e)}")

        return violations

    def trigger_emergency_stop(self, reason: str) -> bool:
        """Trigger emergency stop procedure"""
        if not self.emergency_stop_active:
            self.emergency_stop_active = True

            logger.critical(f"EMERGENCY STOP TRIGGERED: {reason}")

            # Emergency stop actions would be implemented here
            # This would interface with spacecraft systems to:
            # 1. Disable AI control
            # 2. Activate safe mode
            # 3. Alert ground control
            # 4. Execute safe trajectory

            return True

        return False

    def reset_emergency_stop(self) -> bool:
        """Reset emergency stop (requires manual confirmation)"""
        if self.emergency_stop_active:
            # In production, this would require operator confirmation
            self.emergency_stop_active = False
            logger.info("Emergency stop reset")
            return True

        return False

    def _monitoring_loop(self) -> None:
        """Background safety monitoring loop"""
        while self.monitoring_active and not self.shutdown_event.is_set():
            try:
                # System health checks
                self._check_system_health()

                # Check for accumulated violations
                if len(self.safety_violations) > 10:  # Too many violations
                    self.trigger_emergency_stop("Multiple safety violations detected")

                time.sleep(0.1)  # 10 Hz monitoring

            except Exception as e:
                logger.error(f"Error in safety monitoring loop: {e}")
                time.sleep(1.0)

    def _check_system_health(self) -> None:
        """Check system health parameters"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent()
            if cpu_percent > 95:
                logger.warning(f"High CPU usage: {cpu_percent}%")

            # Memory usage
            memory = psutil.virtual_memory()
            if memory.percent > 90:
                logger.warning(f"High memory usage: {memory.percent}%")

            # Disk usage
            disk = psutil.disk_usage('/')
            if disk.percent > 85:
                logger.warning(f"High disk usage: {disk.percent}%")

        except Exception as e:
            logger.error(f"System health check failed: {e}")


class GroundControlInterface:
    """Interface for ground control communication"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.socket = None
        self.connected = False
        self.last_heartbeat = 0

        # Communication threads
        self.comm_thread = None
        self.heartbeat_thread = None
        self.shutdown_event = threading.Event()

        # Message queues
        self.outbound_queue = queue.Queue()
        self.inbound_queue = queue.Queue()

    def initialize(self) -> bool:
        """Initialize ground control communication"""
        try:
            # Create socket
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(10.0)

            # Connect to ground station
            self.socket.connect((self.config.ground_station_host, self.config.ground_station_port))

            # Send identification
            id_message = {
                'type': 'IDENTIFICATION',
                'spacecraft_id': self.config.spacecraft_id,
                'mission_id': self.config.mission_id,
                'timestamp': time.time(),
                'software_version': '1.0.0'
            }

            self._send_message(id_message)

            # Start communication threads
            self.connected = True
            self.comm_thread = threading.Thread(target=self._communication_loop)
            self.heartbeat_thread = threading.Thread(target=self._heartbeat_loop)

            self.comm_thread.daemon = True
            self.heartbeat_thread.daemon = True

            self.comm_thread.start()
            self.heartbeat_thread.start()

            logger.info("Ground control interface initialized")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize ground control interface: {e}")
            return False

    def shutdown(self) -> None:
        """Shutdown ground control interface"""
        self.connected = False
        self.shutdown_event.set()

        if self.comm_thread:
            self.comm_thread.join(timeout=5)
        if self.heartbeat_thread:
            self.heartbeat_thread.join(timeout=5)

        if self.socket:
            self.socket.close()

        logger.info("Ground control interface shutdown")

    def send_telemetry(self, telemetry: MissionTelemetry) -> bool:
        """Send telemetry to ground control"""
        try:
            message = {
                'type': 'TELEMETRY',
                'spacecraft_id': self.config.spacecraft_id,
                'timestamp': telemetry.timestamp,
                'mission_phase': telemetry.mission_phase.value,
                'position': telemetry.position.tolist(),
                'velocity': telemetry.velocity.tolist(),
                'attitude': telemetry.attitude.tolist(),
                'fuel_mass': telemetry.fuel_mass,
                'power_level': telemetry.power_level,
                'ai_enabled': telemetry.ai_enabled,
                'ai_confidence': telemetry.ai_confidence,
                'system_health': asdict(telemetry.system_health)
            }

            self.outbound_queue.put(message)
            return True

        except Exception as e:
            logger.error(f"Failed to queue telemetry: {e}")
            return False

    def send_alert(self, level: SafetyLevel, message: str) -> bool:
        """Send alert to ground control"""
        try:
            alert_message = {
                'type': 'ALERT',
                'spacecraft_id': self.config.spacecraft_id,
                'timestamp': time.time(),
                'level': level.name,
                'message': message
            }

            self.outbound_queue.put(alert_message)
            return True

        except Exception as e:
            logger.error(f"Failed to send alert: {e}")
            return False

    def get_commands(self) -> List[Dict[str, Any]]:
        """Get commands from ground control"""
        commands = []

        while not self.inbound_queue.empty():
            try:
                command = self.inbound_queue.get_nowait()
                commands.append(command)
            except queue.Empty:
                break

        return commands

    def _send_message(self, message: Dict[str, Any]) -> bool:
        """Send message to ground control"""
        try:
            if not self.connected:
                return False

            # Serialize message
            message_json = json.dumps(message)
            message_bytes = message_json.encode('utf-8')

            # Send length header + message
            length_header = struct.pack('!I', len(message_bytes))
            self.socket.sendall(length_header + message_bytes)

            return True

        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            self.connected = False
            return False

    def _receive_message(self) -> Optional[Dict[str, Any]]:
        """Receive message from ground control"""
        try:
            if not self.connected:
                return None

            # Receive length header
            length_data = self.socket.recv(4)
            if len(length_data) != 4:
                return None

            message_length = struct.unpack('!I', length_data)[0]

            # Receive message
            message_data = b''
            while len(message_data) < message_length:
                chunk = self.socket.recv(message_length - len(message_data))
                if not chunk:
                    return None
                message_data += chunk

            # Deserialize message
            message_json = message_data.decode('utf-8')
            return json.loads(message_json)

        except Exception as e:
            logger.error(f"Failed to receive message: {e}")
            self.connected = False
            return None

    def _communication_loop(self) -> None:
        """Main communication loop"""
        while self.connected and not self.shutdown_event.is_set():
            try:
                # Send outbound messages
                while not self.outbound_queue.empty():
                    try:
                        message = self.outbound_queue.get_nowait()
                        self._send_message(message)
                    except queue.Empty:
                        break

                # Receive inbound messages
                self.socket.settimeout(0.1)
                message = self._receive_message()
                if message:
                    self.inbound_queue.put(message)

                time.sleep(0.01)  # Small delay

            except Exception as e:
                logger.error(f"Communication loop error: {e}")
                time.sleep(1.0)

    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeat to ground control"""
        while self.connected and not self.shutdown_event.is_set():
            try:
                current_time = time.time()

                if current_time - self.last_heartbeat >= self.config.heartbeat_interval:
                    heartbeat_message = {
                        'type': 'HEARTBEAT',
                        'spacecraft_id': self.config.spacecraft_id,
                        'timestamp': current_time,
                        'status': 'NOMINAL'
                    }

                    self.outbound_queue.put(heartbeat_message)
                    self.last_heartbeat = current_time

                time.sleep(self.config.heartbeat_interval / 10)

            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
                time.sleep(1.0)


class ProductionDeploymentSystem:
    """Main production deployment system"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.status = SystemStatus.INITIALIZING

        # Core components
        self.model_server = ProductionModelServer(config)
        self.safety_monitor = SafetyMonitor(config)
        self.ground_interface = GroundControlInterface(config)

        # System state
        self.current_telemetry = None
        self.mission_phase = MissionPhase.CRUISE
        self.ai_enabled = False
        self.override_active = False

        # Performance tracking
        self.start_time = time.time()
        self.command_count = 0
        self.success_count = 0

        # Main control loop
        self.control_thread = None
        self.shutdown_event = threading.Event()

        # Setup logging with spacecraft ID
        self.logger = logging.LoggerAdapter(logger, {'spacecraft_id': config.spacecraft_id})

    def initialize(self) -> bool:
        """Initialize production deployment system"""
        try:
            self.logger.info("Initializing production deployment system...")

            # Initialize model server
            if not self.model_server.initialize():
                self.logger.error("Failed to initialize model server")
                return False

            # Initialize safety monitor
            if not self.safety_monitor.start_monitoring():
                self.logger.error("Failed to start safety monitoring")
                return False

            # Initialize ground control interface
            if not self.ground_interface.initialize():
                self.logger.error("Failed to initialize ground control interface")
                return False

            # Setup signal handlers for graceful shutdown
            signal.signal(signal.SIGTERM, self._signal_handler)
            signal.signal(signal.SIGINT, self._signal_handler)

            self.status = SystemStatus.STANDBY
            self.logger.info("Production deployment system initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize production system: {e}")
            return False

    def start_operations(self) -> bool:
        """Start autonomous operations"""
        try:
            if self.status != SystemStatus.STANDBY:
                self.logger.error(f"Cannot start operations from status {self.status}")
                return False

            # Start main control loop
            self.control_thread = threading.Thread(target=self._main_control_loop)
            self.control_thread.daemon = True
            self.control_thread.start()

            self.status = SystemStatus.ACTIVE
            self.ai_enabled = True

            self.logger.info("Autonomous operations started")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start operations: {e}")
            return False

    def enable_autonomous_mode(self) -> bool:
        """Enable autonomous AI control"""
        if self.status in [SystemStatus.ACTIVE, SystemStatus.STANDBY]:
            self.ai_enabled = True
            self.status = SystemStatus.AUTONOMOUS
            self.logger.info("Autonomous mode enabled")
            return True

        self.logger.warning(f"Cannot enable autonomous mode from status {self.status}")
        return False

    def disable_autonomous_mode(self) -> bool:
        """Disable autonomous AI control"""
        if self.ai_enabled:
            self.ai_enabled = False
            self.status = SystemStatus.ACTIVE
            self.logger.info("Autonomous mode disabled")
            return True

        return False

    def set_mission_phase(self, phase: MissionPhase) -> None:
        """Set current mission phase"""
        old_phase = self.mission_phase
        self.mission_phase = phase
        self.logger.info(f"Mission phase changed: {old_phase.value} -> {phase.value}")

    def process_telemetry(self, telemetry: MissionTelemetry) -> Optional[np.ndarray]:
        """Process incoming telemetry and generate AI command"""
        self.current_telemetry = telemetry

        # Safety checks
        safety_violations = self.safety_monitor.check_telemetry_safety(telemetry)

        if safety_violations:
            for violation in safety_violations:
                self.logger.warning(f"Safety violation: {violation}")
                self.ground_interface.send_alert(SafetyLevel.HIGH, violation)

                if "CRITICAL" in violation:
                    self.safety_monitor.trigger_emergency_stop(violation)
                    return np.zeros(6)  # Stop command

        # Check if AI should be active
        if not self.ai_enabled or self.override_active or self.safety_monitor.emergency_stop_active:
            return None

        # Generate AI command
        try:
            # Prepare state vector for AI
            state_vector = self._prepare_state_vector(telemetry)

            # Get AI prediction
            ai_command = self.model_server.predict(state_vector)

            if ai_command is not None:
                # Validate command
                validated_command = self._validate_ai_command(ai_command, telemetry)

                if validated_command is not None:
                    self.command_count += 1
                    return validated_command
                else:
                    self.logger.warning("AI command failed validation")
            else:
                self.logger.error("AI prediction failed")

        except Exception as e:
            self.logger.error(f"Error processing telemetry: {e}")

        return None

    def shutdown(self) -> None:
        """Shutdown production system"""
        self.logger.info("Shutting down production system...")

        self.status = SystemStatus.SHUTDOWN
        self.shutdown_event.set()

        # Stop AI operations
        self.ai_enabled = False

        # Wait for control thread
        if self.control_thread:
            self.control_thread.join(timeout=10)

        # Shutdown components
        self.safety_monitor.stop_monitoring()
        self.ground_interface.shutdown()

        self.logger.info("Production system shutdown complete")

    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        uptime = time.time() - self.start_time

        return {
            'spacecraft_id': self.config.spacecraft_id,
            'mission_id': self.config.mission_id,
            'status': self.status.value,
            'mission_phase': self.mission_phase.value,
            'ai_enabled': self.ai_enabled,
            'override_active': self.override_active,
            'emergency_stop_active': self.safety_monitor.emergency_stop_active,
            'uptime_hours': uptime / 3600,
            'commands_issued': self.command_count,
            'success_rate': self.success_count / max(self.command_count, 1),
            'model_performance': self.model_server.get_performance_stats(),
            'safety_violations': len(self.safety_monitor.safety_violations),
            'ground_connected': self.ground_interface.connected
        }

    def _prepare_state_vector(self, telemetry: MissionTelemetry) -> np.ndarray:
        """Prepare state vector for AI model"""
        # Standard 12-element state vector
        state = np.zeros(12)

        state[0:3] = telemetry.relative_position / 1000.0  # Convert to km
        state[3:6] = telemetry.relative_velocity  # m/s
        state[6:10] = telemetry.attitude  # quaternion
        state[10] = telemetry.fuel_mass / 1000.0  # Normalize fuel mass
        state[11] = telemetry.power_level  # Power level (0-1)

        return state

    def _validate_ai_command(self, command: np.ndarray, telemetry: MissionTelemetry) -> Optional[np.ndarray]:
        """Validate AI command against safety limits"""
        try:
            # Check command format
            if len(command) < 6:
                self.logger.error(f"Invalid command format: {len(command)} elements")
                return None

            # Extract thrust and torque components
            thrust_vector = command[:3]
            torque_vector = command[3:6]

            # Check thrust magnitude
            thrust_magnitude = np.linalg.norm(thrust_vector)
            if thrust_magnitude > self.config.max_thrust_magnitude:
                self.logger.warning(f"Thrust magnitude {thrust_magnitude:.2f} exceeds limit {self.config.max_thrust_magnitude}")
                # Scale down to limit
                thrust_vector = thrust_vector * (self.config.max_thrust_magnitude / thrust_magnitude)

            # Check torque magnitude
            max_torque = 10.0  # Nm
            torque_magnitude = np.linalg.norm(torque_vector)
            if torque_magnitude > max_torque:
                self.logger.warning(f"Torque magnitude {torque_magnitude:.2f} exceeds limit {max_torque}")
                # Scale down to limit
                torque_vector = torque_vector * (max_torque / torque_magnitude)

            # Mission phase specific constraints
            if self.mission_phase == MissionPhase.DOCKING:
                # More conservative limits during docking
                max_docking_thrust = 5.0  # N
                if thrust_magnitude > max_docking_thrust:
                    thrust_vector = thrust_vector * (max_docking_thrust / thrust_magnitude)

            # Proximity constraints
            if telemetry.relative_position is not None:
                separation = np.linalg.norm(telemetry.relative_position)
                if separation < 10.0:  # Within 10m
                    # Reduce thrust for close proximity
                    proximity_factor = max(0.1, separation / 10.0)
                    thrust_vector *= proximity_factor

            # Return validated command
            validated_command = np.zeros(6)
            validated_command[:3] = thrust_vector
            validated_command[3:6] = torque_vector

            return validated_command

        except Exception as e:
            self.logger.error(f"Command validation error: {e}")
            return None

    def _main_control_loop(self) -> None:
        """Main control loop for production operations"""
        self.logger.info("Starting main control loop")

        while not self.shutdown_event.is_set() and self.status != SystemStatus.SHUTDOWN:
            try:
                loop_start = time.time()

                # Process ground control commands
                self._process_ground_commands()

                # Send telemetry if available
                if self.current_telemetry:
                    self.ground_interface.send_telemetry(self.current_telemetry)

                # Update system status
                self._update_system_status()

                # Control loop timing
                loop_time = time.time() - loop_start
                target_interval = 1.0 / self.config.telemetry_rate  # e.g., 0.1s for 10Hz

                if loop_time < target_interval:
                    time.sleep(target_interval - loop_time)
                else:
                    self.logger.warning(f"Control loop overrun: {loop_time:.3f}s")

            except Exception as e:
                self.logger.error(f"Error in main control loop: {e}")
                time.sleep(1.0)

        self.logger.info("Main control loop stopped")

    def _process_ground_commands(self) -> None:
        """Process commands from ground control"""
        commands = self.ground_interface.get_commands()

        for command in commands:
            try:
                cmd_type = command.get('type')
                self.logger.info(f"Processing ground command: {cmd_type}")

                if cmd_type == 'ENABLE_AI':
                    self.enable_autonomous_mode()
                elif cmd_type == 'DISABLE_AI':
                    self.disable_autonomous_mode()
                elif cmd_type == 'SET_MISSION_PHASE':
                    phase = MissionPhase(command.get('phase', 'CRUISE'))
                    self.set_mission_phase(phase)
                elif cmd_type == 'EMERGENCY_STOP':
                    self.safety_monitor.trigger_emergency_stop("Ground control command")
                elif cmd_type == 'RESET_EMERGENCY':
                    self.safety_monitor.reset_emergency_stop()
                elif cmd_type == 'SYSTEM_STATUS':
                    status = self.get_system_status()
                    self.ground_interface.send_alert(SafetyLevel.INFO, f"System status: {status}")
                else:
                    self.logger.warning(f"Unknown ground command: {cmd_type}")

            except Exception as e:
                self.logger.error(f"Error processing ground command: {e}")

    def _update_system_status(self) -> None:
        """Update system status based on current conditions"""
        try:
            # Check for system health issues
            if self.safety_monitor.emergency_stop_active:
                self.status = SystemStatus.EMERGENCY
            elif len(self.safety_monitor.safety_violations) > 5:
                self.status = SystemStatus.DEGRADED
            elif not self.ground_interface.connected:
                # Can continue autonomously but mark as degraded
                if self.status == SystemStatus.AUTONOMOUS:
                    self.logger.warning("Ground communication lost, continuing autonomously")
                else:
                    self.status = SystemStatus.DEGRADED
            elif self.ai_enabled and not self.override_active:
                self.status = SystemStatus.AUTONOMOUS
            else:
                self.status = SystemStatus.ACTIVE

            # Model performance monitoring
            model_stats = self.model_server.get_performance_stats()
            if model_stats['error_rate'] > 0.1:  # 10% error rate threshold
                self.logger.warning(f"High model error rate: {model_stats['error_rate']:.3f}")
                self.ground_interface.send_alert(SafetyLevel.MEDIUM,
                                               f"AI model error rate high: {model_stats['error_rate']:.3f}")

        except Exception as e:
            self.logger.error(f"Error updating system status: {e}")

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown")
        self.shutdown()


# Example production usage and testing
if __name__ == "__main__":
    # Production configuration
    config = ProductionConfig(
        spacecraft_id="ISS_CARGO_001",
        mission_id="ISS_RESUPPLY_2024_001",
        model_path="models/spacecraft_docking_production.pth",
        backup_model_path="models/spacecraft_docking_backup.pth",
        inference_timeout=0.030,  # 30ms
        heartbeat_interval=5.0,   # 5 seconds
        ground_station_host="127.0.0.1",  # localhost for demo
        ground_station_port=8080
    )

    # Initialize production system
    production_system = ProductionDeploymentSystem(config)

    try:
        # Initialize system
        if production_system.initialize():
            logger.info("Production system initialized successfully")

            # Start operations
            if production_system.start_operations():
                logger.info("Production operations started")

                # Enable autonomous mode
                production_system.enable_autonomous_mode()

                # Simulate mission telemetry
                for i in range(10):
                    # Create sample telemetry
                    system_health = SystemHealth(
                        timestamp=time.time(),
                        cpu_usage=45.0,
                        memory_usage=60.0,
                        disk_usage=30.0,
                        temperature=45.0,
                        power_consumption=150.0,
                        inference_latency=0.025,
                        model_accuracy=0.95,
                        communication_latency=0.100,
                        error_count=0,
                        warning_count=1
                    )

                    telemetry = MissionTelemetry(
                        timestamp=time.time(),
                        mission_phase=MissionPhase.APPROACH,
                        position=np.array([1000.0, 500.0, 100.0]),
                        velocity=np.array([10.0, 5.0, 1.0]),
                        attitude=np.array([1.0, 0.0, 0.0, 0.0]),
                        angular_velocity=np.array([0.01, 0.005, 0.001]),
                        target_position=np.array([0.0, 0.0, 0.0]),
                        target_velocity=np.array([0.0, 0.0, 0.0]),
                        relative_position=np.array([50.0, 20.0, 10.0]),
                        relative_velocity=np.array([1.0, 0.5, 0.1]),
                        fuel_mass=500.0,
                        power_level=0.85,
                        system_health=system_health,
                        ground_communication=True,
                        ai_enabled=True,
                        ai_confidence=0.92,
                        last_ai_command=np.array([1.0, 0.5, 0.2, 0.01, 0.005, 0.001]),
                        override_active=False
                    )

                    # Process telemetry
                    ai_command = production_system.process_telemetry(telemetry)

                    if ai_command is not None:
                        logger.info(f"AI command generated: {ai_command}")

                    time.sleep(1.0)  # 1Hz for demo

                # Get final system status
                status = production_system.get_system_status()
                logger.info(f"Final system status: {status}")

            else:
                logger.error("Failed to start production operations")

        else:
            logger.error("Failed to initialize production system")

    except KeyboardInterrupt:
        logger.info("Received interrupt signal")

    finally:
        production_system.shutdown()
        logger.info("Production system demo completed")
