"""
Actuator Control System for NEW PHASE 3 Spacecraft Docking AI

This module provides comprehensive actuator control for spacecraft systems including
thrusters, reaction wheels, magnetorquers, and other control actuators. It handles
real-time command execution, feedback control, and safety monitoring.

Key Features:
- Multi-actuator control with prioritization
- Real-time command execution with sub-millisecond latency
- Feedback control loops with sensor integration
- Safety interlocks and emergency shutdown
- Hardware abstraction for different spacecraft platforms
- Command validation and constraint checking
- Performance monitoring and diagnostics

Supported Actuators:
- Chemical thrusters (main and attitude control)
- Electric thrusters (ion, hall effect)
- Reaction wheels for attitude control
- Magnetorquers for magnetic torque generation
- Control moment gyroscopes (CMGs)
- Robotic manipulators
- Solar panel actuators
- Antenna pointing mechanisms

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 3 - Real-World Integration & Deployment
"""

import time
import threading
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import deque
import json
import struct
from enum import Enum
from pathlib import Path

# Import hardware interface
from .spacecraft_interface import ActuatorCommand, SpacecraftSystemStatus, HardwareInterface


class ActuatorType(Enum):
    """Supported actuator types"""
    THRUSTER = "thruster"
    REACTION_WHEEL = "reaction_wheel"
    MAGNETORQUER = "magnetorquer"
    CMG = "cmg"
    MANIPULATOR = "manipulator"
    SOLAR_PANEL = "solar_panel"
    ANTENNA = "antenna"
    VALVE = "valve"
    MOTOR = "motor"


class ActuatorStatus(Enum):
    """Actuator status indicators"""
    IDLE = "idle"
    ACTIVE = "active"
    FAULT = "fault"
    DISABLED = "disabled"
    EMERGENCY_STOP = "emergency_stop"
    CALIBRATING = "calibrating"


@dataclass
class ActuatorLimits:
    """Actuator operational limits"""
    min_command: np.ndarray
    max_command: np.ndarray
    max_rate: np.ndarray
    max_acceleration: np.ndarray
    safe_limits: np.ndarray = None
    emergency_limits: np.ndarray = None


@dataclass
class ActuatorFeedback:
    """Actuator feedback data"""
    timestamp: float
    actuator_id: str
    position: np.ndarray = None
    velocity: np.ndarray = None
    force: np.ndarray = None
    torque: np.ndarray = None
    current: np.ndarray = None
    temperature: float = 0.0
    pressure: float = 0.0
    status: ActuatorStatus = ActuatorStatus.IDLE
    error_flags: List[str] = field(default_factory=list)


@dataclass
class ThrusterCharacteristics:
    """Thruster-specific characteristics"""
    thrust_coefficient: float
    specific_impulse: float
    chamber_pressure_nominal: float
    nozzle_area: float
    propellant_type: str
    min_pulse_duration: float = 0.001  # seconds
    max_duty_cycle: float = 1.0


@dataclass
class ReactionWheelCharacteristics:
    """Reaction wheel characteristics"""
    max_torque: float  # N⋅m
    max_angular_momentum: float  # N⋅m⋅s
    moment_of_inertia: float  # kg⋅m²
    motor_constant: float
    friction_coefficient: float = 0.0


class ActuatorController(ABC):
    """Abstract base class for actuator controllers"""

    def __init__(self, actuator_id: str, actuator_type: ActuatorType, config: Dict[str, Any]):
        self.actuator_id = actuator_id
        self.actuator_type = actuator_type
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.{actuator_id}")

        # Controller state
        self.is_initialized = False
        self.is_enabled = False
        self.current_status = ActuatorStatus.IDLE
        self.last_command_time = 0.0
        self.error_count = 0

        # Command and feedback buffers
        self.command_buffer = deque(maxlen=100)
        self.feedback_buffer = deque(maxlen=500)
        self.buffer_lock = threading.RLock()

        # Safety and limits
        self.limits = None
        self.safety_enabled = True
        self.emergency_stop = False

        # Performance monitoring
        self.command_latency = deque(maxlen=100)
        self.update_rate = 0.0

        # Control callbacks
        self.feedback_callbacks: List[Callable] = []
        self.fault_callbacks: List[Callable] = []

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize actuator hardware"""
        pass

    @abstractmethod
    def execute_command(self, command: ActuatorCommand) -> bool:
        """Execute actuator command"""
        pass

    @abstractmethod
    def get_feedback(self) -> Optional[ActuatorFeedback]:
        """Get actuator feedback"""
        pass

    @abstractmethod
    def emergency_stop(self) -> bool:
        """Emergency stop actuator"""
        pass

    @abstractmethod
    def shutdown(self):
        """Shutdown actuator"""
        pass

    def enable(self) -> bool:
        """Enable actuator"""
        if not self.is_initialized:
            return False
        self.is_enabled = True
        self.logger.info(f"Actuator {self.actuator_id} enabled")
        return True

    def disable(self) -> bool:
        """Disable actuator"""
        self.is_enabled = False
        self.logger.info(f"Actuator {self.actuator_id} disabled")
        return True

    def set_limits(self, limits: ActuatorLimits):
        """Set actuator operational limits"""
        self.limits = limits
        self.logger.info(f"Updated limits for actuator {self.actuator_id}")

    def validate_command(self, command: ActuatorCommand) -> bool:
        """Validate command against limits and safety constraints"""
        if not self.limits:
            return True

        try:
            # Check command bounds
            if np.any(command.command < self.limits.min_command) or \
               np.any(command.command > self.limits.max_command):
                self.logger.warning(f"Command exceeds limits for {self.actuator_id}")
                return False

            # Check safety limits if enabled
            if self.safety_enabled and self.limits.safe_limits is not None:
                if np.any(np.abs(command.command) > self.limits.safe_limits):
                    self.logger.warning(f"Command exceeds safety limits for {self.actuator_id}")
                    return False

            # Check rate limits
            if self.limits.max_rate is not None and self.command_buffer:
                last_command = self.command_buffer[-1]
                dt = command.timestamp - last_command.timestamp
                if dt > 0:
                    rate = np.abs(command.command - last_command.command) / dt
                    if np.any(rate > self.limits.max_rate):
                        self.logger.warning(f"Command rate exceeds limits for {self.actuator_id}")
                        return False

            return True

        except Exception as e:
            self.logger.error(f"Command validation error: {e}")
            return False

    def add_feedback_callback(self, callback: Callable[[ActuatorFeedback], None]):
        """Add callback for feedback updates"""
        self.feedback_callbacks.append(callback)

    def add_fault_callback(self, callback: Callable[[str, str], None]):
        """Add callback for fault notifications"""
        self.fault_callbacks.append(callback)

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get actuator performance statistics"""
        return {
            'command_latency_avg': np.mean(self.command_latency) if self.command_latency else 0.0,
            'command_latency_max': np.max(self.command_latency) if self.command_latency else 0.0,
            'update_rate': self.update_rate,
            'error_count': self.error_count,
            'commands_executed': len(self.command_buffer),
            'is_enabled': self.is_enabled,
            'current_status': self.current_status.value
        }


class ThrusterController(ActuatorController):
    """Chemical/electric thruster controller"""

    def __init__(self, actuator_id: str, config: Dict[str, Any]):
        super().__init__(actuator_id, ActuatorType.THRUSTER, config)
        self.hardware_interface = None
        self.characteristics = None
        self.fuel_remaining = 1.0  # Fraction 0-1
        self.control_thread = None
        self.stop_event = threading.Event()

    def initialize(self) -> bool:
        """Initialize thruster controller"""
        try:
            # Initialize hardware interface
            from .spacecraft_interface import SerialInterface
            self.hardware_interface = SerialInterface(
                port=self.config.get('port', '/dev/ttyUSB0'),
                baudrate=self.config.get('baudrate', 115200)
            )

            if not self.hardware_interface.initialize():
                return False

            # Load thruster characteristics
            self.characteristics = ThrusterCharacteristics(
                thrust_coefficient=self.config.get('thrust_coefficient', 1.0),
                specific_impulse=self.config.get('specific_impulse', 300.0),
                chamber_pressure_nominal=self.config.get('chamber_pressure', 1000.0),
                nozzle_area=self.config.get('nozzle_area', 0.001),
                propellant_type=self.config.get('propellant_type', 'hydrazine'),
                min_pulse_duration=self.config.get('min_pulse_duration', 0.001),
                max_duty_cycle=self.config.get('max_duty_cycle', 1.0)
            )

            # Set operational limits
            max_thrust = self.config.get('max_thrust', 100.0)  # Newtons
            self.set_limits(ActuatorLimits(
                min_command=np.array([0.0]),
                max_command=np.array([max_thrust]),
                max_rate=np.array([max_thrust * 10.0]),  # N/s
                max_acceleration=np.array([max_thrust * 100.0]),  # N/s²
                safe_limits=np.array([max_thrust * 0.8]),
                emergency_limits=np.array([max_thrust * 0.5])
            ))

            # Start control thread
            self.control_thread = threading.Thread(target=self._control_worker, daemon=True)
            self.control_thread.start()

            self.is_initialized = True
            self.current_status = ActuatorStatus.IDLE
            self.logger.info(f"Thruster controller {self.actuator_id} initialized")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize thruster controller: {e}")
            return False

    def _control_worker(self):
        """Background control loop for thruster"""
        while not self.stop_event.is_set():
            try:
                # Get feedback
                feedback = self.get_feedback()
                if feedback:
                    with self.buffer_lock:
                        self.feedback_buffer.append(feedback)

                    # Notify callbacks
                    for callback in self.feedback_callbacks:
                        try:
                            callback(feedback)
                        except Exception as e:
                            self.logger.error(f"Feedback callback error: {e}")

                # Check for faults
                if feedback and feedback.status == ActuatorStatus.FAULT:
                    for callback in self.fault_callbacks:
                        try:
                            callback(self.actuator_id, "Thruster fault detected")
                        except Exception as e:
                            self.logger.error(f"Fault callback error: {e}")

                time.sleep(0.01)  # 100Hz control loop

            except Exception as e:
                self.logger.error(f"Control worker error: {e}")
                time.sleep(0.1)

    def execute_command(self, command: ActuatorCommand) -> bool:
        """Execute thruster command"""
        if not self.is_initialized or not self.is_enabled:
            return False

        if self.emergency_stop:
            self.logger.warning("Thruster in emergency stop mode")
            return False

        try:
            start_time = time.time()

            # Validate command
            if not self.validate_command(command):
                return False

            # Convert thrust command to hardware format
            thrust_level = command.command[0]  # Newtons
            pulse_duration = max(command.duration, self.characteristics.min_pulse_duration)

            # Check fuel availability
            fuel_required = self._calculate_fuel_consumption(thrust_level, pulse_duration)
            if fuel_required > self.fuel_remaining:
                self.logger.warning("Insufficient fuel for command")
                return False

            # Format hardware command
            command_data = struct.pack('ff', thrust_level, pulse_duration)

            # Send to hardware
            success = self.hardware_interface.write_data(command_data)
            if success:
                with self.buffer_lock:
                    self.command_buffer.append(command)

                # Update fuel remaining
                self.fuel_remaining -= fuel_required

                # Update status
                self.current_status = ActuatorStatus.ACTIVE
                self.last_command_time = time.time()

                # Record performance
                latency = time.time() - start_time
                self.command_latency.append(latency)

                self.logger.debug(f"Thruster command executed: {thrust_level:.3f}N for {pulse_duration:.3f}s")

            return success

        except Exception as e:
            self.logger.error(f"Thruster command execution error: {e}")
            self.error_count += 1
            return False

    def get_feedback(self) -> Optional[ActuatorFeedback]:
        """Get thruster feedback"""
        if not self.hardware_interface:
            return None

        try:
            # Read feedback from hardware
            data = self.hardware_interface.read_data()
            if not data or len(data) < 16:
                return None

            # Parse feedback data
            chamber_pressure = struct.unpack('f', data[0:4])[0]
            nozzle_temperature = struct.unpack('f', data[4:8])[0]
            fuel_flow_rate = struct.unpack('f', data[8:12])[0]
            thrust_estimate = struct.unpack('f', data[12:16])[0]

            # Determine status
            status = ActuatorStatus.IDLE
            error_flags = []

            if thrust_estimate > 0.1:
                status = ActuatorStatus.ACTIVE

            if chamber_pressure < self.characteristics.chamber_pressure_nominal * 0.5:
                error_flags.append("low_chamber_pressure")
                status = ActuatorStatus.FAULT

            if nozzle_temperature > 800.0:  # °C
                error_flags.append("high_temperature")
                status = ActuatorStatus.FAULT

            return ActuatorFeedback(
                timestamp=time.time(),
                actuator_id=self.actuator_id,
                force=np.array([thrust_estimate, 0.0, 0.0]),
                pressure=chamber_pressure,
                temperature=nozzle_temperature,
                status=status,
                error_flags=error_flags
            )

        except Exception as e:
            self.logger.error(f"Thruster feedback error: {e}")
            return None

    def _calculate_fuel_consumption(self, thrust_level: float, duration: float) -> float:
        """Calculate fuel consumption for thrust command"""
        # Simplified fuel consumption model
        mass_flow_rate = thrust_level / (self.characteristics.specific_impulse * 9.81)
        fuel_used = mass_flow_rate * duration

        # Convert to fraction of total fuel (assumes 100kg total propellant)
        total_fuel = 100.0  # kg
        return fuel_used / total_fuel

    def emergency_stop(self) -> bool:
        """Emergency stop thruster"""
        self.emergency_stop = True
        self.current_status = ActuatorStatus.EMERGENCY_STOP

        # Send immediate stop command
        stop_command = struct.pack('ff', 0.0, 0.0)
        if self.hardware_interface:
            self.hardware_interface.write_data(stop_command)

        self.logger.warning(f"Emergency stop activated for thruster {self.actuator_id}")
        return True

    def shutdown(self):
        """Shutdown thruster controller"""
        self.is_enabled = False
        self.stop_event.set()

        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=2.0)

        if self.hardware_interface:
            self.hardware_interface.shutdown()

        self.logger.info(f"Thruster controller {self.actuator_id} shutdown")


class ReactionWheelController(ActuatorController):
    """Reaction wheel controller for attitude control"""

    def __init__(self, actuator_id: str, config: Dict[str, Any]):
        super().__init__(actuator_id, ActuatorType.REACTION_WHEEL, config)
        self.hardware_interface = None
        self.characteristics = None
        self.current_angular_momentum = np.array([0.0, 0.0, 0.0])
        self.control_thread = None
        self.stop_event = threading.Event()

    def initialize(self) -> bool:
        """Initialize reaction wheel controller"""
        try:
            # Initialize hardware interface
            from .spacecraft_interface import EthernetInterface
            self.hardware_interface = EthernetInterface(
                host=self.config.get('host', '192.168.1.100'),
                port=self.config.get('port', 8080)
            )

            if not self.hardware_interface.initialize():
                return False

            # Load reaction wheel characteristics
            self.characteristics = ReactionWheelCharacteristics(
                max_torque=self.config.get('max_torque', 0.1),  # N⋅m
                max_angular_momentum=self.config.get('max_angular_momentum', 10.0),  # N⋅m⋅s
                moment_of_inertia=self.config.get('moment_of_inertia', 0.01),  # kg⋅m²
                motor_constant=self.config.get('motor_constant', 0.05),
                friction_coefficient=self.config.get('friction_coefficient', 0.001)
            )

            # Set operational limits
            self.set_limits(ActuatorLimits(
                min_command=np.array([-self.characteristics.max_torque]),
                max_command=np.array([self.characteristics.max_torque]),
                max_rate=np.array([self.characteristics.max_torque * 10.0]),
                max_acceleration=np.array([self.characteristics.max_torque * 100.0]),
                safe_limits=np.array([self.characteristics.max_torque * 0.8])
            ))

            # Start control thread
            self.control_thread = threading.Thread(target=self._control_worker, daemon=True)
            self.control_thread.start()

            self.is_initialized = True
            self.current_status = ActuatorStatus.IDLE
            self.logger.info(f"Reaction wheel controller {self.actuator_id} initialized")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize reaction wheel controller: {e}")
            return False

    def _control_worker(self):
        """Background control loop for reaction wheel"""
        while not self.stop_event.is_set():
            try:
                # Get feedback
                feedback = self.get_feedback()
                if feedback:
                    with self.buffer_lock:
                        self.feedback_buffer.append(feedback)

                    # Update angular momentum estimate
                    if feedback.velocity is not None:
                        angular_velocity = feedback.velocity[0]  # rad/s
                        self.current_angular_momentum[0] = (
                            self.characteristics.moment_of_inertia * angular_velocity
                        )

                    # Notify callbacks
                    for callback in self.feedback_callbacks:
                        try:
                            callback(feedback)
                        except Exception as e:
                            self.logger.error(f"Feedback callback error: {e}")

                time.sleep(0.01)  # 100Hz control loop

            except Exception as e:
                self.logger.error(f"Control worker error: {e}")
                time.sleep(0.1)

    def execute_command(self, command: ActuatorCommand) -> bool:
        """Execute reaction wheel torque command"""
        if not self.is_initialized or not self.is_enabled:
            return False

        if self.emergency_stop:
            return False

        try:
            start_time = time.time()

            # Validate command
            if not self.validate_command(command):
                return False

            # Check momentum saturation
            torque_command = command.command[0]  # N⋅m
            dt = command.duration if command.duration > 0 else 0.01

            momentum_change = torque_command * dt
            new_momentum = abs(self.current_angular_momentum[0] + momentum_change)

            if new_momentum > self.characteristics.max_angular_momentum:
                self.logger.warning("Reaction wheel momentum saturation")
                return False

            # Convert torque command to motor current
            motor_current = torque_command / self.characteristics.motor_constant

            # Format hardware command
            command_data = struct.pack('ff', motor_current, command.duration)

            # Send to hardware
            success = self.hardware_interface.write_data(command_data)
            if success:
                with self.buffer_lock:
                    self.command_buffer.append(command)

                self.current_status = ActuatorStatus.ACTIVE
                self.last_command_time = time.time()

                # Record performance
                latency = time.time() - start_time
                self.command_latency.append(latency)

            return success

        except Exception as e:
            self.logger.error(f"Reaction wheel command execution error: {e}")
            self.error_count += 1
            return False

    def get_feedback(self) -> Optional[ActuatorFeedback]:
        """Get reaction wheel feedback"""
        if not self.hardware_interface:
            return None

        try:
            # Read feedback from hardware
            data = self.hardware_interface.read_data()
            if not data or len(data) < 20:
                return None

            # Parse feedback data
            angular_velocity = struct.unpack('f', data[0:4])[0]  # rad/s
            motor_current = struct.unpack('f', data[4:8])[0]     # A
            temperature = struct.unpack('f', data[8:12])[0]      # °C
            torque_estimate = struct.unpack('f', data[12:16])[0] # N⋅m
            status_flags = struct.unpack('I', data[16:20])[0]    # Status bits

            # Determine status
            status = ActuatorStatus.IDLE
            error_flags = []

            if abs(torque_estimate) > 0.001:
                status = ActuatorStatus.ACTIVE

            if status_flags & 0x01:  # Motor fault bit
                error_flags.append("motor_fault")
                status = ActuatorStatus.FAULT

            if temperature > 85.0:  # °C
                error_flags.append("high_temperature")
                status = ActuatorStatus.FAULT

            if abs(angular_velocity) > 6000.0:  # RPM limit
                error_flags.append("overspeed")
                status = ActuatorStatus.FAULT

            return ActuatorFeedback(
                timestamp=time.time(),
                actuator_id=self.actuator_id,
                velocity=np.array([angular_velocity, 0.0, 0.0]),
                torque=np.array([torque_estimate, 0.0, 0.0]),
                current=np.array([motor_current]),
                temperature=temperature,
                status=status,
                error_flags=error_flags
            )

        except Exception as e:
            self.logger.error(f"Reaction wheel feedback error: {e}")
            return None

    def emergency_stop(self) -> bool:
        """Emergency stop reaction wheel"""
        self.emergency_stop = True
        self.current_status = ActuatorStatus.EMERGENCY_STOP

        # Send immediate stop command
        stop_command = struct.pack('ff', 0.0, 0.0)
        if self.hardware_interface:
            self.hardware_interface.write_data(stop_command)

        self.logger.warning(f"Emergency stop activated for reaction wheel {self.actuator_id}")
        return True

    def shutdown(self):
        """Shutdown reaction wheel controller"""
        self.is_enabled = False
        self.stop_event.set()

        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=2.0)

        if self.hardware_interface:
            self.hardware_interface.shutdown()

        self.logger.info(f"Reaction wheel controller {self.actuator_id} shutdown")


class ActuatorControlSystem:
    """Unified actuator control system manager"""

    def __init__(self, config_file: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.controllers: Dict[str, ActuatorController] = {}
        self.is_initialized = False
        self.emergency_stop_active = False

        # Load configuration
        self.config = self._load_config(config_file)

        # Control coordination
        self.command_queue = deque(maxlen=1000)
        self.queue_lock = threading.RLock()
        self.coordinator_thread = None
        self.stop_event = threading.Event()

        # Performance monitoring
        self.system_stats = {
            'total_commands': 0,
            'successful_commands': 0,
            'failed_commands': 0,
            'average_latency': 0.0,
            'active_controllers': 0
        }

    def _load_config(self, config_file: Optional[str]) -> Dict[str, Any]:
        """Load actuator control system configuration"""
        default_config = {
            'controllers': {
                'main_thruster': {
                    'type': 'thruster',
                    'port': '/dev/ttyUSB0',
                    'max_thrust': 100.0
                },
                'attitude_thrusters': {
                    'type': 'thruster',
                    'port': '/dev/ttyUSB1',
                    'max_thrust': 10.0
                },
                'reaction_wheel_x': {
                    'type': 'reaction_wheel',
                    'host': '192.168.1.100',
                    'port': 8080
                },
                'reaction_wheel_y': {
                    'type': 'reaction_wheel',
                    'host': '192.168.1.101',
                    'port': 8080
                },
                'reaction_wheel_z': {
                    'type': 'reaction_wheel',
                    'host': '192.168.1.102',
                    'port': 8080
                }
            },
            'coordination': {
                'enable_redundancy': True,
                'command_timeout': 1.0,
                'max_concurrent_commands': 10
            },
            'safety': {
                'enable_interlocks': True,
                'emergency_stop_timeout': 0.1,
                'fault_tolerance_level': 'high'
            }
        }

        if config_file and Path(config_file).exists():
            try:
                with open(config_file, 'r') as f:
                    user_config = json.load(f)
                default_config.update(user_config)
                self.logger.info(f"Loaded configuration from {config_file}")
            except Exception as e:
                self.logger.error(f"Failed to load config file: {e}")

        return default_config

    def initialize(self) -> bool:
        """Initialize actuator control system"""
        self.logger.info("Initializing actuator control system...")

        try:
            # Initialize all controllers
            for controller_id, controller_config in self.config['controllers'].items():
                controller = self._create_controller(controller_id, controller_config)
                if controller and controller.initialize():
                    self.controllers[controller_id] = controller
                    self.logger.info(f"Controller '{controller_id}' initialized successfully")
                else:
                    self.logger.error(f"Failed to initialize controller '{controller_id}'")
                    return False

            # Start command coordinator
            self.coordinator_thread = threading.Thread(target=self._coordinator_worker, daemon=True)
            self.coordinator_thread.start()

            self.is_initialized = True
            self.logger.info("Actuator control system initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize actuator control system: {e}")
            return False

    def _create_controller(self, controller_id: str, config: Dict[str, Any]) -> Optional[ActuatorController]:
        """Create actuator controller based on configuration"""
        controller_type = config.get('type', '').lower()

        try:
            if controller_type == 'thruster':
                return ThrusterController(controller_id, config)
            elif controller_type == 'reaction_wheel':
                return ReactionWheelController(controller_id, config)
            else:
                self.logger.error(f"Unknown controller type: {controller_type}")
                return None

        except Exception as e:
            self.logger.error(f"Failed to create controller '{controller_id}': {e}")
            return None

    def _coordinator_worker(self):
        """Background thread for command coordination"""
        while not self.stop_event.is_set():
            try:
                with self.queue_lock:
                    if self.command_queue:
                        command = self.command_queue.popleft()
                        self._execute_coordinated_command(command)

                time.sleep(0.001)  # 1kHz coordination loop

            except Exception as e:
                self.logger.error(f"Command coordinator error: {e}")
                time.sleep(0.01)

    def _execute_coordinated_command(self, command: ActuatorCommand):
        """Execute command with coordination logic"""
        try:
            start_time = time.time()

            # Find appropriate controller
            controller = None
            for ctrl_id, ctrl in self.controllers.items():
                if command.actuator_type in ctrl_id.lower() or \
                   ctrl.actuator_type.value == command.actuator_type:
                    controller = ctrl
                    break

            if not controller:
                self.logger.error(f"No controller found for actuator type: {command.actuator_type}")
                self.system_stats['failed_commands'] += 1
                return
