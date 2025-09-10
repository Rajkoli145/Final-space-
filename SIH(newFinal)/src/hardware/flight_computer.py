"""
Flight Computer Integration System
================================

This module provides the interface for integrating the AI docking system with
real spacecraft flight computers. It handles command translation, safety monitoring,
and real-time operation in spacecraft environments.

Key Features:
- Real-time spacecraft command execution
- Flight software integration (cFS, F9, etc.)
- Hardware abstraction for different spacecraft
- Mission-critical safety systems
- Telemetry and logging
- Fault detection and recovery

Author: Spacecraft Docking AI Team
Date: 2024
Version: 1.0
"""

import numpy as np
import time
import threading
import queue
import logging
import struct
import socket
import json
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from abc import ABC, abstractmethod
from enum import Enum
import hashlib
import zlib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FlightMode(Enum):
    """Flight computer operational modes"""
    SAFE_MODE = "SAFE"
    STANDBY = "STANDBY"
    MANUAL = "MANUAL"
    AI_AUTONOMOUS = "AI_AUTO"
    EMERGENCY = "EMERGENCY"
    MAINTENANCE = "MAINTENANCE"


class CommandPriority(Enum):
    """Command priority levels"""
    CRITICAL = 10
    HIGH = 8
    NORMAL = 5
    LOW = 3
    BACKGROUND = 1


@dataclass
class SpacecraftCommand:
    """Represents a command to be executed by the spacecraft"""
    command_id: str
    timestamp: float
    command_type: str
    parameters: Dict[str, Any]
    priority: CommandPriority
    timeout: float
    safety_critical: bool
    checksum: str
    source: str = "AI_AGENT"

    def __post_init__(self):
        if not self.checksum:
            self.checksum = self._calculate_checksum()

    def _calculate_checksum(self) -> str:
        """Calculate command checksum for integrity verification"""
        data_str = f"{self.command_id}{self.timestamp}{self.command_type}{json.dumps(self.parameters, sort_keys=True)}"
        return hashlib.sha256(data_str.encode()).hexdigest()[:16]

    def is_valid(self) -> bool:
        """Verify command integrity"""
        expected_checksum = self._calculate_checksum()
        return self.checksum == expected_checksum


@dataclass
class SpacecraftTelemetry:
    """Spacecraft telemetry data"""
    timestamp: float
    flight_mode: FlightMode
    position: np.ndarray  # [x, y, z] in ECI coordinates (meters)
    velocity: np.ndarray  # [vx, vy, vz] in ECI coordinates (m/s)
    attitude: np.ndarray  # [q0, q1, q2, q3] quaternion
    angular_rate: np.ndarray  # [wx, wy, wz] rad/s

    # Propulsion system
    fuel_mass: float  # kg
    oxidizer_mass: float  # kg
    thruster_temps: Dict[str, float]  # Celsius
    chamber_pressures: Dict[str, float]  # Pascal

    # Power system
    battery_voltage: float  # Volts
    solar_panel_current: Dict[str, float]  # Amperes
    power_consumption: float  # Watts

    # Thermal
    component_temps: Dict[str, float]  # Celsius
    radiator_temps: Dict[str, float]  # Celsius

    # Navigation sensors
    gps_position: Optional[np.ndarray]  # [lat, lon, alt] if available
    star_tracker_attitude: Optional[np.ndarray]  # quaternion if available
    imu_data: Dict[str, np.ndarray]  # accelerometer, gyro data

    # Communication
    comm_signal_strength: float  # dBm
    data_rate: float  # bits/sec

    # System health
    system_status: Dict[str, str]  # Component status messages
    fault_flags: List[str]  # Active fault conditions
    uptime: float  # seconds since boot


class FlightComputerProtocol(ABC):
    """Abstract base class for flight computer communication protocols"""

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to flight computer"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection to flight computer"""
        pass

    @abstractmethod
    def send_command(self, command: SpacecraftCommand) -> bool:
        """Send command to flight computer"""
        pass

    @abstractmethod
    def get_telemetry(self) -> SpacecraftTelemetry:
        """Retrieve current telemetry data"""
        pass

    @abstractmethod
    def set_flight_mode(self, mode: FlightMode) -> bool:
        """Change flight computer mode"""
        pass


class CFSProtocol(FlightComputerProtocol):
    """Core Flight System (cFS) protocol implementation"""

    def __init__(self, host: str, port: int, app_name: str = "AI_DOCKING"):
        self.host = host
        self.port = port
        self.app_name = app_name
        self.socket = None
        self.connected = False
        self.message_id_counter = 0

        # cFS specific configuration
        self.cfs_config = {
            'command_port': port,
            'telemetry_port': port + 1,
            'heartbeat_interval': 1.0,  # seconds
            'timeout': 5.0
        }

    def connect(self) -> bool:
        """Connect to cFS command and telemetry interfaces"""
        try:
            # Create command socket
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.settimeout(self.cfs_config['timeout'])

            # Send registration message
            reg_msg = self._create_cfs_message('REGISTER_APP', {
                'app_name': self.app_name,
                'version': '1.0.0'
            })

            self.socket.sendto(reg_msg, (self.host, self.port))

            # Wait for acknowledgment
            response, addr = self.socket.recvfrom(1024)
            if self._parse_cfs_response(response).get('status') == 'REGISTERED':
                self.connected = True
                logger.info(f"Connected to cFS at {self.host}:{self.port}")
                return True

        except Exception as e:
            logger.error(f"Failed to connect to cFS: {e}")

        return False

    def disconnect(self) -> None:
        """Disconnect from cFS"""
        if self.connected and self.socket:
            try:
                dereg_msg = self._create_cfs_message('DEREGISTER_APP', {
                    'app_name': self.app_name
                })
                self.socket.sendto(dereg_msg, (self.host, self.port))
                self.socket.close()
            except:
                pass

        self.connected = False
        logger.info("Disconnected from cFS")

    def send_command(self, command: SpacecraftCommand) -> bool:
        """Send command through cFS command interface"""
        if not self.connected:
            return False

        try:
            # Convert to cFS command format
            cfs_command = self._convert_to_cfs_command(command)

            # Send command
            self.socket.sendto(cfs_command, (self.host, self.port))

            # Wait for acknowledgment
            response, addr = self.socket.recvfrom(1024)
            result = self._parse_cfs_response(response)

            if result.get('status') == 'ACK':
                logger.debug(f"Command {command.command_id} acknowledged by cFS")
                return True
            else:
                logger.error(f"Command {command.command_id} rejected: {result.get('error', 'Unknown error')}")
                return False

        except Exception as e:
            logger.error(f"Failed to send cFS command: {e}")
            return False

    def get_telemetry(self) -> SpacecraftTelemetry:
        """Retrieve telemetry from cFS telemetry interface"""
        try:
            # Request telemetry
            telem_request = self._create_cfs_message('GET_TELEMETRY', {})
            self.socket.sendto(telem_request, (self.host, self.cfs_config['telemetry_port']))

            # Receive telemetry data
            data, addr = self.socket.recvfrom(4096)
            telem_data = self._parse_cfs_telemetry(data)

            return self._convert_cfs_telemetry_to_standard(telem_data)

        except Exception as e:
            logger.error(f"Failed to get cFS telemetry: {e}")
            raise

    def set_flight_mode(self, mode: FlightMode) -> bool:
        """Set cFS flight mode"""
        try:
            mode_command = SpacecraftCommand(
                command_id=f"MODE_{int(time.time())}",
                timestamp=time.time(),
                command_type="SET_FLIGHT_MODE",
                parameters={'mode': mode.value},
                priority=CommandPriority.HIGH,
                timeout=5.0,
                safety_critical=True,
                checksum=""
            )

            return self.send_command(mode_command)

        except Exception as e:
            logger.error(f"Failed to set cFS flight mode: {e}")
            return False

    def _create_cfs_message(self, msg_type: str, data: Dict) -> bytes:
        """Create cFS message format"""
        self.message_id_counter += 1

        message = {
            'message_id': self.message_id_counter,
            'app_name': self.app_name,
            'message_type': msg_type,
            'timestamp': time.time(),
            'data': data
        }

        # Convert to binary format expected by cFS
        json_str = json.dumps(message)
        compressed_data = zlib.compress(json_str.encode())

        # cFS message header: [length][checksum][data]
        length = len(compressed_data)
        checksum = zlib.crc32(compressed_data) & 0xffffffff

        return struct.pack('!II', length, checksum) + compressed_data

    def _parse_cfs_response(self, response: bytes) -> Dict:
        """Parse cFS response message"""
        try:
            # Extract header
            length, checksum = struct.unpack('!II', response[:8])
            data = response[8:]

            # Verify checksum
            if zlib.crc32(data) & 0xffffffff != checksum:
                raise ValueError("Invalid checksum in cFS response")

            # Decompress and parse
            decompressed = zlib.decompress(data)
            return json.loads(decompressed.decode())

        except Exception as e:
            logger.error(f"Failed to parse cFS response: {e}")
            return {'status': 'ERROR', 'error': str(e)}

    def _convert_to_cfs_command(self, command: SpacecraftCommand) -> bytes:
        """Convert standard command to cFS format"""
        cfs_data = {
            'command_id': command.command_id,
            'command_type': command.command_type,
            'parameters': command.parameters,
            'priority': command.priority.value,
            'timestamp': command.timestamp,
            'checksum': command.checksum
        }

        return self._create_cfs_message('EXECUTE_COMMAND', cfs_data)

    def _parse_cfs_telemetry(self, data: bytes) -> Dict:
        """Parse cFS telemetry data"""
        return self._parse_cfs_response(data)

    def _convert_cfs_telemetry_to_standard(self, cfs_telem: Dict) -> SpacecraftTelemetry:
        """Convert cFS telemetry to standard format"""
        data = cfs_telem.get('data', {})

        return SpacecraftTelemetry(
            timestamp=data.get('timestamp', time.time()),
            flight_mode=FlightMode(data.get('flight_mode', 'STANDBY')),
            position=np.array(data.get('position', [0, 0, 0])),
            velocity=np.array(data.get('velocity', [0, 0, 0])),
            attitude=np.array(data.get('attitude', [1, 0, 0, 0])),
            angular_rate=np.array(data.get('angular_rate', [0, 0, 0])),
            fuel_mass=data.get('fuel_mass', 0.0),
            oxidizer_mass=data.get('oxidizer_mass', 0.0),
            thruster_temps=data.get('thruster_temps', {}),
            chamber_pressures=data.get('chamber_pressures', {}),
            battery_voltage=data.get('battery_voltage', 0.0),
            solar_panel_current=data.get('solar_panel_current', {}),
            power_consumption=data.get('power_consumption', 0.0),
            component_temps=data.get('component_temps', {}),
            radiator_temps=data.get('radiator_temps', {}),
            gps_position=np.array(data['gps_position']) if 'gps_position' in data else None,
            star_tracker_attitude=np.array(data['star_tracker_attitude']) if 'star_tracker_attitude' in data else None,
            imu_data=data.get('imu_data', {}),
            comm_signal_strength=data.get('comm_signal_strength', 0.0),
            data_rate=data.get('data_rate', 0.0),
            system_status=data.get('system_status', {}),
            fault_flags=data.get('fault_flags', []),
            uptime=data.get('uptime', 0.0)
        )


class FlightComputerInterface:
    """High-level interface for spacecraft flight computer integration"""

    def __init__(self, protocol: FlightComputerProtocol, safety_config: Optional[Dict] = None):
        self.protocol = protocol
        self.safety_config = safety_config or self._default_safety_config()

        # State management
        self.current_mode = FlightMode.STANDBY
        self.last_telemetry = None
        self.command_queue = queue.PriorityQueue()
        self.telemetry_history = []

        # Threading
        self.command_thread = None
        self.telemetry_thread = None
        self.safety_thread = None
        self.shutdown_event = threading.Event()

        # Safety monitoring
        self.safety_violations = []
        self.emergency_stop_active = False

        # Performance tracking
        self.command_statistics = {
            'total_sent': 0,
            'successful': 0,
            'failed': 0,
            'average_latency': 0.0
        }

    def _default_safety_config(self) -> Dict:
        """Default safety configuration"""
        return {
            'max_velocity': 10.0,  # m/s
            'max_angular_rate': 0.1,  # rad/s
            'min_fuel_margin': 0.15,  # 15% minimum
            'max_temperature': 85.0,  # Celsius
            'communication_timeout': 30.0,  # seconds
            'telemetry_rate': 10.0,  # Hz
            'command_timeout': 5.0,  # seconds
            'safety_check_interval': 0.1  # seconds
        }

    def initialize(self) -> bool:
        """Initialize flight computer interface"""
        logger.info("Initializing flight computer interface...")

        try:
            # Connect to flight computer
            if not self.protocol.connect():
                logger.error("Failed to connect to flight computer")
                return False

            # Set initial flight mode
            if not self.protocol.set_flight_mode(FlightMode.STANDBY):
                logger.error("Failed to set initial flight mode")
                return False

            # Start background threads
            self._start_background_threads()

            logger.info("Flight computer interface initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize flight computer interface: {e}")
            return False

    def shutdown(self) -> None:
        """Shutdown flight computer interface"""
        logger.info("Shutting down flight computer interface...")

        # Signal shutdown to background threads
        self.shutdown_event.set()

        # Set safe mode
        try:
            self.protocol.set_flight_mode(FlightMode.SAFE_MODE)
        except:
            pass

        # Wait for threads to finish
        if self.command_thread:
            self.command_thread.join(timeout=2)
        if self.telemetry_thread:
            self.telemetry_thread.join(timeout=2)
        if self.safety_thread:
            self.safety_thread.join(timeout=2)

        # Disconnect protocol
        self.protocol.disconnect()

        logger.info("Flight computer interface shutdown complete")

    def execute_ai_action(self, ai_action: np.ndarray, command_id: Optional[str] = None) -> bool:
        """Execute AI action through flight computer"""
        if self.emergency_stop_active:
            logger.warning("Cannot execute AI action - emergency stop active")
            return False

        if self.current_mode != FlightMode.AI_AUTONOMOUS:
            logger.warning(f"Cannot execute AI action - not in autonomous mode (current: {self.current_mode})")
            return False

        try:
            # Convert AI action to spacecraft command
            command = self._convert_ai_action_to_spacecraft_command(ai_action, command_id)

            # Add to priority queue
            priority = (-command.priority.value, time.time())  # Negative for high priority first
            self.command_queue.put((priority, command))

            return True

        except Exception as e:
            logger.error(f"Failed to execute AI action: {e}")
            return False

    def get_current_state_for_ai(self) -> Optional[np.ndarray]:
        """Get current spacecraft state formatted for AI agent"""
        if self.last_telemetry is None:
            return None

        try:
            # Convert telemetry to AI state format (12-element vector)
            ai_state = np.zeros(12)

            ai_state[0:3] = self.last_telemetry.position / 1000.0  # Convert to km
            ai_state[3:6] = self.last_telemetry.velocity  # m/s
            ai_state[6:10] = self.last_telemetry.attitude  # quaternion
            ai_state[10] = self.last_telemetry.fuel_mass / (self.last_telemetry.fuel_mass + self.last_telemetry.oxidizer_mass + 1e-6)  # fuel fraction
            ai_state[11] = 1.0 if len(self.last_telemetry.fault_flags) == 0 else 0.0  # health status

            return ai_state

        except Exception as e:
            logger.error(f"Failed to convert telemetry to AI state: {e}")
            return None

    def set_autonomous_mode(self, enable: bool) -> bool:
        """Enable or disable autonomous AI control mode"""
        target_mode = FlightMode.AI_AUTONOMOUS if enable else FlightMode.STANDBY

        if self.protocol.set_flight_mode(target_mode):
            self.current_mode = target_mode
            logger.info(f"Flight mode changed to {target_mode.value}")
            return True
        else:
            logger.error(f"Failed to change flight mode to {target_mode.value}")
            return False

    def get_telemetry_history(self, duration: float) -> List[SpacecraftTelemetry]:
        """Get telemetry history for specified duration"""
        cutoff_time = time.time() - duration
        return [telem for telem in self.telemetry_history if telem.timestamp >= cutoff_time]

    def get_performance_statistics(self) -> Dict[str, Any]:
        """Get command execution performance statistics"""
        stats = self.command_statistics.copy()
        stats['success_rate'] = stats['successful'] / max(stats['total_sent'], 1)
        stats['current_mode'] = self.current_mode.value
        stats['safety_violations'] = len(self.safety_violations)
        stats['emergency_stop_active'] = self.emergency_stop_active
        return stats

    def _start_background_threads(self) -> None:
        """Start background processing threads"""
        self.command_thread = threading.Thread(target=self._command_processing_loop)
        self.telemetry_thread = threading.Thread(target=self._telemetry_processing_loop)
        self.safety_thread = threading.Thread(target=self._safety_monitoring_loop)

        for thread in [self.command_thread, self.telemetry_thread, self.safety_thread]:
            thread.daemon = True
            thread.start()

    def _command_processing_loop(self) -> None:
        """Background thread for processing command queue"""
        while not self.shutdown_event.is_set():
            try:
                # Get next command with timeout
                priority, command = self.command_queue.get(timeout=1.0)

                # Check if command is still valid
                if time.time() - command.timestamp > command.timeout:
                    logger.warning(f"Command {command.command_id} expired")
                    self.command_statistics['failed'] += 1
                    continue

                # Execute command
                start_time = time.time()
                success = self.protocol.send_command(command)
                latency = time.time() - start_time

                # Update statistics
                self.command_statistics['total_sent'] += 1
                if success:
                    self.command_statistics['successful'] += 1
                else:
                    self.command_statistics['failed'] += 1

                # Update average latency
                total_successful = self.command_statistics['successful']
                if total_successful > 0:
                    self.command_statistics['average_latency'] = (
                        (self.command_statistics['average_latency'] * (total_successful - 1) + latency) / total_successful
                    )

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in command processing loop: {e}")

    def _telemetry_processing_loop(self) -> None:
        """Background thread for continuous telemetry collection"""
        telemetry_interval = 1.0 / self.safety_config['telemetry_rate']

        while not self.shutdown_event.is_set():
            try:
                # Get telemetry
                telemetry = self.protocol.get_telemetry()
                self.last_telemetry = telemetry

                # Add to history (keep last 1000 entries)
                self.telemetry_history.append(telemetry)
                if len(self.telemetry_history) > 1000:
                    self.telemetry_history.pop(0)

                time.sleep(telemetry_interval)

            except Exception as e:
                logger.error(f"Error in telemetry processing loop: {e}")
                time.sleep(1.0)

    def _safety_monitoring_loop(self) -> None:
        """Background thread for continuous safety monitoring"""
        while not self.shutdown_event.is_set():
            try:
                if self.last_telemetry:
                    violations = self._check_safety_conditions(self.last_telemetry)

                    if violations:
                        self.safety_violations.extend(violations)
                        logger.critical(f"Safety violations detected: {violations}")

                        # Trigger emergency stop for critical violations
                        critical_violations = [v for v in violations if 'CRITICAL' in v]
                        if critical_violations:
                            self._trigger_emergency_stop()

                time.sleep(self.safety_config['safety_check_interval'])

            except Exception as e:
                logger.error(f"Error in safety monitoring loop: {e}")
                time.sleep(1.0)

    def _check_safety_conditions(self, telemetry: SpacecraftTelemetry) -> List[str]:
        """Check telemetry data against safety conditions"""
        violations = []

        # Check velocity limits
        velocity_magnitude = np.linalg.norm(telemetry.velocity)
        if velocity_magnitude > self.safety_config['max_velocity']:
            violations.append(f"CRITICAL: Velocity {velocity_magnitude:.2f} m/s exceeds limit {self.safety_config['max_velocity']} m/s")

        # Check angular rate limits
        angular_rate_magnitude = np.linalg.norm(telemetry.angular_rate)
        if angular_rate_magnitude > self.safety_config['max_angular_rate']:
            violations.append(f"CRITICAL: Angular rate {angular_rate_magnitude:.4f} rad/s exceeds limit {self.safety_config['max_angular_rate']} rad/s")

        # Check fuel levels
        total_propellant = telemetry.fuel_mass + telemetry.oxidizer_mass
        if total_propellant > 0:
            fuel_fraction = telemetry.fuel_mass / total_propellant
            if fuel_fraction < self.safety_config['min_fuel_margin']:
                violations.append(f"WARNING: Fuel margin {fuel_fraction:.3f} below minimum {self.safety_config['min_fuel_margin']}")

        # Check temperatures
        for component, temp in telemetry.component_temps.items():
            if temp > self.safety_config['max_temperature']:
                violations.append(f"WARNING: {component} temperature {temp:.1f}°C exceeds limit {self.safety_config['max_temperature']}°C")

        # Check communication
        comm_age = time.time() - telemetry.timestamp
        if comm_age > self.safety_config['communication_timeout']:
            violations.append(f"CRITICAL: Communication timeout - last telemetry {comm_age:.1f}s old")

        # Check fault flags
        if telemetry.fault_flags:
            violations.append(f"WARNING: Active system faults: {', '.join(telemetry.fault_flags)}")

        return violations

    def _trigger_emergency_stop(self) -> None:
        """Trigger emergency stop procedure"""
        if not self.emergency_stop_active:
            self.emergency_stop_active = True
            logger.critical("EMERGENCY STOP TRIGGERED - SWITCHING TO SAFE MODE")

            try:
                # Switch to safe mode
                self.protocol.set_flight_mode(FlightMode.EMERGENCY)
                self.current_mode = FlightMode.EMERGENCY

                # Clear command queue
                while not self.command_queue.empty():
                    try:
                        self.command_queue.get_nowait()
                    except:
                        break

            except Exception as e:
                logger.critical(f"Failed to execute emergency stop: {e}")

    def _convert_ai_action_to_spacecraft_command(self, ai_action: np.ndarray,
                                                command_id: Optional[str] = None) -> SpacecraftCommand:
        """Convert AI action vector to spacecraft command"""
        if command_id is None:
            command_id = f"AI_{int(time.time() * 1000000) % 1000000:06d}"

        # AI action format: [thrust_x, thrust_y, thrust_z, torque_x, torque_y, torque_z]
        return SpacecraftCommand(
            command_id=command_id,
            timestamp=time.time(),
            command_type="EXECUTE_MANEUVER",
            parameters={
                'thrust_vector': ai_action[:3].tolist(),
                'torque_vector': ai_action[3:6].tolist(),
                'duration': 0.1,  # 100ms command duration
                'coordinate_frame': 'BODY'
            },
            priority=CommandPriority.HIGH,
            timeout=self.safety_config['command_timeout'],
            safety_critical=True,
            checksum=""
        )


# Example usage
if __name__ == "__main__":
    # Example configuration for cFS integration
    cfs_protocol = CFSProtocol(
        host="192.168.1.100",
        port=1234,
        app_name="AI_DOCKING_AGENT"
    )

    # Create flight computer interface
    flight_interface = FlightComputerInterface(
        protocol=cfs_protocol,
        safety_config={
            'max_velocity': 5.0,
            'max_angular_rate': 0.05,
            'telemetry_rate': 20.0
        }
    )

    try:
        # Initialize interface
        if flight_interface.initialize():
            logger.info("Flight computer interface ready")

            # Enable autonomous mode
            if flight_interface.set_autonomous_mode(True):
                logger.info("Autonomous mode enabled")

                # Example AI action
                ai_action = np.array([0.1, 0.0, 0.0, 0.0, 0.001, 0.0])  # Small forward thrust with slight yaw

                if flight_interface.execute_ai_action(ai_action):
                    logger.info("AI action executed successfully")

                    # Monitor for a few seconds
                    time.sleep(5)

                    # Get performance statistics
                    stats = flight_interface.get_performance_statistics()
                    logger.info(f"Performance statistics: {stats}")

        else:
            logger.error("Failed to initialize flight computer interface")

    finally:
        flight_interface.shutdown()
