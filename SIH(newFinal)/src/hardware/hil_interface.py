"""
Hardware-in-the-Loop (HIL) Integration System
===========================================

This module provides the interface between the AI agent and real spacecraft hardware
for testing and validation in controlled environments before actual deployment.

Key Features:
- Real-time hardware communication protocols
- Safety monitoring and emergency stops
- Hardware abstraction layer
- Sensor data validation and filtering
- Actuator command verification
- Telemetry data logging

Author: Spacecraft Docking AI Team
Date: 2024
Version: 1.0
"""

import numpy as np
import time
import threading
import queue
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import socket
import serial
import struct
from datetime import datetime, timezone

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class HardwareState:
    """Represents the current state of spacecraft hardware"""
    timestamp: float
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    orientation: np.ndarray  # [roll, pitch, yaw] in radians
    angular_velocity: np.ndarray  # [wx, wy, wz] in rad/s
    thruster_status: Dict[str, bool]  # Thruster operational status
    fuel_level: float  # Fuel remaining (0-1)
    power_level: float  # Battery/power level (0-1)
    temperature: Dict[str, float]  # Component temperatures
    sensor_health: Dict[str, bool]  # Sensor operational status
    communication_status: bool  # Ground communication status


@dataclass
class HardwareCommand:
    """Represents commands to be sent to spacecraft hardware"""
    timestamp: float
    thrust_vector: np.ndarray  # [fx, fy, fz] in Newtons
    torque_vector: np.ndarray  # [tx, ty, tz] in Newton-meters
    thruster_selection: List[int]  # Which thrusters to use
    command_id: str  # Unique command identifier
    priority: int  # Command priority (0-10, 10 highest)
    safety_override: bool  # Whether this command can override safety


class HardwareInterface(ABC):
    """Abstract base class for hardware interfaces"""

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to hardware"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Close hardware connection"""
        pass

    @abstractmethod
    def read_state(self) -> HardwareState:
        """Read current hardware state"""
        pass

    @abstractmethod
    def send_command(self, command: HardwareCommand) -> bool:
        """Send command to hardware"""
        pass

    @abstractmethod
    def emergency_stop(self) -> bool:
        """Execute emergency stop procedure"""
        pass


class FlightComputerInterface(HardwareInterface):
    """Interface for spacecraft flight computer systems"""

    def __init__(self, ip_address: str, port: int, timeout: float = 1.0):
        self.ip_address = ip_address
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.connected = False
        self.last_heartbeat = 0.0

        # Command verification settings
        self.max_thrust = 500.0  # Maximum thrust in Newtons
        self.max_torque = 100.0  # Maximum torque in Newton-meters
        self.command_buffer = queue.Queue(maxsize=100)

    def connect(self) -> bool:
        """Establish TCP connection to flight computer"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            self.socket.connect((self.ip_address, self.port))

            # Send handshake
            handshake = b"HIL_INTERFACE_V1.0"
            self.socket.send(handshake)

            # Wait for acknowledgment
            response = self.socket.recv(1024)
            if response == b"ACK_HIL_READY":
                self.connected = True
                self.last_heartbeat = time.time()
                logger.info(f"Connected to flight computer at {self.ip_address}:{self.port}")
                return True
            else:
                logger.error(f"Invalid handshake response: {response}")
                return False

        except Exception as e:
            logger.error(f"Failed to connect to flight computer: {e}")
            return False

    def disconnect(self) -> None:
        """Close connection to flight computer"""
        if self.socket:
            try:
                self.socket.send(b"DISCONNECT")
                self.socket.close()
            except:
                pass
        self.connected = False
        logger.info("Disconnected from flight computer")

    def read_state(self) -> HardwareState:
        """Read current state from flight computer"""
        if not self.connected:
            raise RuntimeError("Not connected to flight computer")

        try:
            # Send state request
            self.socket.send(b"GET_STATE")

            # Receive state data (binary format for efficiency)
            data = self.socket.recv(256)
            if len(data) < 128:  # Expected minimum size
                raise ValueError("Incomplete state data received")

            # Unpack binary data
            state_data = struct.unpack('d3d3d3d3d8?df7f8?B', data)

            # Parse into HardwareState
            idx = 0
            timestamp = state_data[idx]; idx += 1
            position = np.array(state_data[idx:idx+3]); idx += 3
            velocity = np.array(state_data[idx:idx+3]); idx += 3
            orientation = np.array(state_data[idx:idx+3]); idx += 3
            angular_velocity = np.array(state_data[idx:idx+3]); idx += 3
            fuel_level = state_data[idx]; idx += 1
            power_level = state_data[idx]; idx += 1

            # Thruster status (8 thrusters)
            thruster_status = {f"thruster_{i}": state_data[idx+i] for i in range(8)}
            idx += 8

            # Temperature readings
            temp_names = ["cpu", "battery", "thruster_block", "fuel_tank",
                         "reaction_wheel", "star_tracker", "imu"]
            temperature = {temp_names[i]: state_data[idx+i] for i in range(7)}
            idx += 7

            # Sensor health
            sensor_names = ["imu", "gps", "star_tracker", "lidar", "camera",
                           "magnetometer", "sun_sensor", "gyroscope"]
            sensor_health = {sensor_names[i]: state_data[idx+i] for i in range(8)}
            idx += 8

            communication_status = bool(state_data[idx])

            return HardwareState(
                timestamp=timestamp,
                position=position,
                velocity=velocity,
                orientation=orientation,
                angular_velocity=angular_velocity,
                thruster_status=thruster_status,
                fuel_level=fuel_level,
                power_level=power_level,
                temperature=temperature,
                sensor_health=sensor_health,
                communication_status=communication_status
            )

        except Exception as e:
            logger.error(f"Failed to read hardware state: {e}")
            raise

    def send_command(self, command: HardwareCommand) -> bool:
        """Send command to flight computer with safety verification"""
        if not self.connected:
            raise RuntimeError("Not connected to flight computer")

        # Safety checks
        if not self._verify_command_safety(command):
            logger.error(f"Command {command.command_id} failed safety verification")
            return False

        try:
            # Pack command into binary format
            cmd_data = struct.pack(
                'd3d3d8sI?',
                command.timestamp,
                *command.thrust_vector,
                *command.torque_vector,
                command.command_id.encode('utf-8')[:8],
                command.priority,
                command.safety_override
            )

            # Send command header
            self.socket.send(b"SEND_COMMAND")

            # Send command data
            self.socket.send(cmd_data)

            # Wait for acknowledgment
            response = self.socket.recv(16)
            if response == b"CMD_ACK":
                logger.debug(f"Command {command.command_id} acknowledged")
                return True
            else:
                logger.error(f"Command {command.command_id} rejected: {response}")
                return False

        except Exception as e:
            logger.error(f"Failed to send command {command.command_id}: {e}")
            return False

    def emergency_stop(self) -> bool:
        """Execute emergency stop procedure"""
        try:
            self.socket.send(b"EMERGENCY_STOP")
            response = self.socket.recv(16)
            if response == b"ESTOP_ACK":
                logger.critical("Emergency stop executed successfully")
                return True
            else:
                logger.critical(f"Emergency stop failed: {response}")
                return False
        except Exception as e:
            logger.critical(f"Emergency stop communication failed: {e}")
            return False

    def _verify_command_safety(self, command: HardwareCommand) -> bool:
        """Verify command meets safety requirements"""
        # Check thrust magnitude
        thrust_magnitude = np.linalg.norm(command.thrust_vector)
        if thrust_magnitude > self.max_thrust:
            logger.error(f"Thrust magnitude {thrust_magnitude:.2f}N exceeds limit {self.max_thrust}N")
            return False

        # Check torque magnitude
        torque_magnitude = np.linalg.norm(command.torque_vector)
        if torque_magnitude > self.max_torque:
            logger.error(f"Torque magnitude {torque_magnitude:.2f}Nm exceeds limit {self.max_torque}Nm")
            return False

        # Check command age
        current_time = time.time()
        if current_time - command.timestamp > 1.0:  # 1 second max age
            logger.error(f"Command {command.command_id} is too old ({current_time - command.timestamp:.2f}s)")
            return False

        return True


class SensorInterface:
    """Interface for spacecraft sensors"""

    def __init__(self, serial_port: str, baud_rate: int = 115200):
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.connection = None
        self.sensor_data_queue = queue.Queue(maxsize=1000)
        self.reading_thread = None
        self.stop_reading = threading.Event()

    def connect(self) -> bool:
        """Connect to sensor interface"""
        try:
            self.connection = serial.Serial(self.serial_port, self.baud_rate, timeout=1)
            if self.connection.is_open:
                self.start_reading()
                logger.info(f"Connected to sensors on {self.serial_port}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to connect to sensors: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from sensor interface"""
        self.stop_reading.set()
        if self.reading_thread:
            self.reading_thread.join(timeout=2)
        if self.connection and self.connection.is_open:
            self.connection.close()
        logger.info("Disconnected from sensors")

    def start_reading(self) -> None:
        """Start continuous sensor reading thread"""
        self.reading_thread = threading.Thread(target=self._read_sensors_continuously)
        self.reading_thread.daemon = True
        self.reading_thread.start()

    def get_latest_sensor_data(self) -> Optional[Dict[str, Any]]:
        """Get the most recent sensor data"""
        try:
            return self.sensor_data_queue.get_nowait()
        except queue.Empty:
            return None

    def _read_sensors_continuously(self) -> None:
        """Continuously read sensor data in background thread"""
        while not self.stop_reading.is_set():
            try:
                if self.connection and self.connection.in_waiting:
                    line = self.connection.readline().decode('utf-8').strip()
                    sensor_data = self._parse_sensor_line(line)
                    if sensor_data:
                        try:
                            self.sensor_data_queue.put_nowait(sensor_data)
                        except queue.Full:
                            # Remove old data to make room for new
                            self.sensor_data_queue.get_nowait()
                            self.sensor_data_queue.put_nowait(sensor_data)
                time.sleep(0.001)  # 1ms sleep to prevent CPU spinning
            except Exception as e:
                logger.error(f"Error reading sensors: {e}")
                time.sleep(0.1)

    def _parse_sensor_line(self, line: str) -> Optional[Dict[str, Any]]:
        """Parse sensor data line"""
        try:
            # Expected format: "TIMESTAMP,SENSOR_TYPE,X,Y,Z,QUALITY"
            parts = line.split(',')
            if len(parts) >= 6:
                return {
                    'timestamp': float(parts[0]),
                    'sensor_type': parts[1],
                    'data': np.array([float(parts[2]), float(parts[3]), float(parts[4])]),
                    'quality': float(parts[5])
                }
        except (ValueError, IndexError) as e:
            logger.debug(f"Failed to parse sensor line: {line} - {e}")
        return None


class HILTestController:
    """Main controller for Hardware-in-the-Loop testing"""

    def __init__(self, flight_computer_config: Dict, sensor_config: Dict):
        self.flight_computer = FlightComputerInterface(**flight_computer_config)
        self.sensors = SensorInterface(**sensor_config)

        # Test execution parameters
        self.test_running = False
        self.test_data = []
        self.safety_monitor_active = True
        self.emergency_stop_triggered = False

        # Safety limits
        self.safety_limits = {
            'max_position_error': 10.0,  # meters
            'max_velocity': 5.0,  # m/s
            'min_fuel_level': 0.1,  # 10% minimum
            'max_temperature': 80.0,  # Celsius
            'communication_timeout': 30.0  # seconds
        }

    def initialize_test_session(self) -> bool:
        """Initialize HIL test session"""
        logger.info("Initializing HIL test session...")

        # Connect to hardware
        if not self.flight_computer.connect():
            logger.error("Failed to connect to flight computer")
            return False

        if not self.sensors.connect():
            logger.error("Failed to connect to sensors")
            self.flight_computer.disconnect()
            return False

        # Start safety monitoring
        self._start_safety_monitoring()

        logger.info("HIL test session initialized successfully")
        return True

    def shutdown_test_session(self) -> None:
        """Shutdown HIL test session"""
        logger.info("Shutting down HIL test session...")

        self.test_running = False
        self.safety_monitor_active = False

        # Disconnect hardware
        self.sensors.disconnect()
        self.flight_computer.disconnect()

        logger.info("HIL test session shutdown complete")

    def execute_ai_command(self, ai_action: np.ndarray) -> bool:
        """Execute AI agent command through hardware"""
        if not self.test_running:
            return False

        if self.emergency_stop_triggered:
            logger.warning("Cannot execute command - emergency stop active")
            return False

        # Convert AI action to hardware command
        command = self._convert_ai_action_to_hardware_command(ai_action)

        # Execute command
        success = self.flight_computer.send_command(command)

        if success:
            # Log test data
            self.test_data.append({
                'timestamp': time.time(),
                'ai_action': ai_action.copy(),
                'hardware_command': command,
                'success': success
            })

        return success

    def get_current_state_for_ai(self) -> np.ndarray:
        """Get current hardware state formatted for AI agent"""
        try:
            hardware_state = self.flight_computer.read_state()
            sensor_data = self.sensors.get_latest_sensor_data()

            # Convert to AI agent state format
            ai_state = self._convert_hardware_state_to_ai_state(hardware_state, sensor_data)
            return ai_state

        except Exception as e:
            logger.error(f"Failed to get AI state: {e}")
            return np.zeros(12)  # Return safe default state

    def run_test_scenario(self, ai_agent, scenario_config: Dict) -> Dict[str, Any]:
        """Run a complete test scenario with AI agent"""
        logger.info(f"Starting test scenario: {scenario_config.get('name', 'Unnamed')}")

        self.test_running = True
        self.test_data = []
        scenario_results = {
            'name': scenario_config.get('name', 'Unnamed'),
            'start_time': time.time(),
            'success': False,
            'failure_reason': None,
            'performance_metrics': {},
            'safety_violations': [],
            'test_data': []
        }

        try:
            # Initialize scenario
            max_steps = scenario_config.get('max_steps', 1000)
            target_position = np.array(scenario_config.get('target_position', [0, 0, 0]))

            for step in range(max_steps):
                if self.emergency_stop_triggered:
                    scenario_results['failure_reason'] = 'Emergency stop triggered'
                    break

                # Get current state
                current_state = self.get_current_state_for_ai()

                # Get AI action
                ai_action = ai_agent.predict(current_state, deterministic=True)[0]

                # Execute action
                command_success = self.execute_ai_command(ai_action)

                if not command_success:
                    scenario_results['failure_reason'] = 'Command execution failed'
                    break

                # Check success condition
                current_position = current_state[:3]  # First 3 elements are position
                distance_to_target = np.linalg.norm(current_position - target_position)

                if distance_to_target < scenario_config.get('success_threshold', 1.0):
                    scenario_results['success'] = True
                    logger.info(f"Scenario completed successfully in {step} steps")
                    break

                time.sleep(0.1)  # 10Hz control loop

            # Calculate performance metrics
            scenario_results['end_time'] = time.time()
            scenario_results['duration'] = scenario_results['end_time'] - scenario_results['start_time']
            scenario_results['test_data'] = self.test_data.copy()
            scenario_results['performance_metrics'] = self._calculate_performance_metrics()

        except Exception as e:
            logger.error(f"Test scenario failed: {e}")
            scenario_results['failure_reason'] = str(e)

        finally:
            self.test_running = False

        return scenario_results

    def _start_safety_monitoring(self) -> None:
        """Start safety monitoring thread"""
        safety_thread = threading.Thread(target=self._safety_monitor_loop)
        safety_thread.daemon = True
        safety_thread.start()

    def _safety_monitor_loop(self) -> None:
        """Continuous safety monitoring loop"""
        while self.safety_monitor_active:
            try:
                if self.flight_computer.connected:
                    state = self.flight_computer.read_state()

                    # Check safety conditions
                    safety_violations = self._check_safety_conditions(state)

                    if safety_violations:
                        logger.critical(f"Safety violations detected: {safety_violations}")
                        self._trigger_emergency_stop()

                time.sleep(0.1)  # Check every 100ms

            except Exception as e:
                logger.error(f"Safety monitoring error: {e}")
                time.sleep(1.0)

    def _check_safety_conditions(self, state: HardwareState) -> List[str]:
        """Check if current state violates safety conditions"""
        violations = []

        # Check velocity limits
        velocity_magnitude = np.linalg.norm(state.velocity)
        if velocity_magnitude > self.safety_limits['max_velocity']:
            violations.append(f"Velocity exceeds limit: {velocity_magnitude:.2f} > {self.safety_limits['max_velocity']}")

        # Check fuel level
        if state.fuel_level < self.safety_limits['min_fuel_level']:
            violations.append(f"Fuel level critical: {state.fuel_level:.2f} < {self.safety_limits['min_fuel_level']}")

        # Check temperatures
        for component, temp in state.temperature.items():
            if temp > self.safety_limits['max_temperature']:
                violations.append(f"Temperature critical on {component}: {temp:.1f}°C")

        # Check communication status
        if not state.communication_status:
            violations.append("Ground communication lost")

        return violations

    def _trigger_emergency_stop(self) -> None:
        """Trigger emergency stop procedure"""
        if not self.emergency_stop_triggered:
            self.emergency_stop_triggered = True
            self.flight_computer.emergency_stop()
            logger.critical("EMERGENCY STOP TRIGGERED")

    def _convert_ai_action_to_hardware_command(self, ai_action: np.ndarray) -> HardwareCommand:
        """Convert AI action to hardware command format"""
        return HardwareCommand(
            timestamp=time.time(),
            thrust_vector=ai_action[:3],  # First 3 values are thrust
            torque_vector=ai_action[3:6],  # Next 3 values are torque
            thruster_selection=list(range(8)),  # Use all available thrusters
            command_id=f"AI_{int(time.time() * 1000000) % 1000000:06d}",
            priority=5,  # Normal priority
            safety_override=False
        )

    def _convert_hardware_state_to_ai_state(self, hardware_state: HardwareState,
                                          sensor_data: Optional[Dict]) -> np.ndarray:
        """Convert hardware state to AI agent state format"""
        # Standard 12-element state vector for AI
        ai_state = np.zeros(12)

        ai_state[0:3] = hardware_state.position
        ai_state[3:6] = hardware_state.velocity
        ai_state[6:9] = hardware_state.orientation
        ai_state[9] = hardware_state.fuel_level
        ai_state[10] = hardware_state.power_level
        ai_state[11] = 1.0 if hardware_state.communication_status else 0.0

        return ai_state

    def _calculate_performance_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics from test data"""
        if not self.test_data:
            return {}

        successful_commands = sum(1 for data in self.test_data if data['success'])
        total_commands = len(self.test_data)

        return {
            'command_success_rate': successful_commands / total_commands if total_commands > 0 else 0.0,
            'total_commands': total_commands,
            'successful_commands': successful_commands,
            'average_command_interval': np.mean([
                self.test_data[i+1]['timestamp'] - self.test_data[i]['timestamp']
                for i in range(len(self.test_data) - 1)
            ]) if len(self.test_data) > 1 else 0.0
        }


# Example usage and testing
if __name__ == "__main__":
    # Example HIL test configuration
    flight_computer_config = {
        'ip_address': '192.168.1.100',
        'port': 8080,
        'timeout': 2.0
    }

    sensor_config = {
        'serial_port': '/dev/ttyUSB0',
        'baud_rate': 115200
    }

    # Initialize HIL controller
    hil_controller = HILTestController(flight_computer_config, sensor_config)

    # Example test scenario
    test_scenario = {
        'name': 'Basic Docking Test',
        'target_position': [0, 0, 0],
        'success_threshold': 0.5,
        'max_steps': 500
    }

    try:
        # Initialize test session
        if hil_controller.initialize_test_session():
            logger.info("HIL system ready for testing")

            # Here you would load your trained AI agent and run tests
            # results = hil_controller.run_test_scenario(ai_agent, test_scenario)
            # print(f"Test results: {results}")

        else:
            logger.error("Failed to initialize HIL system")

    finally:
        hil_controller.shutdown_test_session()
