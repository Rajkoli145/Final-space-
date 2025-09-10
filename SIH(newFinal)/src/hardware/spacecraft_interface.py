"""
Spacecraft Hardware Integration Interface for NEW PHASE 3

This module provides the primary interface between the Phase 2 AI system and
real spacecraft hardware. It handles communication with spacecraft bus systems,
sensor data acquisition, actuator control, and system health monitoring.

Key Features:
- Real-time sensor data acquisition from multiple sources
- Direct actuator control (thrusters, reaction wheels, magnetorquers)
- Spacecraft bus integration (power, thermal, communication)
- Hardware health monitoring and fault detection
- Standardized interface for different spacecraft platforms
- Thread-safe operations for real-time performance

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 3 - Real-World Integration & Deployment
"""

import time
import threading
import logging
import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import deque
import serial
import socket
import struct
from pathlib import Path

# Hardware communication protocols
from enum import Enum

class HardwareProtocol(Enum):
    """Supported hardware communication protocols"""
    SERIAL = "serial"
    ETHERNET = "ethernet"
    CAN_BUS = "can_bus"
    I2C = "i2c"
    SPI = "spi"
    USB = "usb"


class SpacecraftSystemStatus(Enum):
    """Spacecraft system status indicators"""
    NOMINAL = "nominal"
    DEGRADED = "degraded"
    FAULT = "fault"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


@dataclass
class SensorData:
    """Container for sensor data with metadata"""
    timestamp: float
    sensor_type: str
    data: np.ndarray
    quality: float = 1.0  # 0.0 to 1.0 quality indicator
    status: SpacecraftSystemStatus = SpacecraftSystemStatus.NOMINAL
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActuatorCommand:
    """Container for actuator commands"""
    timestamp: float
    actuator_type: str
    command: np.ndarray
    duration: float = 0.0
    priority: int = 0  # Higher number = higher priority
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemHealth:
    """Spacecraft system health information"""
    timestamp: float
    subsystem: str
    status: SpacecraftSystemStatus
    temperature: float
    power_consumption: float
    voltage: float
    current: float
    error_count: int = 0
    last_error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class HardwareInterface(ABC):
    """Abstract base class for hardware interfaces"""

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize hardware connection"""
        pass

    @abstractmethod
    def read_data(self) -> Optional[Any]:
        """Read data from hardware"""
        pass

    @abstractmethod
    def write_data(self, data: Any) -> bool:
        """Write data to hardware"""
        pass

    @abstractmethod
    def get_status(self) -> SpacecraftSystemStatus:
        """Get hardware status"""
        pass

    @abstractmethod
    def shutdown(self):
        """Shutdown hardware connection"""
        pass


class SerialInterface(HardwareInterface):
    """Serial communication interface for spacecraft systems"""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.connection = None
        self.logger = logging.getLogger(__name__)

    def initialize(self) -> bool:
        """Initialize serial connection"""
        try:
            self.connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS
            )
            self.logger.info(f"Serial interface initialized on {self.port}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize serial interface: {e}")
            return False

    def read_data(self) -> Optional[bytes]:
        """Read data from serial port"""
        if not self.connection or not self.connection.is_open:
            return None

        try:
            if self.connection.in_waiting > 0:
                return self.connection.read(self.connection.in_waiting)
        except Exception as e:
            self.logger.error(f"Serial read error: {e}")

        return None

    def write_data(self, data: bytes) -> bool:
        """Write data to serial port"""
        if not self.connection or not self.connection.is_open:
            return False

        try:
            self.connection.write(data)
            self.connection.flush()
            return True
        except Exception as e:
            self.logger.error(f"Serial write error: {e}")
            return False

    def get_status(self) -> SpacecraftSystemStatus:
        """Get serial interface status"""
        if self.connection and self.connection.is_open:
            return SpacecraftSystemStatus.NOMINAL
        return SpacecraftSystemStatus.OFFLINE

    def shutdown(self):
        """Close serial connection"""
        if self.connection and self.connection.is_open:
            self.connection.close()
            self.logger.info(f"Serial interface on {self.port} closed")


class EthernetInterface(HardwareInterface):
    """Ethernet communication interface for spacecraft systems"""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.logger = logging.getLogger(__name__)

    def initialize(self) -> bool:
        """Initialize ethernet connection"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            self.socket.connect((self.host, self.port))
            self.logger.info(f"Ethernet interface connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize ethernet interface: {e}")
            return False

    def read_data(self) -> Optional[bytes]:
        """Read data from ethernet socket"""
        if not self.socket:
            return None

        try:
            self.socket.settimeout(0.1)  # Non-blocking read
            data = self.socket.recv(4096)
            return data if data else None
        except socket.timeout:
            return None
        except Exception as e:
            self.logger.error(f"Ethernet read error: {e}")
            return None

    def write_data(self, data: bytes) -> bool:
        """Write data to ethernet socket"""
        if not self.socket:
            return False

        try:
            self.socket.send(data)
            return True
        except Exception as e:
            self.logger.error(f"Ethernet write error: {e}")
            return False

    def get_status(self) -> SpacecraftSystemStatus:
        """Get ethernet interface status"""
        if self.socket:
            return SpacecraftSystemStatus.NOMINAL
        return SpacecraftSystemStatus.OFFLINE

    def shutdown(self):
        """Close ethernet connection"""
        if self.socket:
            self.socket.close()
            self.socket = None
            self.logger.info(f"Ethernet interface to {self.host}:{self.port} closed")


class SpacecraftInterface:
    """Main spacecraft hardware integration interface"""

    def __init__(self, config_file: Optional[str] = None):
        self.logger = logging.getLogger(__name__)

        # System state
        self.is_initialized = False
        self.is_running = False
        self.last_update = 0.0

        # Hardware interfaces
        self.interfaces: Dict[str, HardwareInterface] = {}

        # Data buffers (thread-safe)
        self.sensor_data_buffer = deque(maxlen=1000)
        self.actuator_command_queue = deque(maxlen=100)
        self.system_health_buffer = deque(maxlen=500)

        # Threading
        self.data_lock = threading.RLock()
        self.command_lock = threading.RLock()
        self.worker_threads = {}
        self.stop_event = threading.Event()

        # Callbacks
        self.data_callbacks: List[Callable] = []
        self.health_callbacks: List[Callable] = []
        self.fault_callbacks: List[Callable] = []

        # System configuration
        self.config = self._load_config(config_file)

        # Performance monitoring
        self.performance_stats = {
            'sensor_data_rate': 0.0,
            'command_rate': 0.0,
            'interface_latency': {},
            'error_count': 0,
            'uptime': 0.0
        }

    def _load_config(self, config_file: Optional[str]) -> Dict[str, Any]:
        """Load spacecraft interface configuration"""
        default_config = {
            'interfaces': {
                'flight_computer': {
                    'type': 'serial',
                    'port': '/dev/ttyUSB0',
                    'baudrate': 115200
                },
                'sensor_hub': {
                    'type': 'ethernet',
                    'host': '192.168.1.100',
                    'port': 8080
                },
                'actuator_controller': {
                    'type': 'serial',
                    'port': '/dev/ttyUSB1',
                    'baudrate': 57600
                }
            },
            'update_rate': 100.0,  # Hz
            'health_check_interval': 1.0,  # seconds
            'command_timeout': 0.1,  # seconds
            'max_retries': 3,
            'enable_redundancy': True,
            'log_level': 'INFO'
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
        """Initialize spacecraft interface system"""
        self.logger.info("Initializing spacecraft interface system...")

        try:
            # Initialize hardware interfaces
            for interface_name, interface_config in self.config['interfaces'].items():
                interface = self._create_interface(interface_name, interface_config)
                if interface and interface.initialize():
                    self.interfaces[interface_name] = interface
                    self.logger.info(f"Interface '{interface_name}' initialized successfully")
                else:
                    self.logger.error(f"Failed to initialize interface '{interface_name}'")
                    return False

            # Start worker threads
            self._start_worker_threads()

            self.is_initialized = True
            self.is_running = True
            self.logger.info("Spacecraft interface system initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize spacecraft interface: {e}")
            return False

    def _create_interface(self, name: str, config: Dict[str, Any]) -> Optional[HardwareInterface]:
        """Create hardware interface based on configuration"""
        interface_type = config.get('type', '').lower()

        try:
            if interface_type == 'serial':
                return SerialInterface(
                    port=config['port'],
                    baudrate=config.get('baudrate', 115200),
                    timeout=config.get('timeout', 1.0)
                )
            elif interface_type == 'ethernet':
                return EthernetInterface(
                    host=config['host'],
                    port=config['port'],
                    timeout=config.get('timeout', 5.0)
                )
            else:
                self.logger.error(f"Unknown interface type: {interface_type}")
                return None

        except Exception as e:
            self.logger.error(f"Failed to create interface '{name}': {e}")
            return None

    def _start_worker_threads(self):
        """Start background worker threads"""
        # Sensor data acquisition thread
        self.worker_threads['sensor_reader'] = threading.Thread(
            target=self._sensor_reader_worker,
            daemon=True
        )
        self.worker_threads['sensor_reader'].start()

        # Command processor thread
        self.worker_threads['command_processor'] = threading.Thread(
            target=self._command_processor_worker,
            daemon=True
        )
        self.worker_threads['command_processor'].start()

        # Health monitor thread
        self.worker_threads['health_monitor'] = threading.Thread(
            target=self._health_monitor_worker,
            daemon=True
        )
        self.worker_threads['health_monitor'].start()

        # Performance monitor thread
        self.worker_threads['performance_monitor'] = threading.Thread(
            target=self._performance_monitor_worker,
            daemon=True
        )
        self.worker_threads['performance_monitor'].start()

        self.logger.info("Worker threads started")

    def _sensor_reader_worker(self):
        """Background thread for reading sensor data"""
        update_interval = 1.0 / self.config['update_rate']

        while not self.stop_event.is_set():
            try:
                start_time = time.time()

                # Read from all sensor interfaces
                for interface_name, interface in self.interfaces.items():
                    if 'sensor' in interface_name.lower():
                        data = interface.read_data()
                        if data:
                            sensor_data = self._parse_sensor_data(interface_name, data)
                            if sensor_data:
                                with self.data_lock:
                                    self.sensor_data_buffer.append(sensor_data)

                                # Notify callbacks
                                for callback in self.data_callbacks:
                                    try:
                                        callback(sensor_data)
                                    except Exception as e:
                                        self.logger.error(f"Sensor data callback error: {e}")

                # Maintain update rate
                elapsed = time.time() - start_time
                sleep_time = max(0, update_interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                self.logger.error(f"Sensor reader worker error: {e}")
                time.sleep(0.1)

    def _command_processor_worker(self):
        """Background thread for processing actuator commands"""
        while not self.stop_event.is_set():
            try:
                with self.command_lock:
                    if self.actuator_command_queue:
                        command = self.actuator_command_queue.popleft()
                        self._execute_actuator_command(command)

                time.sleep(0.01)  # 100Hz command processing

            except Exception as e:
                self.logger.error(f"Command processor worker error: {e}")
                time.sleep(0.1)

    def _health_monitor_worker(self):
        """Background thread for monitoring system health"""
        check_interval = self.config['health_check_interval']

        while not self.stop_event.is_set():
            try:
                # Check interface health
                for interface_name, interface in self.interfaces.items():
                    status = interface.get_status()
                    health_data = SystemHealth(
                        timestamp=time.time(),
                        subsystem=interface_name,
                        status=status,
                        temperature=0.0,  # Would read from actual sensors
                        power_consumption=0.0,
                        voltage=0.0,
                        current=0.0
                    )

                    with self.data_lock:
                        self.system_health_buffer.append(health_data)

                    # Notify health callbacks
                    for callback in self.health_callbacks:
                        try:
                            callback(health_data)
                        except Exception as e:
                            self.logger.error(f"Health callback error: {e}")

                    # Check for faults
                    if status == SpacecraftSystemStatus.FAULT:
                        for callback in self.fault_callbacks:
                            try:
                                callback(health_data)
                            except Exception as e:
                                self.logger.error(f"Fault callback error: {e}")

                time.sleep(check_interval)

            except Exception as e:
                self.logger.error(f"Health monitor worker error: {e}")
                time.sleep(1.0)

    def _performance_monitor_worker(self):
        """Background thread for monitoring performance metrics"""
        while not self.stop_event.is_set():
            try:
                # Update performance statistics
                current_time = time.time()

                with self.data_lock:
                    # Calculate data rates
                    recent_sensor_data = [
                        data for data in self.sensor_data_buffer
                        if current_time - data.timestamp < 1.0
                    ]
                    self.performance_stats['sensor_data_rate'] = len(recent_sensor_data)

                with self.command_lock:
                    recent_commands = [
                        cmd for cmd in self.actuator_command_queue
                        if current_time - cmd.timestamp < 1.0
                    ]
                    self.performance_stats['command_rate'] = len(recent_commands)

                # Update uptime
                if self.is_running:
                    self.performance_stats['uptime'] = current_time - self.last_update

                time.sleep(1.0)  # Update every second

            except Exception as e:
                self.logger.error(f"Performance monitor worker error: {e}")
                time.sleep(1.0)

    def _parse_sensor_data(self, interface_name: str, raw_data: bytes) -> Optional[SensorData]:
        """Parse raw sensor data into structured format"""
        try:
            # This is a simplified parser - would be customized for actual spacecraft protocols
            if len(raw_data) < 8:
                return None

            # Example: assume data is timestamped float array
            timestamp = struct.unpack('d', raw_data[:8])[0]
            data_array = np.frombuffer(raw_data[8:], dtype=np.float32)

            return SensorData(
                timestamp=timestamp,
                sensor_type=interface_name,
                data=data_array,
                quality=1.0,
                status=SpacecraftSystemStatus.NOMINAL
            )

        except Exception as e:
            self.logger.error(f"Failed to parse sensor data from {interface_name}: {e}")
            return None

    def _execute_actuator_command(self, command: ActuatorCommand):
        """Execute actuator command through appropriate interface"""
        try:
            # Find appropriate interface for actuator
            interface_name = f"{command.actuator_type}_controller"
            interface = self.interfaces.get(interface_name)

            if not interface:
                self.logger.error(f"No interface found for actuator: {command.actuator_type}")
                return

            # Format command for hardware
            command_data = self._format_actuator_command(command)
            if command_data:
                success = interface.write_data(command_data)
                if not success:
                    self.logger.error(f"Failed to send command to {command.actuator_type}")

        except Exception as e:
            self.logger.error(f"Failed to execute actuator command: {e}")

    def _format_actuator_command(self, command: ActuatorCommand) -> Optional[bytes]:
        """Format actuator command for hardware transmission"""
        try:
            # This would be customized for actual spacecraft command protocols
            timestamp_bytes = struct.pack('d', command.timestamp)
            command_bytes = command.command.astype(np.float32).tobytes()
            return timestamp_bytes + command_bytes

        except Exception as e:
            self.logger.error(f"Failed to format actuator command: {e}")
            return None

    # Public API methods
    def get_latest_sensor_data(self, sensor_type: Optional[str] = None) -> List[SensorData]:
        """Get latest sensor data, optionally filtered by sensor type"""
        with self.data_lock:
            if sensor_type:
                return [data for data in self.sensor_data_buffer if data.sensor_type == sensor_type]
            return list(self.sensor_data_buffer)

    def send_actuator_command(self, command: ActuatorCommand) -> bool:
        """Send command to actuator"""
        try:
            with self.command_lock:
                self.actuator_command_queue.append(command)
            return True
        except Exception as e:
            self.logger.error(f"Failed to queue actuator command: {e}")
            return False

    def get_system_health(self) -> List[SystemHealth]:
        """Get system health information"""
        with self.data_lock:
            return list(self.system_health_buffer)

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        return self.performance_stats.copy()

    def add_data_callback(self, callback: Callable[[SensorData], None]):
        """Add callback for sensor data updates"""
        self.data_callbacks.append(callback)

    def add_health_callback(self, callback: Callable[[SystemHealth], None]):
        """Add callback for health updates"""
        self.health_callbacks.append(callback)

    def add_fault_callback(self, callback: Callable[[SystemHealth], None]):
        """Add callback for fault notifications"""
        self.fault_callbacks.append(callback)

    def shutdown(self):
        """Shutdown spacecraft interface system"""
        self.logger.info("Shutting down spacecraft interface system...")

        # Stop worker threads
        self.stop_event.set()
        for thread_name, thread in self.worker_threads.items():
            if thread.is_alive():
                thread.join(timeout=2.0)
                if thread.is_alive():
                    self.logger.warning(f"Thread {thread_name} did not stop gracefully")

        # Shutdown hardware interfaces
        for interface_name, interface in self.interfaces.items():
            try:
                interface.shutdown()
            except Exception as e:
                self.logger.error(f"Error shutting down interface {interface_name}: {e}")

        self.is_running = False
        self.logger.info("Spacecraft interface system shutdown complete")


# Utility functions for external integration
def create_spacecraft_interface(config_file: Optional[str] = None) -> SpacecraftInterface:
    """Factory function to create spacecraft interface"""
    return SpacecraftInterface(config_file)


def validate_sensor_data(sensor_data: SensorData) -> bool:
    """Validate sensor data integrity"""
    return (
        sensor_data.timestamp > 0 and
        sensor_data.data is not None and
        len(sensor_data.data) > 0 and
        0.0 <= sensor_data.quality <= 1.0
    )


def validate_actuator_command(command: ActuatorCommand) -> bool:
    """Validate actuator command"""
    return (
        command.timestamp > 0 and
        command.command is not None and
        len(command.command) > 0 and
        command.duration >= 0
    )


if __name__ == "__main__":
    # Example usage and testing
    logging.basicConfig(level=logging.INFO)

    # Create spacecraft interface
    spacecraft = SpacecraftInterface()

    # Add example callbacks
    def sensor_callback(data: SensorData):
        print(f"Sensor data: {data.sensor_type} - {len(data.data)} values")

    def health_callback(health: SystemHealth):
        print(f"Health: {health.subsystem} - {health.status}")

    spacecraft.add_data_callback(sensor_callback)
    spacecraft.add_health_callback(health_callback)

    # Initialize and run
    if spacecraft.initialize():
        print("Spacecraft interface running. Press Ctrl+C to stop.")
        try:
            # Example: send a thruster command
            thruster_command = ActuatorCommand(
                timestamp=time.time(),
                actuator_type="thruster",
                command=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),  # Small thrust in X
                duration=1.0
            )
            spacecraft.send_actuator_command(thruster_command)

            # Run for demonstration
            time.sleep(10)

        except KeyboardInterrupt:
            print("\nShutdown requested by user")
        finally:
            spacecraft.shutdown()
    else:
        print("Failed to initialize spacecraft interface")
