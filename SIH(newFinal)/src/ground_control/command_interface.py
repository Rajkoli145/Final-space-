"""
NEW PHASE 3 - Spacecraft Command Interface System
Advanced command processing and execution system for spacecraft operations.

This module provides comprehensive command interface capabilities including
command validation, execution, scheduling, and safety verification for
spacecraft docking missions.
"""

import asyncio
import json
import logging
import time
import threading
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
import queue
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import websockets
import ssl


class CommandType(Enum):
    """Command type enumeration"""
    NAVIGATION = "navigation"
    ATTITUDE = "attitude"
    THRUSTER = "thruster"
    SENSOR = "sensor"
    MISSION = "mission"
    EMERGENCY = "emergency"
    SYSTEM = "system"
    DIAGNOSTIC = "diagnostic"
    CALIBRATION = "calibration"
    CONFIGURATION = "configuration"


class CommandPriority(Enum):
    """Command priority levels"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4
    EMERGENCY = 5


class CommandStatus(Enum):
    """Command execution status"""
    PENDING = "pending"
    QUEUED = "queued"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    ABORTED = "aborted"


class AuthorizationLevel(Enum):
    """Authorization levels for commands"""
    OPERATOR = 1
    SUPERVISOR = 2
    MISSION_DIRECTOR = 3
    FLIGHT_DIRECTOR = 4
    EMERGENCY = 5


@dataclass
class CommandParameter:
    """Command parameter definition"""
    name: str
    value: Any
    type: str  # int, float, str, bool, list, dict
    unit: str = ""
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    required: bool = True
    description: str = ""


@dataclass
class CommandDefinition:
    """Command definition with validation rules"""
    command_type: str
    command_name: str
    parameters: List[CommandParameter]
    required_auth_level: int
    execution_timeout: float = 30.0
    requires_confirmation: bool = False
    is_reversible: bool = True
    safety_critical: bool = False
    description: str = ""


@dataclass
class Command:
    """Command data structure"""
    command_id: str
    timestamp: float
    command_type: str
    command_name: str
    target_spacecraft: str
    parameters: Dict[str, Any]
    priority: int = CommandPriority.NORMAL.value
    execution_time: Optional[float] = None  # Scheduled execution time
    timeout: float = 30.0
    requires_confirmation: bool = False
    operator_id: str = "unknown"
    authorization_level: int = AuthorizationLevel.OPERATOR.value
    status: str = CommandStatus.PENDING.value
    creation_time: float = field(default_factory=time.time)
    execution_start_time: Optional[float] = None
    execution_end_time: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    retries: int = 0
    max_retries: int = 3


@dataclass
class CommandResult:
    """Command execution result"""
    command_id: str
    success: bool
    execution_time: float
    result_data: Dict[str, Any]
    error_message: Optional[str] = None
    telemetry_snapshot: Optional[Dict[str, Any]] = None
    performance_metrics: Optional[Dict[str, float]] = None


class CommandValidator:
    """Command validation system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.command_definitions = {}
        self._load_command_definitions()

    def _load_command_definitions(self):
        """Load command definitions and validation rules"""
        # Navigation commands
        self.command_definitions["set_target_position"] = CommandDefinition(
            command_type=CommandType.NAVIGATION.value,
            command_name="set_target_position",
            parameters=[
                CommandParameter("x", 0.0, "float", "m", -10000, 10000, True, "Target X position"),
                CommandParameter("y", 0.0, "float", "m", -10000, 10000, True, "Target Y position"),
                CommandParameter("z", 0.0, "float", "m", -10000, 10000, True, "Target Z position"),
                CommandParameter("approach_velocity", 0.1, "float", "m/s", 0.01, 5.0, False, "Approach velocity")
            ],
            required_auth_level=AuthorizationLevel.SUPERVISOR.value,
            execution_timeout=60.0,
            requires_confirmation=True,
            description="Set target position for navigation"
        )

        self.command_definitions["execute_maneuver"] = CommandDefinition(
            command_type=CommandType.NAVIGATION.value,
            command_name="execute_maneuver",
            parameters=[
                CommandParameter("delta_v", [0.0, 0.0, 0.0], "list", "m/s", description="Delta-V vector"),
                CommandParameter("burn_duration", 10.0, "float", "s", 0.1, 300.0, True, "Burn duration"),
                CommandParameter("start_delay", 0.0, "float", "s", 0.0, 3600.0, False, "Start delay")
            ],
            required_auth_level=AuthorizationLevel.MISSION_DIRECTOR.value,
            execution_timeout=600.0,
            requires_confirmation=True,
            safety_critical=True,
            description="Execute orbital maneuver"
        )

        # Attitude commands
        self.command_definitions["set_attitude"] = CommandDefinition(
            command_type=CommandType.ATTITUDE.value,
            command_name="set_attitude",
            parameters=[
                CommandParameter("roll", 0.0, "float", "rad", -np.pi, np.pi, True, "Roll angle"),
                CommandParameter("pitch", 0.0, "float", "rad", -np.pi/2, np.pi/2, True, "Pitch angle"),
                CommandParameter("yaw", 0.0, "float", "rad", -np.pi, np.pi, True, "Yaw angle"),
                CommandParameter("rate_limit", 0.1, "float", "rad/s", 0.01, 1.0, False, "Angular rate limit")
            ],
            required_auth_level=AuthorizationLevel.OPERATOR.value,
            execution_timeout=120.0,
            description="Set spacecraft attitude"
        )

        # Emergency commands
        self.command_definitions["emergency_stop"] = CommandDefinition(
            command_type=CommandType.EMERGENCY.value,
            command_name="emergency_stop",
            parameters=[],
            required_auth_level=AuthorizationLevel.EMERGENCY.value,
            execution_timeout=5.0,
            requires_confirmation=False,
            is_reversible=False,
            safety_critical=True,
            description="Emergency stop all operations"
        )

        self.command_definitions["safe_mode"] = CommandDefinition(
            command_type=CommandType.EMERGENCY.value,
            command_name="safe_mode",
            parameters=[
                CommandParameter("mode_type", "hold", "str", description="Safe mode type: hold, abort, recovery")
            ],
            required_auth_level=AuthorizationLevel.SUPERVISOR.value,
            execution_timeout=10.0,
            requires_confirmation=True,
            description="Enter safe mode"
        )

        # System commands
        self.command_definitions["system_reset"] = CommandDefinition(
            command_type=CommandType.SYSTEM.value,
            command_name="system_reset",
            parameters=[
                CommandParameter("subsystem", "all", "str", description="Subsystem to reset")
            ],
            required_auth_level=AuthorizationLevel.FLIGHT_DIRECTOR.value,
            execution_timeout=60.0,
            requires_confirmation=True,
            description="Reset system or subsystem"
        )

        # Sensor commands
        self.command_definitions["calibrate_sensors"] = CommandDefinition(
            command_type=CommandType.SENSOR.value,
            command_name="calibrate_sensors",
            parameters=[
                CommandParameter("sensor_type", "all", "str", description="Sensor type to calibrate"),
                CommandParameter("calibration_mode", "standard", "str", description="Calibration mode")
            ],
            required_auth_level=AuthorizationLevel.SUPERVISOR.value,
            execution_timeout=300.0,
            description="Calibrate spacecraft sensors"
        )

    def validate_command(self, command: Command) -> Tuple[bool, str]:
        """Validate command against definitions"""
        try:
            # Check if command definition exists
            cmd_def = self.command_definitions.get(command.command_name)
            if not cmd_def:
                return False, f"Unknown command: {command.command_name}"

            # Check authorization level
            if command.authorization_level < cmd_def.required_auth_level:
                return False, f"Insufficient authorization level. Required: {cmd_def.required_auth_level}, Got: {command.authorization_level}"

            # Validate command type matches
            if command.command_type != cmd_def.command_type:
                return False, f"Command type mismatch. Expected: {cmd_def.command_type}, Got: {command.command_type}"

            # Validate parameters
            for param_def in cmd_def.parameters:
                param_name = param_def.name

                # Check required parameters
                if param_def.required and param_name not in command.parameters:
                    return False, f"Missing required parameter: {param_name}"

                if param_name in command.parameters:
                    value = command.parameters[param_name]

                    # Type validation
                    if not self._validate_parameter_type(value, param_def.type):
                        return False, f"Invalid type for parameter {param_name}. Expected: {param_def.type}"

                    # Range validation for numeric parameters
                    if param_def.type in ["int", "float"] and value is not None:
                        if param_def.min_value is not None and value < param_def.min_value:
                            return False, f"Parameter {param_name} below minimum: {param_def.min_value}"
                        if param_def.max_value is not None and value > param_def.max_value:
                            return False, f"Parameter {param_name} above maximum: {param_def.max_value}"

            return True, "Command validation successful"

        except Exception as e:
            return False, f"Validation error: {str(e)}"

    def _validate_parameter_type(self, value: Any, expected_type: str) -> bool:
        """Validate parameter type"""
        type_map = {
            "int": int,
            "float": (int, float),
            "str": str,
            "bool": bool,
            "list": list,
            "dict": dict
        }

        expected_python_type = type_map.get(expected_type)
        if expected_python_type is None:
            return False

        return isinstance(value, expected_python_type)


class CommandScheduler:
    """Command scheduling and timing system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.scheduled_commands = queue.PriorityQueue()
        self.scheduler_thread = None
        self.running = False
        self.callbacks = []

    def start(self):
        """Start the command scheduler"""
        if self.running:
            return

        self.running = True
        self.scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self.scheduler_thread.start()
        self.logger.info("Command scheduler started")

    def stop(self):
        """Stop the command scheduler"""
        self.running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)
        self.logger.info("Command scheduler stopped")

    def schedule_command(self, command: Command):
        """Schedule command for future execution"""
        if command.execution_time is None:
            command.execution_time = time.time()

        # Priority queue uses (time, priority, command) tuple
        priority_item = (command.execution_time, -command.priority, command)
        self.scheduled_commands.put(priority_item)

        self.logger.info(f"Command scheduled: {command.command_id} at {datetime.fromtimestamp(command.execution_time)}")

    def _scheduler_loop(self):
        """Main scheduler loop"""
        while self.running:
            try:
                # Get next scheduled command with timeout
                try:
                    execution_time, neg_priority, command = self.scheduled_commands.get(timeout=1.0)
                except queue.Empty:
                    continue

                # Wait until execution time
                current_time = time.time()
                if execution_time > current_time:
                    sleep_time = min(execution_time - current_time, 1.0)
                    time.sleep(sleep_time)

                    # Put command back if not time yet
                    if time.time() < execution_time:
                        self.scheduled_commands.put((execution_time, neg_priority, command))
                        continue

                # Execute command through callbacks
                command.status = CommandStatus.EXECUTING.value
                command.execution_start_time = time.time()

                for callback in self.callbacks:
                    try:
                        callback(command)
                    except Exception as e:
                        self.logger.error(f"Scheduler callback error: {e}")

                self.scheduled_commands.task_done()

            except Exception as e:
                self.logger.error(f"Scheduler loop error: {e}")

    def register_callback(self, callback: Callable[[Command], None]):
        """Register callback for scheduled command execution"""
        self.callbacks.append(callback)


class SpacecraftConnectionManager:
    """Manage connections to spacecraft"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.connections = {}  # spacecraft_id -> connection_info
        self.connection_status = {}  # spacecraft_id -> status
        self.communication_stats = defaultdict(dict)

    def register_spacecraft(self, spacecraft_id: str, connection_info: Dict[str, Any]):
        """Register spacecraft connection"""
        self.connections[spacecraft_id] = connection_info
        self.connection_status[spacecraft_id] = {
            'status': 'registered',
            'last_contact': time.time(),
            'registration_time': time.time(),
            'command_success_rate': 1.0,
            'average_response_time': 0.0,
            'total_commands': 0,
            'failed_commands': 0
        }

        self.logger.info(f"Spacecraft registered: {spacecraft_id}")

    def send_command(self, spacecraft_id: str, command: Command) -> CommandResult:
        """Send command to spacecraft"""
        if spacecraft_id not in self.connections:
            return CommandResult(
                command_id=command.command_id,
                success=False,
                execution_time=time.time(),
                result_data={},
                error_message=f"Spacecraft {spacecraft_id} not registered"
            )

        connection_info = self.connections[spacecraft_id]

        try:
            # Simulate command transmission and execution
            start_time = time.time()

            # Update connection status
            self.connection_status[spacecraft_id]['last_contact'] = start_time
            self.connection_status[spacecraft_id]['total_commands'] += 1

            # Execute command based on type
            result = self._execute_spacecraft_command(spacecraft_id, command)

            execution_time = time.time() - start_time

            # Update statistics
            status = self.connection_status[spacecraft_id]
            if result.success:
                status['average_response_time'] = (
                    (status['average_response_time'] * (status['total_commands'] - 1) + execution_time) /
                    status['total_commands']
                )
            else:
                status['failed_commands'] += 1

            status['command_success_rate'] = (
                (status['total_commands'] - status['failed_commands']) / status['total_commands']
            )

            result.execution_time = execution_time
            return result

        except Exception as e:
            self.connection_status[spacecraft_id]['failed_commands'] += 1
            return CommandResult(
                command_id=command.command_id,
                success=False,
                execution_time=time.time() - start_time,
                result_data={},
                error_message=f"Command execution error: {str(e)}"
            )

    def _execute_spacecraft_command(self, spacecraft_id: str, command: Command) -> CommandResult:
        """Execute command on spacecraft (mock implementation)"""
        # This is a mock implementation. In production, this would:
        # 1. Format command for spacecraft protocol
        # 2. Send command via appropriate communication channel
        # 3. Wait for acknowledgment and result
        # 4. Parse and validate response

        time.sleep(0.1)  # Simulate transmission delay

        # Mock execution based on command type
        if command.command_type == CommandType.EMERGENCY.value:
            return CommandResult(
                command_id=command.command_id,
                success=True,
                execution_time=time.time(),
                result_data={'emergency_response': 'activated', 'systems_status': 'safe'},
                performance_metrics={'response_time': 0.05}
            )

        elif command.command_type == CommandType.NAVIGATION.value:
            return CommandResult(
                command_id=command.command_id,
                success=True,
                execution_time=time.time(),
                result_data={
                    'navigation_status': 'executing',
                    'target_acquired': True,
                    'estimated_completion': time.time() + 30
                },
                performance_metrics={'accuracy': 0.95, 'fuel_consumption': 0.1}
            )

        elif command.command_type == CommandType.ATTITUDE.value:
            return CommandResult(
                command_id=command.command_id,
                success=True,
                execution_time=time.time(),
                result_data={
                    'attitude_status': 'adjusting',
                    'current_attitude': command.parameters,
                    'stabilization_time': 15.0
                },
                performance_metrics={'precision': 0.001, 'settling_time': 12.5}
            )

        else:
            return CommandResult(
                command_id=command.command_id,
                success=True,
                execution_time=time.time(),
                result_data={'status': 'completed'},
                performance_metrics={'execution_time': 1.0}
            )

    def get_connection_status(self, spacecraft_id: str) -> Optional[Dict[str, Any]]:
        """Get connection status for spacecraft"""
        return self.connection_status.get(spacecraft_id)

    def get_all_connections(self) -> Dict[str, Dict[str, Any]]:
        """Get all connection statuses"""
        return self.connection_status.copy()


class CommandInterface:
    """Main spacecraft command interface system"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._default_config()
        self.logger = logging.getLogger(__name__)

        # Initialize subsystems
        self.validator = CommandValidator()
        self.scheduler = CommandScheduler()
        self.connection_manager = SpacecraftConnectionManager()

        # Command tracking
        self.active_commands = {}  # command_id -> Command
        self.command_history = deque(maxlen=self.config['max_history'])
        self.command_queue = queue.PriorityQueue()

        # Execution thread pool
        self.executor = ThreadPoolExecutor(max_workers=self.config['max_concurrent_commands'])

        # Statistics
        self.stats = {
            'total_commands': 0,
            'successful_commands': 0,
            'failed_commands': 0,
            'average_execution_time': 0.0,
            'commands_per_hour': 0.0
        }

        # Callbacks
        self.command_callbacks = []
        self.result_callbacks = []

        # Database for persistence
        self.db_connection = None
        self._init_database()

        # Start subsystems
        self.scheduler.register_callback(self._execute_scheduled_command)
        self.scheduler.start()

        # Start command processing
        self._start_command_processor()

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'max_concurrent_commands': 5,
            'max_history': 10000,
            'command_timeout': 300.0,
            'retry_attempts': 3,
            'database_path': 'commands.db',
            'enable_persistence': True,
            'enable_audit_log': True
        }

    def _init_database(self):
        """Initialize database for command persistence"""
        if not self.config['enable_persistence']:
            return

        try:
            self.db_connection = sqlite3.connect(
                self.config['database_path'],
                check_same_thread=False
            )

            # Create commands table
            cursor = self.db_connection.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS commands (
                    command_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    command_type TEXT,
                    command_name TEXT,
                    target_spacecraft TEXT,
                    parameters TEXT,
                    priority INTEGER,
                    status TEXT,
                    operator_id TEXT,
                    result TEXT,
                    execution_time REAL,
                    created_at REAL,
                    updated_at REAL
                )
            ''')

            self.db_connection.commit()

        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")
            self.db_connection = None

    def _start_command_processor(self):
        """Start command processing thread"""
        processor_thread = threading.Thread(
            target=self._command_processor_loop,
            name="CommandProcessor",
            daemon=True
        )
        processor_thread.start()

    def _command_processor_loop(self):
        """Main command processing loop"""
        while True:
            try:
                # Get command from queue
                priority, timestamp, command = self.command_queue.get(timeout=1.0)

                # Submit to thread pool for execution
                future = self.executor.submit(self._execute_command, command)

                # Store future for tracking
                command.status = CommandStatus.EXECUTING.value
                self.active_commands[command.command_id] = command

                self.command_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Command processor error: {e}")

    def submit_command(self, command: Command) -> bool:
        """Submit command for execution"""
        try:
            # Generate command ID if not provided
            if not command.command_id:
                command.command_id = str(uuid.uuid4())

            # Set timestamps
            command.timestamp = time.time()
            command.creation_time = command.timestamp

            # Validate command
            is_valid, validation_message = self.validator.validate_command(command)
            if not is_valid:
                self.logger.error(f"Command validation failed: {validation_message}")
                command.status = CommandStatus.FAILED.value
                command.error_message = validation_message
                self._store_command(command)
                return False

            # Check if scheduled execution
            if command.execution_time and command.execution_time > time.time():
                command.status = CommandStatus.QUEUED.value
                self.scheduler.schedule_command(command)
            else:
                # Queue for immediate execution
                command.status = CommandStatus.QUEUED.value
                priority_item = (-command.priority, command.timestamp, command)
                self.command_queue.put(priority_item)

            # Store command
            self._store_command(command)

            # Update statistics
            self.stats['total_commands'] += 1

            self.logger.info(f"Command submitted: {command.command_id}")
            return True

        except Exception as e:
            self.logger.error(f"Error submitting command: {e}")
            return False

    def _execute_command(self, command: Command):
        """Execute command with error handling and retries"""
        max_retries = min(command.max_retries, self.config['retry_attempts'])

        for attempt in range(max_retries + 1):
            try:
                command.execution_start_time = time.time()

                # Execute command on spacecraft
                result = self.connection_manager.send_command(
                    command.target_spacecraft, command
                )

                command.execution_end_time = time.time()
                command.result = asdict(result)

                if result.success:
                    command.status = CommandStatus.COMPLETED.value
                    self.stats['successful_commands'] += 1
                    break
                else:
                    command.retries = attempt
                    if attempt < max_retries:
                        self.logger.warning(f"Command {command.command_id} failed, retrying ({attempt + 1}/{max_retries})")
                        time.sleep(2 ** attempt)  # Exponential backoff
                    else:
                        command.status = CommandStatus.FAILED.value
                        command.error_message = result.error_message
                        self.stats['failed_commands'] += 1

            except TimeoutError:
                command.status = CommandStatus.TIMEOUT.value
                command.error_message = "Command execution timeout"
                self.stats['failed_commands'] += 1
                break

            except Exception as e:
                command.retries = attempt
                if attempt < max_retries:
                    self.logger.error(f"Command {command.command_id} execution error, retrying: {e}")
                    time.sleep(2 ** attempt)
                else:
                    command.status = CommandStatus.FAILED.value
                    command.error_message = str(e)
                    self.stats['failed_commands'] += 1
                    break

        # Clean up and notify
        self.active_commands.pop(command.command_id, None)
        self.command_history.append(command)
        self._store_command(command)

        # Trigger callbacks
        for callback in self.result_callbacks:
            try:
                callback(command, command.result)
            except Exception as e:
                self.logger.error(f"Result callback error: {e}")

        self.logger.info(f"Command {command.command_id} completed with status: {command.status}")

    def _execute_scheduled_command(self, command: Command):
        """Execute scheduled command"""
        # Queue for immediate execution
        priority_item = (-command.priority, command.timestamp, command)
        self.command_queue.put(priority_item)

    def _store_command(self, command: Command):
        """Store command in database"""
        if not self.db_connection:
            return

        try:
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO commands
                (command_id, timestamp, command_type, command_name, target_spacecraft,
                 parameters, priority, status, operator_id, result, execution_time,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                command.command_id, command.timestamp, command.command_type,
                command.command_name, command.target_spacecraft,
                json.dumps(command.parameters), command.priority, command.status,
                command.operator_id, json.dumps(command.result) if command.result else None,
                command.execution_end_time - command.execution_start_time if command.execution_start_time and command.execution_end_time else None,
                command.creation_time, time.time()
            ))
            self.db_connection.commit()

        except Exception as e:
            self.logger.error(f"Error storing command: {e}")

    def cancel_command(self, command_id: str) -> bool:
        """Cancel pending or queued command"""
        command = self.active_commands.get(command_id)
        if not command:
            return False

        if command.status in [CommandStatus.PENDING.value, CommandStatus.QUEUED.value]:
            command.status = CommandStatus.CANCELLED.value
            self.active_commands.pop(command_id, None)
            self.command_history.append(command)
            self._store_command(command)
            self.logger.info(f"Command cancelled: {command_id}")
            return True

        return False

    def get_command_status(self, command_id: str) -> Optional[Command]:
        """Get command status"""
        # Check active commands
        if command_id in self.active_commands:
            return self.active_commands[command_id]

        # Check history
        for command in reversed(self.command_history):
            if command.command_id == command_id:
                return command

        return None

    def register_spacecraft(self, spacecraft_id: str, connection_info: Dict[str, Any]):
        """Register spacecraft with command interface"""
        self.connection_manager.register_spacecraft(spacecraft_id, connection_info)

    def get_active_commands(self) -> List[Command]:
        """Get all active commands"""
        return list(self.active_commands.values())

    def get_command_history(self, limit: int = 100) -> List[Command]:
        """Get command history"""
        return list(self.command_history)[-limit:]

    def get_statistics(self) -> Dict[str, Any]:
        """Get command interface statistics"""
        total_time = sum(
            (cmd.execution_end_time or 0) - (cmd.execution_start_time or 0)
            for cmd in self.command_history
            if cmd.execution_start_time and cmd.execution_end_time
        )

        executed_commands = sum(
            1 for cmd in self.command_history
            if cmd.status == CommandStatus.COMPLETED.value
        )

        self.stats['average_execution_time'] = (
            total_time / executed_commands if executed_commands > 0 else 0.0
        )

        return self.stats.copy()

    def register_callback(self, callback: Callable[[Command], None]):
        """Register command callback"""
        self.command_callbacks.append(callback)

    def register_result_callback(self, callback: Callable[[Command, Optional[Dict[str, Any]]], None]):
        """Register result callback"""
        self.result_callbacks.append(callback)

    def shutdown(self):
        """Shutdown command interface"""
        self.logger.info("Shutting down command interface")

        # Stop scheduler
        self.scheduler.stop()

        # Shutdown thread pool
        self.executor.shutdown(wait=True)

        # Close database
        if self.db_connection:
            self.db_connection.close()


# Example usage and testing functions
def create_sample_commands() -> List[Command]:
    """Create sample commands for testing"""
    commands = []

    # Navigation command
    nav_command = Command(
        command_id="NAV001",
        timestamp=time.time(),
        command_type=CommandType.NAVIGATION.value,
        command_name="set_target_position",
        target_spacecraft="SC001",
        parameters={
            "x": 100.0,
            "y": 50.0,
            "
