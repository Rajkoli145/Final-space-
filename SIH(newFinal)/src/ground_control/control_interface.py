"""
NEW PHASE 3 - Ground Control Interface System
Real-time mission monitoring and spacecraft command interface for production deployment.

This module provides a comprehensive ground control interface for managing spacecraft
docking missions with real-time telemetry, command execution, and mission visualization.
"""

import asyncio
import json
import logging
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
import websockets
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import plotly.graph_objects as go
import plotly.utils
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import redis
import queue


class MissionState(Enum):
    """Mission state enumeration"""
    IDLE = "idle"
    LAUNCH = "launch"
    ORBIT_INSERTION = "orbit_insertion"
    APPROACH = "approach"
    PROXIMITY = "proximity"
    DOCKING = "docking"
    DOCKED = "docked"
    UNDOCKING = "undocking"
    DEPARTURE = "departure"
    EMERGENCY = "emergency"
    SAFE_MODE = "safe_mode"


class AlertLevel(Enum):
    """Alert level enumeration"""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class CommandType(Enum):
    """Command type enumeration"""
    NAVIGATION = "navigation"
    ATTITUDE = "attitude"
    THRUSTER = "thruster"
    SENSOR = "sensor"
    MISSION = "mission"
    EMERGENCY = "emergency"
    SYSTEM = "system"


@dataclass
class TelemetryPacket:
    """Telemetry data packet structure"""
    timestamp: float
    spacecraft_id: str
    mission_state: str
    position: List[float]  # [x, y, z] in meters
    velocity: List[float]  # [vx, vy, vz] in m/s
    attitude: List[float]  # [roll, pitch, yaw] in radians
    angular_velocity: List[float]  # [wx, wy, wz] in rad/s
    fuel_level: float  # Percentage
    power_level: float  # Percentage
    temperature: float  # Celsius
    system_health: Dict[str, float]  # Component health scores
    sensor_data: Dict[str, Any]
    alerts: List[Dict[str, Any]]
    performance_metrics: Dict[str, float]


@dataclass
class CommandPacket:
    """Command data packet structure"""
    command_id: str
    timestamp: float
    command_type: str
    target_spacecraft: str
    parameters: Dict[str, Any]
    priority: int  # 1-10, 10 being highest
    execution_time: Optional[float] = None
    timeout: float = 30.0
    requires_confirmation: bool = True


@dataclass
class MissionPlan:
    """Mission plan data structure"""
    mission_id: str
    spacecraft_id: str
    launch_time: float
    phases: List[Dict[str, Any]]
    constraints: Dict[str, Any]
    success_criteria: Dict[str, Any]
    contingency_plans: List[Dict[str, Any]]


class TelemetryProcessor:
    """Real-time telemetry processing and analysis system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.data_buffer = queue.Queue(maxsize=10000)
        self.processed_data = {}
        self.analysis_callbacks = []
        self.alert_thresholds = self._load_alert_thresholds()

        # Start processing thread
        self.processing_thread = threading.Thread(target=self._process_telemetry, daemon=True)
        self.processing_thread.start()

    def _load_alert_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Load alert thresholds for telemetry parameters"""
        return {
            'position': {'warning': 1000.0, 'critical': 500.0},  # Distance from target
            'velocity': {'warning': 5.0, 'critical': 10.0},  # Relative velocity
            'fuel_level': {'warning': 20.0, 'critical': 10.0},  # Percentage
            'power_level': {'warning': 30.0, 'critical': 15.0},  # Percentage
            'temperature': {'warning': 70.0, 'critical': 85.0},  # Celsius
            'system_health': {'warning': 0.8, 'critical': 0.6}  # Health score
        }

    def add_telemetry_packet(self, packet: TelemetryPacket):
        """Add telemetry packet for processing"""
        try:
            self.data_buffer.put(packet, block=False)
        except queue.Full:
            self.logger.warning("Telemetry buffer full, dropping packet")

    def _process_telemetry(self):
        """Main telemetry processing loop"""
        while True:
            try:
                packet = self.data_buffer.get(timeout=1.0)
                self._analyze_packet(packet)
                self._update_processed_data(packet)
                self._trigger_callbacks(packet)
                self.data_buffer.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error processing telemetry: {e}")

    def _analyze_packet(self, packet: TelemetryPacket):
        """Analyze telemetry packet for anomalies"""
        alerts = []

        # Check position distance
        distance = np.linalg.norm(packet.position)
        if distance > self.alert_thresholds['position']['critical']:
            alerts.append({
                'level': AlertLevel.CRITICAL.value,
                'message': f'Critical distance from target: {distance:.1f}m',
                'parameter': 'position',
                'value': distance
            })
        elif distance > self.alert_thresholds['position']['warning']:
            alerts.append({
                'level': AlertLevel.WARNING.value,
                'message': f'High distance from target: {distance:.1f}m',
                'parameter': 'position',
                'value': distance
            })

        # Check velocity
        velocity_magnitude = np.linalg.norm(packet.velocity)
        if velocity_magnitude > self.alert_thresholds['velocity']['critical']:
            alerts.append({
                'level': AlertLevel.CRITICAL.value,
                'message': f'Critical relative velocity: {velocity_magnitude:.2f}m/s',
                'parameter': 'velocity',
                'value': velocity_magnitude
            })

        # Check fuel level
        if packet.fuel_level < self.alert_thresholds['fuel_level']['critical']:
            alerts.append({
                'level': AlertLevel.CRITICAL.value,
                'message': f'Critical fuel level: {packet.fuel_level:.1f}%',
                'parameter': 'fuel_level',
                'value': packet.fuel_level
            })

        # Check power level
        if packet.power_level < self.alert_thresholds['power_level']['critical']:
            alerts.append({
                'level': AlertLevel.CRITICAL.value,
                'message': f'Critical power level: {packet.power_level:.1f}%',
                'parameter': 'power_level',
                'value': packet.power_level
            })

        # Update packet alerts
        packet.alerts.extend(alerts)

    def _update_processed_data(self, packet: TelemetryPacket):
        """Update processed data cache"""
        self.processed_data[packet.spacecraft_id] = packet

    def _trigger_callbacks(self, packet: TelemetryPacket):
        """Trigger analysis callbacks"""
        for callback in self.analysis_callbacks:
            try:
                callback(packet)
            except Exception as e:
                self.logger.error(f"Error in telemetry callback: {e}")

    def register_callback(self, callback: Callable[[TelemetryPacket], None]):
        """Register telemetry analysis callback"""
        self.analysis_callbacks.append(callback)

    def get_latest_telemetry(self, spacecraft_id: str) -> Optional[TelemetryPacket]:
        """Get latest telemetry for spacecraft"""
        return self.processed_data.get(spacecraft_id)

    def get_telemetry_history(self, spacecraft_id: str, duration: float = 3600) -> List[TelemetryPacket]:
        """Get telemetry history for specified duration"""
        # In production, this would query from database
        # For now, return mock data
        return []


class CommandProcessor:
    """Spacecraft command processing and execution system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.command_queue = queue.PriorityQueue()
        self.command_history = []
        self.execution_callbacks = []
        self.spacecraft_connections = {}

        # Start command processing thread
        self.processing_thread = threading.Thread(target=self._process_commands, daemon=True)
        self.processing_thread.start()

    def submit_command(self, command: CommandPacket) -> bool:
        """Submit command for execution"""
        try:
            # Priority queue uses tuples: (priority, timestamp, command)
            priority_item = (-command.priority, time.time(), command)
            self.command_queue.put(priority_item, block=False)

            self.logger.info(f"Command queued: {command.command_id}")
            return True
        except queue.Full:
            self.logger.error("Command queue full")
            return False

    def _process_commands(self):
        """Main command processing loop"""
        while True:
            try:
                priority, timestamp, command = self.command_queue.get(timeout=1.0)
                self._execute_command(command)
                self.command_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error processing command: {e}")

    def _execute_command(self, command: CommandPacket):
        """Execute spacecraft command"""
        try:
            self.logger.info(f"Executing command: {command.command_id}")

            # Validate command
            if not self._validate_command(command):
                self.logger.error(f"Command validation failed: {command.command_id}")
                return

            # Execute command based on type
            result = self._dispatch_command(command)

            # Record command execution
            execution_record = {
                'command_id': command.command_id,
                'timestamp': time.time(),
                'result': result,
                'success': result.get('success', False)
            }
            self.command_history.append(execution_record)

            # Trigger callbacks
            for callback in self.execution_callbacks:
                callback(command, result)

        except Exception as e:
            self.logger.error(f"Error executing command {command.command_id}: {e}")

    def _validate_command(self, command: CommandPacket) -> bool:
        """Validate command before execution"""
        # Check if spacecraft is connected
        if command.target_spacecraft not in self.spacecraft_connections:
            self.logger.error(f"Spacecraft not connected: {command.target_spacecraft}")
            return False

        # Check command parameters
        if not command.parameters:
            self.logger.error(f"Missing command parameters: {command.command_id}")
            return False

        # Check if command type is supported
        valid_types = [ct.value for ct in CommandType]
        if command.command_type not in valid_types:
            self.logger.error(f"Invalid command type: {command.command_type}")
            return False

        return True

    def _dispatch_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Dispatch command to appropriate handler"""
        handlers = {
            CommandType.NAVIGATION.value: self._handle_navigation_command,
            CommandType.ATTITUDE.value: self._handle_attitude_command,
            CommandType.THRUSTER.value: self._handle_thruster_command,
            CommandType.SENSOR.value: self._handle_sensor_command,
            CommandType.MISSION.value: self._handle_mission_command,
            CommandType.EMERGENCY.value: self._handle_emergency_command,
            CommandType.SYSTEM.value: self._handle_system_command
        }

        handler = handlers.get(command.command_type)
        if handler:
            return handler(command)
        else:
            return {'success': False, 'error': 'Unknown command type'}

    def _handle_navigation_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle navigation command"""
        # Mock implementation - in production would send to spacecraft
        self.logger.info(f"Navigation command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_attitude_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle attitude command"""
        self.logger.info(f"Attitude command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_thruster_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle thruster command"""
        self.logger.info(f"Thruster command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_sensor_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle sensor command"""
        self.logger.info(f"Sensor command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_mission_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle mission command"""
        self.logger.info(f"Mission command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_emergency_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle emergency command"""
        self.logger.critical(f"Emergency command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def _handle_system_command(self, command: CommandPacket) -> Dict[str, Any]:
        """Handle system command"""
        self.logger.info(f"System command: {command.parameters}")
        return {'success': True, 'execution_time': time.time()}

    def register_spacecraft(self, spacecraft_id: str, connection_info: Dict[str, Any]):
        """Register spacecraft connection"""
        self.spacecraft_connections[spacecraft_id] = connection_info
        self.logger.info(f"Spacecraft registered: {spacecraft_id}")

    def register_callback(self, callback: Callable[[CommandPacket, Dict[str, Any]], None]):
        """Register command execution callback"""
        self.execution_callbacks.append(callback)


class MissionVisualizer:
    """3D mission visualization system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.visualization_data = {}

    def create_3d_trajectory_plot(self, telemetry_data: List[TelemetryPacket]) -> str:
        """Create 3D trajectory visualization"""
        if not telemetry_data:
            return self._empty_plot()

        # Extract position data
        x_coords = [packet.position[0] for packet in telemetry_data]
        y_coords = [packet.position[1] for packet in telemetry_data]
        z_coords = [packet.position[2] for packet in telemetry_data]

        # Create 3D scatter plot
        fig = go.Figure(data=go.Scatter3d(
            x=x_coords,
            y=y_coords,
            z=z_coords,
            mode='markers+lines',
            marker=dict(
                size=5,
                color=range(len(telemetry_data)),
                colorscale='Viridis',
                opacity=0.8
            ),
            line=dict(color='blue', width=2),
            name='Spacecraft Trajectory'
        ))

        # Add target position (origin for docking)
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode='markers',
            marker=dict(size=15, color='red', symbol='diamond'),
            name='Target'
        ))

        fig.update_layout(
            title='3D Spacecraft Trajectory',
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='cube'
            ),
            width=800,
            height=600
        )

        return plotly.utils.PlotlyJSONEncoder().encode(fig)

    def create_system_health_plot(self, telemetry_packet: TelemetryPacket) -> str:
        """Create system health visualization"""
        if not telemetry_packet.system_health:
            return self._empty_plot()

        components = list(telemetry_packet.system_health.keys())
        health_scores = list(telemetry_packet.system_health.values())

        # Color coding based on health score
        colors = ['red' if score < 0.6 else 'orange' if score < 0.8 else 'green'
                 for score in health_scores]

        fig = go.Figure(data=go.Bar(
            x=components,
            y=health_scores,
            marker_color=colors,
            name='System Health'
        ))

        fig.update_layout(
            title='System Health Status',
            xaxis_title='Components',
            yaxis_title='Health Score',
            yaxis=dict(range=[0, 1]),
            width=600,
            height=400
        )

        return plotly.utils.PlotlyJSONEncoder().encode(fig)

    def create_mission_timeline(self, mission_plan: MissionPlan) -> str:
        """Create mission timeline visualization"""
        phases = mission_plan.phases

        # Extract phase data
        phase_names = [phase['name'] for phase in phases]
        start_times = [phase['start_time'] for phase in phases]
        durations = [phase['duration'] for phase in phases]

        fig = go.Figure(data=go.Bar(
            x=durations,
            y=phase_names,
            orientation='h',
            marker_color='lightblue'
        ))

        fig.update_layout(
            title=f'Mission Timeline - {mission_plan.mission_id}',
            xaxis_title='Time (seconds)',
            yaxis_title='Mission Phases',
            width=800,
            height=500
        )

        return plotly.utils.PlotlyJSONEncoder().encode(fig)

    def _empty_plot(self) -> str:
        """Return empty plot JSON"""
        fig = go.Figure()
        fig.update_layout(title='No Data Available')
        return plotly.utils.PlotlyJSONEncoder().encode(fig)


class GroundControlInterface:
    """Main ground control interface system"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or self._default_config()

        # Initialize subsystems
        self.telemetry_processor = TelemetryProcessor()
        self.command_processor = CommandProcessor()
        self.mission_visualizer = MissionVisualizer()

        # Mission state
        self.active_missions = {}
        self.spacecraft_registry = {}

        # Web interface
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'spacecraft_docking_ground_control'
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")

        # Database connection
        self.db_connection = None
        self._init_database()

        # Setup routes and event handlers
        self._setup_routes()
        self._setup_socketio_handlers()

        # Start background tasks
        self._start_background_tasks()

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'web_port': 8080,
            'websocket_port': 8081,
            'database_path': 'mission_data.db',
            'log_level': 'INFO',
            'max_telemetry_history': 10000,
            'command_timeout': 30.0
        }

    def _init_database(self):
        """Initialize database connection"""
        try:
            self.db_connection = sqlite3.connect(
                self.config['database_path'],
                check_same_thread=False
            )
            self._create_database_tables()
        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")

    def _create_database_tables(self):
        """Create database tables"""
        cursor = self.db_connection.cursor()

        # Telemetry table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                spacecraft_id TEXT,
                mission_state TEXT,
                position_x REAL, position_y REAL, position_z REAL,
                velocity_x REAL, velocity_y REAL, velocity_z REAL,
                fuel_level REAL,
                power_level REAL,
                temperature REAL
            )
        ''')

        # Command table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command_id TEXT,
                timestamp REAL,
                command_type TEXT,
                target_spacecraft TEXT,
                parameters TEXT,
                execution_result TEXT
            )
        ''')

        self.db_connection.commit()

    def _setup_routes(self):
        """Setup Flask routes"""

        @self.app.route('/')
        def dashboard():
            return render_template('dashboard.html')

        @self.app.route('/api/telemetry/<spacecraft_id>')
        def get_telemetry(spacecraft_id):
            telemetry = self.telemetry_processor.get_latest_telemetry(spacecraft_id)
            if telemetry:
                return jsonify(asdict(telemetry))
            return jsonify({'error': 'No telemetry available'}), 404

        @self.app.route('/api/command', methods=['POST'])
        def submit_command():
            try:
                command_data = request.json
                command = CommandPacket(**command_data)
                success = self.command_processor.submit_command(command)
                return jsonify({'success': success})
            except Exception as e:
                return jsonify({'error': str(e)}), 400

        @self.app.route('/api/missions')
        def get_missions():
            return jsonify(list(self.active_missions.keys()))

        @self.app.route('/api/spacecraft')
        def get_spacecraft():
            return jsonify(list(self.spacecraft_registry.keys()))

    def _setup_socketio_handlers(self):
        """Setup SocketIO event handlers"""

        @self.socketio.on('connect')
        def handle_connect():
            self.logger.info('Client connected')
            emit('status', {'message': 'Connected to Ground Control'})

        @self.socketio.on('disconnect')
        def handle_disconnect():
            self.logger.info('Client disconnected')

        @self.socketio.on('request_telemetry')
        def handle_telemetry_request(data):
            spacecraft_id = data.get('spacecraft_id')
            telemetry = self.telemetry_processor.get_latest_telemetry(spacecraft_id)
            if telemetry:
                emit('telemetry_update', asdict(telemetry))

    def _start_background_tasks(self):
        """Start background tasks"""
        # Register telemetry callback for real-time updates
        self.telemetry_processor.register_callback(self._broadcast_telemetry)

        # Register command callback for status updates
        self.command_processor.register_callback(self._broadcast_command_result)

    def _broadcast_telemetry(self, packet: TelemetryPacket):
        """Broadcast telemetry to all connected clients"""
        self.socketio.emit('telemetry_update', asdict(packet))

        # Store in database
        self._store_telemetry(packet)

    def _broadcast_command_result(self, command: CommandPacket, result: Dict[str, Any]):
        """Broadcast command result to clients"""
        self.socketio.emit('command_result', {
            'command_id': command.command_id,
            'result': result
        })

        # Store in database
        self._store_command(command, result)

    def _store_telemetry(self, packet: TelemetryPacket):
        """Store telemetry in database"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT INTO telemetry
                (timestamp, spacecraft_id, mission_state,
                 position_x, position_y, position_z,
                 velocity_x, velocity_y, velocity_z,
                 fuel_level, power_level, temperature)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                packet.timestamp, packet.spacecraft_id, packet.mission_state,
                packet.position[0], packet.position[1], packet.position[2],
                packet.velocity[0], packet.velocity[1], packet.velocity[2],
                packet.fuel_level, packet.power_level, packet.temperature
            ))
            self.db_connection.commit()
        except Exception as e:
            self.logger.error(f"Error storing telemetry: {e}")

    def _store_command(self, command: CommandPacket, result: Dict[str, Any]):
        """Store command in database"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT INTO commands
                (command_id, timestamp, command_type, target_spacecraft,
                 parameters, execution_result)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                command.command_id, command.timestamp, command.command_type,
                command.target_spacecraft, json.dumps(command.parameters),
                json.dumps(result)
            ))
            self.db_connection.commit()
        except Exception as e:
            self.logger.error(f"Error storing command: {e}")

    def register_spacecraft(self, spacecraft_id: str, connection_info: Dict[str, Any]):
        """Register spacecraft with ground control"""
        self.spacecraft_registry[spacecraft_id] = {
            'connection_info': connection_info,
            'registration_time': time.time(),
            'last_contact': time.time()
        }
        self.command_processor.register_spacecraft(spacecraft_id, connection_info)
        self.logger.info(f"Spacecraft registered: {spacecraft_id}")

    def start_mission(self, mission_plan: MissionPlan):
        """Start a new mission"""
        self.active_missions[mission_plan.mission_id] = {
            'plan': mission_plan,
            'start_time': time.time(),
            'status': 'active',
            'current_phase': 0
        }
        self.logger.info(f"Mission started: {mission_plan.mission_id}")

    def run(self):
        """Start the ground control interface"""
        self.logger.info("Starting Ground Control Interface")
        self.socketio.run(
            self.app,
            host='0.0.0.0',
            port=self.config['web_port'],
            debug=False
        )


# Example usage and testing functions
def create_sample_telemetry() -> TelemetryPacket:
    """Create sample telemetry packet for testing"""
    return TelemetryPacket(
        timestamp=time.time(),
        spacecraft_id="SC001",
        mission_state=MissionState.APPROACH.value,
        position=[100.0, 50.0, 25.0],
        velocity=[0.5, 0.2, 0.1],
        attitude=[0.1, 0.05, 0.02],
        angular_velocity=[0.01, 0.005, 0.001],
        fuel_level=75.5,
        power_level=85.2,
        temperature=22.5,
        system_health={
            'guidance': 0.95,
            'navigation': 0.98,
            'propulsion': 0.92,
            'power': 0.88,
            'communication': 0.97
        },
        sensor_data={
            'camera_status': 'operational',
            'lidar_range': 150.0,
            'imu_status': 'nominal'
        },
        alerts=[],
        performance_metrics={
            'accuracy': 0.95,
            'efficiency': 0.88,
            'reliability': 0.97
        }
    )


def create_sample_command() -> CommandPacket:
    """Create sample command packet for testing"""
    return CommandPacket(
        command_id="CMD001",
        timestamp=time.time(),
        command_type=CommandType.NAVIGATION.value,
        target_spacecraft="SC001",
        parameters={
            'target_position': [0.0, 0.0, 0.0],
            'approach_velocity': 0.1,
            'safety_margin': 5.0
        },
        priority=5
    )


def main():
    """Main function for testing"""
    logging.basicConfig(level=logging.INFO)

    # Create ground control interface
    ground_control = GroundControlInterface()

    # Register sample spacecraft
    ground_control.register_spacecraft("SC001", {
        'ip_address': '192.168.1.100',
        'port': 8888,
        'protocol': 'UDP'
    })

    # Create sample mission plan
    mission_plan = MissionPlan(
        mission_id="DOCK001",
        spacecraft_id="SC001",
        launch_time=time.time(),
        phases=[
            {'name': 'Launch', 'start_time': 0, 'duration': 300},
            {'name': 'Orbit Insertion', 'start_time': 300, 'duration': 600},
            {'name': 'Approach', 'start_time': 900, 'duration': 1800},
            {'name': 'Docking', 'start_time': 2700, 'duration': 300}
        ],
        constraints={'max_velocity': 1.0, 'min_fuel': 10.0},
        success_criteria={'docking_accuracy': 0.1, 'fuel_remaining': 15.0},
        contingency_plans=[]
    )

    # Start mission
    ground_control.start_mission(mission_plan)

    # Generate sample telemetry in background thread
    def telemetry_generator():
        while True:
            sample_telemetry = create_sample_telemetry()
            ground_control.telemetry_processor.add_telemetry_packet(sample_telemetry)
            time.sleep(1)

    telemetry_thread = threading.Thread(target=telemetry_generator, daemon=True)
    telemetry_thread.start()

    # Start ground control interface
