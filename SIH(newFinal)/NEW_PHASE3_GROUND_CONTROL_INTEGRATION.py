"""
NEW PHASE 3 - Integrated Ground Control System
Complete integration of all ground control components for spacecraft docking missions.

This module integrates the telemetry processor, command interface, mission visualizer,
alert system, and analytics engine into a unified ground control system for
production-ready spacecraft docking operations.
"""

import asyncio
import json
import logging
import time
import threading
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
import queue
import sqlite3
from concurrent.futures import ThreadPoolExecutor
import websockets
import ssl
from pathlib import Path

# Import Phase 3 ground control components
from src.ground_control.control_interface import GroundControlInterface, TelemetryPacket, CommandPacket
from src.ground_control.telemetry_processor import AdvancedTelemetryProcessor, TelemetryAlert
from src.ground_control.command_interface import CommandInterface, Command, CommandResult
from src.ground_control.mission_visualizer import Advanced3DVisualizer, SystemHealthVisualizer
from src.ground_control.alert_system import GroundControlAlertSystem, Alert
from src.ground_control.analytics_engine import StatisticalAnalyzer, InsightGenerator, ReportGenerator


class SystemStatus(Enum):
    """Ground control system status"""
    INITIALIZING = "initializing"
    OPERATIONAL = "operational"
    DEGRADED = "degraded"
    MAINTENANCE = "maintenance"
    EMERGENCY = "emergency"
    SHUTDOWN = "shutdown"


class MissionPhase(Enum):
    """Mission phase enumeration"""
    PRE_LAUNCH = "pre_launch"
    LAUNCH = "launch"
    ORBIT_INSERTION = "orbit_insertion"
    CRUISE = "cruise"
    APPROACH = "approach"
    PROXIMITY_OPERATIONS = "proximity_operations"
    DOCKING = "docking"
    DOCKED = "docked"
    UNDOCKING = "undocking"
    DEPARTURE = "departure"
    MISSION_COMPLETE = "mission_complete"


@dataclass
class GroundControlConfig:
    """Ground control system configuration"""
    # System configuration
    system_name: str = "Spacecraft Ground Control System"
    version: str = "3.0.0"
    environment: str = "production"

    # Network configuration
    web_port: int = 8080
    websocket_port: int = 8081
    api_port: int = 8082

    # Database configuration
    database_path: str = "ground_control.db"
    backup_interval: int = 3600  # seconds

    # Processing configuration
    max_concurrent_operations: int = 50
    telemetry_buffer_size: int = 100000
    command_timeout: float = 300.0
    alert_retention_days: int = 30

    # Visualization configuration
    visualization_update_rate: float = 1.0  # Hz
    max_trajectory_points: int = 10000

    # Analytics configuration
    analytics_interval: float = 60.0  # seconds
    prediction_horizon: int = 300  # seconds

    # Security configuration
    enable_authentication: bool = True
    session_timeout: int = 3600
    max_login_attempts: int = 5

    # Notification configuration
    enable_email_alerts: bool = True
    enable_sms_alerts: bool = True
    alert_escalation_timeout: int = 900  # seconds

    # Logging configuration
    log_level: str = "INFO"
    log_rotation_size: str = "100MB"
    log_retention_days: int = 30


@dataclass
class SystemMetrics:
    """System performance metrics"""
    timestamp: float
    cpu_usage: float
    memory_usage: float
    disk_usage: float
    network_throughput: float
    active_connections: int
    processed_telemetry_packets: int
    executed_commands: int
    active_alerts: int
    system_uptime: float


@dataclass
class MissionStatus:
    """Current mission status"""
    mission_id: str
    spacecraft_id: str
    current_phase: str
    phase_start_time: float
    elapsed_time: float
    next_phase: Optional[str]
    estimated_phase_duration: float
    completion_percentage: float
    key_objectives: List[str]
    current_objective: Optional[str]
    success_criteria: Dict[str, Any]
    risk_level: str = "low"


class IntegratedGroundControlSystem:
    """Main integrated ground control system"""

    def __init__(self, config: GroundControlConfig = None):
        self.config = config or GroundControlConfig()
        self.logger = self._setup_logging()

        # System state
        self.status = SystemStatus.INITIALIZING
        self.start_time = time.time()
        self.system_id = str(uuid.uuid4())

        # Initialize subsystems
        self.telemetry_processor = None
        self.command_interface = None
        self.visualizer_3d = None
        self.health_visualizer = None
        self.alert_system = None
        self.analytics_analyzer = None
        self.insight_generator = None
        self.report_generator = None

        # Data stores
        self.active_spacecraft = {}  # spacecraft_id -> spacecraft_info
        self.active_missions = {}   # mission_id -> mission_status
        self.system_metrics_history = deque(maxlen=1000)

        # Thread pool for concurrent operations
        self.executor = ThreadPoolExecutor(max_workers=self.config.max_concurrent_operations)

        # Event queues for inter-component communication
        self.telemetry_queue = queue.Queue(maxsize=10000)
        self.command_queue = queue.Queue(maxsize=1000)
        self.alert_queue = queue.Queue(maxsize=1000)
        self.visualization_queue = queue.Queue(maxsize=100)

        # WebSocket connections
        self.websocket_connections = set()

        # Database connection
        self.db_connection = None

        # Callbacks
        self.status_callbacks = []
        self.mission_callbacks = []

        # Initialize system
        self._initialize_system()

    def _setup_logging(self) -> logging.Logger:
        """Setup system logging"""
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('ground_control.log')
            ]
        )

        logger = logging.getLogger(self.__class__.__name__)
        logger.info(f"Ground Control System v{self.config.version} initializing...")
        return logger

    def _initialize_system(self):
        """Initialize all subsystems"""
        try:
            self.logger.info("Initializing ground control subsystems...")

            # Initialize database
            self._initialize_database()

            # Initialize telemetry processor
            self.telemetry_processor = AdvancedTelemetryProcessor({
                'buffer_size': self.config.telemetry_buffer_size,
                'retention_hours': 24,
                'processing_threads': 4,
                'enable_prediction': True
            })

            # Initialize command interface
            self.command_interface = CommandInterface({
                'max_concurrent_commands': 10,
                'command_timeout': self.config.command_timeout,
                'database_path': 'commands.db'
            })

            # Initialize visualizers
            self.visualizer_3d = Advanced3DVisualizer()
            self.health_visualizer = SystemHealthVisualizer()

            # Initialize alert system
            self.alert_system = GroundControlAlertSystem({
                'max_history': 50000,
                'correlation_window': 300,
                'database_path': 'alerts.db'
            })

            # Initialize analytics components
            self.analytics_analyzer = StatisticalAnalyzer()
            self.insight_generator = InsightGenerator()
            self.report_generator = ReportGenerator()

            # Setup inter-component communication
            self._setup_component_integration()

            # Start background services
            self._start_background_services()

            self.status = SystemStatus.OPERATIONAL
            self.logger.info("Ground control system initialization complete")

        except Exception as e:
            self.logger.error(f"System initialization failed: {e}")
            self.status = SystemStatus.DEGRADED
            raise

    def _initialize_database(self):
        """Initialize system database"""
        try:
            self.db_connection = sqlite3.connect(
                self.config.database_path,
                check_same_thread=False
            )

            cursor = self.db_connection.cursor()

            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_status (
                    timestamp REAL PRIMARY KEY,
                    status TEXT,
                    cpu_usage REAL,
                    memory_usage REAL,
                    active_connections INTEGER,
                    processed_packets INTEGER
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    spacecraft_id TEXT,
                    start_time REAL,
                    current_phase TEXT,
                    status TEXT,
                    completion_percentage REAL,
                    created_at REAL,
                    updated_at REAL
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS spacecraft (
                    spacecraft_id TEXT PRIMARY KEY,
                    name TEXT,
                    type TEXT,
                    capabilities TEXT,
                    connection_info TEXT,
                    last_contact REAL,
                    status TEXT,
                    registered_at REAL
                )
            ''')

            self.db_connection.commit()
            self.logger.info("Database initialized successfully")

        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")
            raise

    def _setup_component_integration(self):
        """Setup integration between components"""
        # Telemetry to alert system
        self.telemetry_processor.register_callback(self._handle_telemetry_alert)

        # Command results to logging
        self.command_interface.register_result_callback(self._handle_command_result)

        # Alert system to notifications
        self.alert_system.register_callback(self._handle_system_alert)

        self.logger.info("Component integration setup complete")

    def _start_background_services(self):
        """Start background monitoring and processing services"""
        # System metrics collection
        metrics_thread = threading.Thread(
            target=self._system_metrics_loop,
            name="SystemMetrics",
            daemon=True
        )
        metrics_thread.start()

        # Analytics processing
        analytics_thread = threading.Thread(
            target=self._analytics_loop,
            name="Analytics",
            daemon=True
        )
        analytics_thread.start()

        # Visualization updates
        visualization_thread = threading.Thread(
            target=self._visualization_loop,
            name="Visualization",
            daemon=True
        )
        visualization_thread.start()

        # WebSocket server
        websocket_thread = threading.Thread(
            target=self._start_websocket_server,
            name="WebSocket",
            daemon=True
        )
        websocket_thread.start()

        self.logger.info("Background services started")

    def _system_metrics_loop(self):
        """System metrics collection loop"""
        import psutil

        while self.status != SystemStatus.SHUTDOWN:
            try:
                # Collect system metrics
                metrics = SystemMetrics(
                    timestamp=time.time(),
                    cpu_usage=psutil.cpu_percent(),
                    memory_usage=psutil.virtual_memory().percent,
                    disk_usage=psutil.disk_usage('/').percent,
                    network_throughput=sum([
                        psutil.net_io_counters().bytes_sent,
                        psutil.net_io_counters().bytes_recv
                    ]),
                    active_connections=len(self.websocket_connections),
                    processed_telemetry_packets=self.telemetry_processor.processing_stats.get('packets_processed', 0),
                    executed_commands=len(self.command_interface.get_command_history(100)),
                    active_alerts=len(self.alert_system.active_alerts),
                    system_uptime=time.time() - self.start_time
                )

                self.system_metrics_history.append(metrics)

                # Store in database
                self._store_system_metrics(metrics)

                # Check system health
                self._check_system_health(metrics)

                time.sleep(30)  # Collect every 30 seconds

            except Exception as e:
                self.logger.error(f"System metrics collection error: {e}")
                time.sleep(60)

    def _analytics_loop(self):
        """Analytics processing loop"""
        while self.status != SystemStatus.SHUTDOWN:
            try:
                # Process analytics for each active spacecraft
                for spacecraft_id in self.active_spacecraft:
                    self._process_spacecraft_analytics(spacecraft_id)

                time.sleep(self.config.analytics_interval)

            except Exception as e:
                self.logger.error(f"Analytics processing error: {e}")
                time.sleep(self.config.analytics_interval)

    def _visualization_loop(self):
        """Visualization update loop"""
        while self.status != SystemStatus.SHUTDOWN:
            try:
                # Update visualizations for active missions
                for mission_id, mission_status in self.active_missions.items():
                    self._update_mission_visualization(mission_id, mission_status)

                time.sleep(1.0 / self.config.visualization_update_rate)

            except Exception as e:
                self.logger.error(f"Visualization update error: {e}")
                time.sleep(1.0)

    async def _start_websocket_server(self):
        """Start WebSocket server for real-time updates"""
        try:
            async def handle_websocket(websocket, path):
                self.websocket_connections.add(websocket)
                self.logger.info(f"WebSocket client connected: {websocket.remote_address}")

                try:
                    # Send initial system status
                    await websocket.send(json.dumps({
                        'type': 'system_status',
                        'data': {
                            'status': self.status.value,
                            'uptime': time.time() - self.start_time,
                            'active_missions': len(self.active_missions),
                            'active_spacecraft': len(self.active_spacecraft)
                        }
                    }))

                    # Keep connection alive
                    async for message in websocket:
                        await self._handle_websocket_message(websocket, message)

                except websockets.exceptions.ConnectionClosed:
                    pass
                finally:
                    self.websocket_connections.discard(websocket)
                    self.logger.info("WebSocket client disconnected")

            start_server = websockets.serve(
                handle_websocket,
                "0.0.0.0",
                self.config.websocket_port
            )

            asyncio.get_event_loop().run_until_complete(start_server)
            asyncio.get_event_loop().run_forever()

        except Exception as e:
            self.logger.error(f"WebSocket server error: {e}")

    async def _handle_websocket_message(self, websocket, message):
        """Handle incoming WebSocket message"""
        try:
            data = json.loads(message)
            message_type = data.get('type')

            if message_type == 'get_telemetry':
                spacecraft_id = data.get('spacecraft_id')
                if spacecraft_id in self.active_spacecraft:
                    telemetry = self.telemetry_processor.get_latest_telemetry(spacecraft_id)
                    if telemetry:
                        await websocket.send(json.dumps({
                            'type': 'telemetry_data',
                            'spacecraft_id': spacecraft_id,
                            'data': asdict(telemetry)
                        }))

            elif message_type == 'execute_command':
                command_data = data.get('command')
                result = await self._execute_command_async(command_data)
                await websocket.send(json.dumps({
                    'type': 'command_result',
                    'result': result
                }))

        except Exception as e:
            self.logger.error(f"WebSocket message handling error: {e}")

    # Public API methods

    def register_spacecraft(self, spacecraft_id: str, spacecraft_info: Dict[str, Any]):
        """Register a spacecraft with the ground control system"""
        try:
            self.active_spacecraft[spacecraft_id] = {
                'info': spacecraft_info,
                'registration_time': time.time(),
                'last_contact': time.time(),
                'status': 'registered'
            }

            # Register with subsystems
            self.command_interface.register_spacecraft(spacecraft_id, spacecraft_info.get('connection', {}))

            # Store in database
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO spacecraft
                (spacecraft_id, name, type, capabilities, connection_info, last_contact, status, registered_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                spacecraft_id,
                spacecraft_info.get('name', spacecraft_id),
                spacecraft_info.get('type', 'unknown'),
                json.dumps(spacecraft_info.get('capabilities', {})),
                json.dumps(spacecraft_info.get('connection', {})),
                time.time(),
                'registered',
                time.time()
            ))
            self.db_connection.commit()

            self.logger.info(f"Spacecraft registered: {spacecraft_id}")
            self._notify_status_change('spacecraft_registered', spacecraft_id)

        except Exception as e:
            self.logger.error(f"Spacecraft registration failed: {e}")
            raise

    def start_mission(self, mission_id: str, mission_config: Dict[str, Any]) -> bool:
        """Start a new mission"""
        try:
            spacecraft_id = mission_config.get('spacecraft_id')

            if spacecraft_id not in self.active_spacecraft:
                raise ValueError(f"Spacecraft {spacecraft_id} not registered")

            mission_status = MissionStatus(
                mission_id=mission_id,
                spacecraft_id=spacecraft_id,
                current_phase=MissionPhase.PRE_LAUNCH.value,
                phase_start_time=time.time(),
                elapsed_time=0.0,
                next_phase=MissionPhase.LAUNCH.value,
                estimated_phase_duration=mission_config.get('phase_durations', {}).get('pre_launch', 600),
                completion_percentage=0.0,
                key_objectives=mission_config.get('objectives', []),
                current_objective=mission_config.get('objectives', [None])[0],
                success_criteria=mission_config.get('success_criteria', {}),
                risk_level=mission_config.get('initial_risk_level', 'low')
            )

            self.active_missions[mission_id] = mission_status

            # Store in database
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT INTO missions
                (mission_id, spacecraft_id, start_time, current_phase, status, completion_percentage, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                mission_id, spacecraft_id, time.time(), mission_status.current_phase,
                'active', 0.0, time.time(), time.time()
            ))
            self.db_connection.commit()

            self.logger.info(f"Mission started: {mission_id}")
            self._notify_mission_change('mission_started', mission_id)

            return True

        except Exception as e:
            self.logger.error(f"Mission start failed: {e}")
            return False

    def process_telemetry(self, telemetry_packet: TelemetryPacket):
        """Process incoming telemetry data"""
        try:
            # Update spacecraft last contact
            if telemetry_packet.spacecraft_id in self.active_spacecraft:
                self.active_spacecraft[telemetry_packet.spacecraft_id]['last_contact'] = time.time()

            # Process through telemetry processor
            self.telemetry_processor.add_telemetry_packet(telemetry_packet)

            # Broadcast to WebSocket clients
            self._broadcast_telemetry_update(telemetry_packet)

        except Exception as e:
            self.logger.error(f"Telemetry processing error: {e}")

    def execute_command(self, command: Command) -> bool:
        """Execute spacecraft command"""
        try:
            return self.command_interface.submit_command(command)
        except Exception as e:
            self.logger.error(f"Command execution error: {e}")
            return False

    async def _execute_command_async(self, command_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute command asynchronously"""
        try:
            command = Command(**command_data)
            success = self.command_interface.submit_command(command)

            return {
                'success': success,
                'command_id': command.command_id,
                'timestamp': time.time()
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'timestamp': time.time()
            }

    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status"""
        latest_metrics = self.system_metrics_history[-1] if self.system_metrics_history else None

        return {
            'system_id': self.system_id,
            'status': self.status.value,
            'uptime': time.time() - self.start_time,
            'version': self.config.version,
            'active_missions': len(self.active_missions),
            'active_spacecraft': len(self.active_spacecraft),
            'active_alerts': len(self.alert_system.active_alerts) if self.alert_system else 0,
            'websocket_connections': len(self.websocket_connections),
            'latest_metrics': asdict(latest_metrics) if latest_metrics else None,
            'subsystem_status': {
                'telemetry_processor': 'operational' if self.telemetry_processor else 'offline',
                'command_interface': 'operational' if self.command_interface else 'offline',
                'alert_system': 'operational' if self.alert_system else 'offline',
                'analytics': 'operational' if self.analytics_analyzer else 'offline'
            }
        }

    def get_mission_status(self, mission_id: str) -> Optional[Dict[str, Any]]:
        """Get mission status"""
        mission = self.active_missions.get(mission_id)
        if mission:
            return asdict(mission)
        return None

    def get_spacecraft_status(self, spacecraft_id: str) -> Optional[Dict[str, Any]]:
        """Get spacecraft status"""
        spacecraft = self.active_spacecraft.get(spacecraft_id)
        if spacecraft:
            # Get latest telemetry
            latest_telemetry = self.telemetry_processor.get_latest_telemetry(spacecraft_id) if self.telemetry_processor else None

            return {
                **spacecraft,
                'latest_telemetry': asdict(latest_telemetry) if latest_telemetry else None,
                'command_queue_size': len(self.command_interface.get_active_commands()) if self.command_interface else 0,
                'active_alerts': len([a for a in self.alert_system.active_alerts.values() if a.spacecraft_id == spacecraft_id]) if self.alert_system else 0
            }
        return None

    def generate_mission_report(self, mission_id: str) -> Dict[str, Any]:
        """Generate comprehensive mission report"""
        try:
            mission = self.active_missions.get(mission_id)
            if not mission:
                return {'error': 'Mission not found'}

            # Get analytics data
            spacecraft_id = mission.spacecraft_id

            # Generate report using analytics components
            if self.report_generator:
                return self.report_generator.generate_performance_report(
                    {},  # analysis_results would be populated from real data
                    [],  # insights would be populated from real data
                    spacecraft_id,
                    (mission.phase_start_time, time.time())
                )

            return {'error': 'Report generator not available'}

        except Exception as e:
            self.logger.error(f"Report generation error: {e}")
            return {'error': str(e)}

    # Event handling methods

    def _handle_telemetry_alert(self, alert: TelemetryAlert):
        """Handle telemetry-generated alert"""
        try:
            # Convert to system alert
            system_alert = Alert(
                alert_id=alert.alert_id,
                timestamp=alert.timestamp,
                spacecraft_id=alert.spacecraft_id,
                category="telemetry",
                severity=alert.severity,
                title=f"Telemetry Alert: {alert.parameter}",
                message=alert.message,
                source="telemetry_processor",
                parameter=alert.parameter,
                value=alert.value,
                threshold=alert.threshold
            )

            # Process through alert system
            if self.alert_system:
                self.alert_system.process_alert(system_alert)

        except Exception as e:
            self.logger.error(f"Telemetry alert handling error: {e}")

    def _handle_command_result(self, command: Command, result: Optional[Dict[str, Any]]):
        """Handle command execution result"""
        try:
            self.logger.info(f"Command {command.command_id} completed with status: {command.status}")

            # Broadcast to WebSocket clients
            self._broadcast_command_update(command, result)

        except Exception as e:
            self.logger.error(f"Command result handling error: {e}")

    def _handle_system_alert(self, alert: Alert):
        """Handle system alert"""
        try:
            self.logger.warning(f"System alert: {alert.title} - {alert.message}")

            # Broadcast to WebSocket clients
            self._broadcast_alert_update(alert)

        except Exception as e:
            self.logger.error(f"System alert handling error: {e}")

    # Helper methods

    def _store_system_metrics(self, metrics: SystemMetrics):
        """Store system metrics in database"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute('''
                INSERT INTO system_status
                (timestamp, status, cpu_usage, memory_usage, active_connections, processed_packets)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                metrics.timestamp, self.status.value, metrics.cpu_usage,
                metrics.memory_usage, metrics.active_connections, metrics.processed_telemetry_packets
            ))
            self.db_connection.commit()
        except Exception as e:
            self.logger.error(f"Metrics storage error: {e}")

    def _check_system_health(self, metrics: SystemMetrics):
        """Check system health and update status"""
        try:
            # Check for degraded performance
            if metrics.cpu_usage > 90 or metrics.memory_usage > 90:
                if self.status == SystemStatus.OPERATIONAL:
                    self.status = SystemStatus.DEGRADED
                    self.logger.warning("System performance degraded")

            # Recovery check
            elif self.status == SystemStatus.DEGRADED:
                if metrics.cpu_usage < 70 and metrics.memory_usage < 70:
                    self.status = SystemStatus.OPERATIONAL
                    self.logger.info("System performance recovered")

        except Exception as e:
            self.logger.error(f"System health check error: {e}")

    def _process_spacecraft_analytics(self, spacecraft_id: str):
        """Process analytics for specific spacecraft"""
        try:
            # This would be implemented with real analytics processing
            pass
        except Exception as e:
            self.logger.error(f"Spacecraft analytics error for {spacecraft_id}: {e}")

    def _update_mission_visualization(self, mission_id: str, mission_status: MissionStatus):
        """Update visualization for mission"""
        try:
            # This would generate updated visualizations
            pass
        except Exception as e:
            self.logger.error(f"Visualization update error for {mission_id}: {e}")

    def _broadcast_telemetry_update(self, telemetry: TelemetryPacket):
        """Broadcast telemetry update to WebSocket clients"""
        if self.websocket_connections:
            message = json.dumps({
                'type': 'telemetry_update',
                'spacecraft_id': telemetry.spacecraft_id,
                'data': asdict(telemetry)
            })

            # Send to all connected clients
            for connection in self.websocket_connections.copy():
                try:
                    asyncio.create_task(connection.send(message))
                except:
                    self.websocket_connections.discard(connection)

    def _broadcast_command_update(self, command: Command, result: Optional[Dict[str, Any]]):
        """Broadcast command update to WebSocket clients"""
        if self.websocket_connections:
            message = json.dumps({
                'type': 'command_update',
                'command_id': command.command_id,
                'status': command.status,
                'result': result
            })

            for connection in self.websocket_connections.copy():
                try:
                    asyncio.create_task(connection.send(message))
                except:
                    self.websocket_connections.discard(connection)

    def _broadcast_alert_update(self, alert: Alert):
        """Broadcast alert update to WebSocket clients"""
        if self.websocket_connections:
            message = json.dumps({
                'type': 'alert_update',
                'alert': asdict(alert)
            })

            for connection in self.websocket_connections.copy():
                try:
                    asyncio.create_task(connection.send(message))
                except:
                    self.websocket_connections.discard(connection)

    def _notify_status_change(self, event_type: str, data: Any):
        """Notify status change callbacks"""
        for callback in self.status_callbacks:
            try:
                callback(event_type, data)
            except Exception as e:
                self.logger.error(f"Status callback error: {e}")

    def _notify_mission_change(self, event_type: str, mission_id: str):
        """Notify mission change callbacks"""
        for callback in self.mission_callbacks:
            try:
                callback(event_type, mission_id)
            except Exception as e:
                self.logger.error(f"Mission callback error: {e}")

    # Public callback registration methods

    def register_status_callback(self, callback: Callable[[str, Any], None]):
        """Register status change callback"""
        self.status_callbacks.append(callback)

    def register_mission_callback(self, callback: Callable[[str, str], None]):
        """Register mission change callback"""
        self.mission_callbacks.append(callback)

    # System lifecycle methods

    def shutdown(self):
        """Shutdown ground control system"""
        try:
            self.logger.info("Shutting down ground control system...")
            self.status
