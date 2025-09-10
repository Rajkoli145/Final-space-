"""
Fleet Management and Coordination System
=======================================

This module provides advanced fleet management capabilities for coordinating
multiple autonomous spacecraft in formation flying, distributed operations,
and collaborative missions.

Key Features:
- Multi-vehicle coordination and formation control
- Distributed decision making across fleet
- Communication protocol for inter-spacecraft coordination
- Mission planning and task allocation
- Conflict resolution and collision avoidance
- Resource sharing and optimization
- Fault tolerance and redundancy management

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
from typing import Dict, List, Tuple, Optional, Any, Union, Callable, Set
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from abc import ABC, abstractmethod
from enum import Enum
import uuid
import socket
import pickle
from concurrent.futures import ThreadPoolExecutor, Future
import asyncio
import heapq

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FleetRole(Enum):
    """Roles that spacecraft can have within the fleet"""
    FLEET_COMMANDER = "COMMANDER"
    FORMATION_LEADER = "LEADER"
    FORMATION_FOLLOWER = "FOLLOWER"
    SCOUT = "SCOUT"
    SUPPORT = "SUPPORT"
    MAINTENANCE = "MAINTENANCE"
    RELAY = "RELAY"


class MissionStatus(Enum):
    """Mission execution status"""
    PLANNING = "PLANNING"
    READY = "READY"
    EXECUTING = "EXECUTING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"


class CommunicationPriority(Enum):
    """Message priority levels for fleet communications"""
    EMERGENCY = 10
    CRITICAL = 8
    HIGH = 6
    NORMAL = 4
    LOW = 2
    BACKGROUND = 1


@dataclass
class SpacecraftInfo:
    """Information about a spacecraft in the fleet"""
    spacecraft_id: str
    name: str
    role: FleetRole
    capabilities: List[str]
    position: np.ndarray
    velocity: np.ndarray
    attitude: np.ndarray
    health_status: float  # 0.0 to 1.0
    fuel_level: float  # 0.0 to 1.0
    power_level: float  # 0.0 to 1.0
    communication_status: bool
    last_update: float
    assigned_tasks: List[str] = field(default_factory=list)
    formation_position: Optional[np.ndarray] = None


@dataclass
class FleetMessage:
    """Message structure for inter-spacecraft communication"""
    message_id: str
    sender_id: str
    recipient_id: str  # Can be "ALL" for broadcast
    message_type: str
    priority: CommunicationPriority
    timestamp: float
    data: Dict[str, Any]
    requires_ack: bool = False
    expiry_time: Optional[float] = None


@dataclass
class MissionTask:
    """Represents a task within a mission"""
    task_id: str
    task_type: str
    description: str
    priority: int
    required_capabilities: List[str]
    estimated_duration: float
    dependencies: List[str] = field(default_factory=list)
    assigned_spacecraft: Optional[str] = None
    status: str = "PENDING"
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FleetMission:
    """Defines a complete fleet mission"""
    mission_id: str
    name: str
    description: str
    mission_type: str
    priority: int
    tasks: List[MissionTask]
    required_spacecraft: List[str]
    constraints: Dict[str, Any]
    start_time: float
    deadline: Optional[float] = None
    status: MissionStatus = MissionStatus.PLANNING
    completion_percentage: float = 0.0


class FormationController:
    """Controls spacecraft formations and maintains relative positioning"""

    def __init__(self):
        self.formations = {}
        self.formation_types = {
            'LINE': self._line_formation,
            'DIAMOND': self._diamond_formation,
            'TRIANGLE': self._triangle_formation,
            'BOX': self._box_formation,
            'CUSTOM': self._custom_formation
        }

    def create_formation(self, formation_id: str, formation_type: str,
                        spacecraft_ids: List[str], parameters: Dict[str, Any]) -> bool:
        """Create a new formation with specified spacecraft"""
        try:
            if formation_type not in self.formation_types:
                logger.error(f"Unknown formation type: {formation_type}")
                return False

            # Calculate formation positions
            positions = self.formation_types[formation_type](spacecraft_ids, parameters)

            self.formations[formation_id] = {
                'type': formation_type,
                'spacecraft': spacecraft_ids,
                'positions': positions,
                'parameters': parameters,
                'created_time': time.time(),
                'active': False
            }

            logger.info(f"Created formation {formation_id} with {len(spacecraft_ids)} spacecraft")
            return True

        except Exception as e:
            logger.error(f"Failed to create formation {formation_id}: {e}")
            return False

    def activate_formation(self, formation_id: str) -> bool:
        """Activate a formation and assign positions to spacecraft"""
        if formation_id not in self.formations:
            logger.error(f"Formation {formation_id} not found")
            return False

        try:
            formation = self.formations[formation_id]
            formation['active'] = True
            formation['activation_time'] = time.time()

            logger.info(f"Activated formation {formation_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to activate formation {formation_id}: {e}")
            return False

    def get_formation_position(self, formation_id: str, spacecraft_id: str) -> Optional[np.ndarray]:
        """Get the target position for a spacecraft in a formation"""
        if formation_id not in self.formations:
            return None

        formation = self.formations[formation_id]
        if spacecraft_id not in formation['spacecraft']:
            return None

        index = formation['spacecraft'].index(spacecraft_id)
        return formation['positions'][index]

    def update_formation(self, formation_id: str, leader_position: np.ndarray,
                        leader_velocity: np.ndarray) -> Dict[str, np.ndarray]:
        """Update formation positions based on leader's state"""
        if formation_id not in self.formations:
            return {}

        formation = self.formations[formation_id]
        if not formation['active']:
            return {}

        # Calculate updated positions relative to leader
        updated_positions = {}
        for i, spacecraft_id in enumerate(formation['spacecraft']):
            relative_pos = formation['positions'][i]
            # Transform relative position to world coordinates
            world_position = leader_position + relative_pos
            updated_positions[spacecraft_id] = world_position

        return updated_positions

    def _line_formation(self, spacecraft_ids: List[str], params: Dict) -> List[np.ndarray]:
        """Generate line formation positions"""
        spacing = params.get('spacing', 100.0)  # meters
        axis = np.array(params.get('axis', [1, 0, 0]))  # formation axis
        axis = axis / np.linalg.norm(axis)

        positions = []
        for i, _ in enumerate(spacecraft_ids):
            position = axis * spacing * (i - len(spacecraft_ids) // 2)
            positions.append(position)

        return positions

    def _diamond_formation(self, spacecraft_ids: List[str], params: Dict) -> List[np.ndarray]:
        """Generate diamond formation positions"""
        if len(spacecraft_ids) != 4:
            raise ValueError("Diamond formation requires exactly 4 spacecraft")

        size = params.get('size', 100.0)  # meters
        positions = [
            np.array([0, 0, 0]),      # Center/Leader
            np.array([size, 0, 0]),   # Right
            np.array([0, size, 0]),   # Forward
            np.array([-size, 0, 0])   # Left
        ]

        return positions

    def _triangle_formation(self, spacecraft_ids: List[str], params: Dict) -> List[np.ndarray]:
        """Generate triangle formation positions"""
        if len(spacecraft_ids) != 3:
            raise ValueError("Triangle formation requires exactly 3 spacecraft")

        size = params.get('size', 100.0)  # meters
        height = size * np.sqrt(3) / 2

        positions = [
            np.array([0, 0, 0]),           # Leader
            np.array([-size/2, -height/2, 0]),  # Left follower
            np.array([size/2, -height/2, 0])    # Right follower
        ]

        return positions

    def _box_formation(self, spacecraft_ids: List[str], params: Dict) -> List[np.ndarray]:
        """Generate box formation positions"""
        if len(spacecraft_ids) != 8:
            raise ValueError("Box formation requires exactly 8 spacecraft")

        size = params.get('size', 100.0)  # meters
        s = size / 2

        positions = [
            np.array([-s, -s, -s]),  # Bottom corners
            np.array([s, -s, -s]),
            np.array([s, s, -s]),
            np.array([-s, s, -s]),
            np.array([-s, -s, s]),   # Top corners
            np.array([s, -s, s]),
            np.array([s, s, s]),
            np.array([-s, s, s])
        ]

        return positions

    def _custom_formation(self, spacecraft_ids: List[str], params: Dict) -> List[np.ndarray]:
        """Generate custom formation from provided positions"""
        positions = params.get('positions', [])
        if len(positions) != len(spacecraft_ids):
            raise ValueError("Number of positions must match number of spacecraft")

        return [np.array(pos) for pos in positions]


class TaskAllocator:
    """Handles task allocation and scheduling for the fleet"""

    def __init__(self):
        self.allocation_algorithms = {
            'GREEDY': self._greedy_allocation,
            'OPTIMAL': self._optimal_allocation,
            'AUCTION': self._auction_allocation,
            'PRIORITY': self._priority_allocation
        }

    def allocate_tasks(self, tasks: List[MissionTask], spacecraft: List[SpacecraftInfo],
                      algorithm: str = 'GREEDY') -> Dict[str, List[str]]:
        """Allocate tasks to spacecraft using specified algorithm"""
        if algorithm not in self.allocation_algorithms:
            logger.error(f"Unknown allocation algorithm: {algorithm}")
            return {}

        try:
            return self.allocation_algorithms[algorithm](tasks, spacecraft)

        except Exception as e:
            logger.error(f"Task allocation failed: {e}")
            return {}

    def _greedy_allocation(self, tasks: List[MissionTask],
                          spacecraft: List[SpacecraftInfo]) -> Dict[str, List[str]]:
        """Greedy task allocation - assign tasks to best available spacecraft"""
        allocation = {sc.spacecraft_id: [] for sc in spacecraft}

        # Sort tasks by priority (highest first)
        sorted_tasks = sorted(tasks, key=lambda t: t.priority, reverse=True)

        for task in sorted_tasks:
            if task.status != 'PENDING':
                continue

            best_spacecraft = None
            best_score = -1

            for sc in spacecraft:
                if not self._spacecraft_can_handle_task(sc, task):
                    continue

                score = self._calculate_allocation_score(sc, task, allocation[sc.spacecraft_id])
                if score > best_score:
                    best_score = score
                    best_spacecraft = sc

            if best_spacecraft:
                allocation[best_spacecraft.spacecraft_id].append(task.task_id)
                task.assigned_spacecraft = best_spacecraft.spacecraft_id

        return allocation

    def _optimal_allocation(self, tasks: List[MissionTask],
                           spacecraft: List[SpacecraftInfo]) -> Dict[str, List[str]]:
        """Optimal task allocation using Hungarian algorithm approximation"""
        # Simplified implementation - in practice would use optimization library
        return self._greedy_allocation(tasks, spacecraft)

    def _auction_allocation(self, tasks: List[MissionTask],
                           spacecraft: List[SpacecraftInfo]) -> Dict[str, List[str]]:
        """Auction-based task allocation"""
        allocation = {sc.spacecraft_id: [] for sc in spacecraft}

        for task in tasks:
            if task.status != 'PENDING':
                continue

            # Collect bids from spacecraft
            bids = []
            for sc in spacecraft:
                if self._spacecraft_can_handle_task(sc, task):
                    bid = self._calculate_bid(sc, task, allocation[sc.spacecraft_id])
                    bids.append((bid, sc.spacecraft_id))

            # Award to highest bidder
            if bids:
                bids.sort(reverse=True)
                winner_id = bids[0][1]
                allocation[winner_id].append(task.task_id)
                task.assigned_spacecraft = winner_id

        return allocation

    def _priority_allocation(self, tasks: List[MissionTask],
                            spacecraft: List[SpacecraftInfo]) -> Dict[str, List[str]]:
        """Priority-based allocation considering spacecraft roles"""
        allocation = {sc.spacecraft_id: [] for sc in spacecraft}

        # Group tasks by type and priority
        task_groups = {}
        for task in tasks:
            if task.status != 'PENDING':
                continue

            key = (task.priority, task.task_type)
            if key not in task_groups:
                task_groups[key] = []
            task_groups[key].append(task)

        # Allocate by priority groups
        for (priority, task_type), task_group in sorted(task_groups.items(), reverse=True):
            for task in task_group:
                best_spacecraft = self._find_best_spacecraft_for_task_type(
                    spacecraft, task, allocation)

                if best_spacecraft:
                    allocation[best_spacecraft.spacecraft_id].append(task.task_id)
                    task.assigned_spacecraft = best_spacecraft.spacecraft_id

        return allocation

    def _spacecraft_can_handle_task(self, spacecraft: SpacecraftInfo, task: MissionTask) -> bool:
        """Check if spacecraft can handle the given task"""
        # Check required capabilities
        for capability in task.required_capabilities:
            if capability not in spacecraft.capabilities:
                return False

        # Check health status
        if spacecraft.health_status < 0.8:  # Minimum 80% health
            return False

        # Check fuel level for movement tasks
        if task.task_type in ['DOCKING', 'FORMATION_FLYING', 'RENDEZVOUS']:
            if spacecraft.fuel_level < 0.2:  # Minimum 20% fuel
                return False

        return True

    def _calculate_allocation_score(self, spacecraft: SpacecraftInfo, task: MissionTask,
                                   current_tasks: List[str]) -> float:
        """Calculate allocation score for spacecraft-task pairing"""
        score = 0.0

        # Base score from health and fuel
        score += spacecraft.health_status * 10
        score += spacecraft.fuel_level * 5

        # Role compatibility bonus
        role_bonus = {
            'DOCKING': {'FORMATION_LEADER': 3, 'FORMATION_FOLLOWER': 2, 'SCOUT': 1},
            'RECONNAISSANCE': {'SCOUT': 5, 'RELAY': 2},
            'MAINTENANCE': {'MAINTENANCE': 5, 'SUPPORT': 3},
            'FORMATION_FLYING': {'FORMATION_LEADER': 4, 'FORMATION_FOLLOWER': 3}
        }

        task_bonuses = role_bonus.get(task.task_type, {})
        score += task_bonuses.get(spacecraft.role.value, 0)

        # Workload penalty
        score -= len(current_tasks) * 2

        # Communication status bonus
        if spacecraft.communication_status:
            score += 2

        return score

    def _calculate_bid(self, spacecraft: SpacecraftInfo, task: MissionTask,
                      current_tasks: List[str]) -> float:
        """Calculate bid value for auction allocation"""
        base_bid = self._calculate_allocation_score(spacecraft, task, current_tasks)

        # Add randomness for auction dynamics
        noise = np.random.normal(0, 0.1)
        return max(0, base_bid + noise)

    def _find_best_spacecraft_for_task_type(self, spacecraft: List[SpacecraftInfo],
                                           task: MissionTask, allocation: Dict) -> Optional[SpacecraftInfo]:
        """Find best spacecraft for specific task type considering roles"""
        candidates = [sc for sc in spacecraft if self._spacecraft_can_handle_task(sc, task)]

        if not candidates:
            return None

        # Sort by allocation score
        candidates.sort(
            key=lambda sc: self._calculate_allocation_score(sc, task, allocation[sc.spacecraft_id]),
            reverse=True
        )

        return candidates[0]


class FleetCommunicationManager:
    """Manages communication between spacecraft in the fleet"""

    def __init__(self, port: int = 9999):
        self.port = port
        self.socket = None
        self.message_queue = queue.PriorityQueue()
        self.outbound_queue = queue.Queue()
        self.acknowledgments = {}
        self.message_handlers = {}
        self.active_connections = {}

        # Communication statistics
        self.stats = {
            'messages_sent': 0,
            'messages_received': 0,
            'messages_dropped': 0,
            'acknowledgments_received': 0,
            'communication_errors': 0
        }

        # Threading
        self.receiver_thread = None
        self.sender_thread = None
        self.processor_thread = None
        self.shutdown_event = threading.Event()

    def initialize(self) -> bool:
        """Initialize communication system"""
        try:
            # Create UDP socket for fleet communication
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind(('', self.port))
            self.socket.settimeout(1.0)

            # Start communication threads
            self._start_communication_threads()

            logger.info(f"Fleet communication initialized on port {self.port}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize fleet communication: {e}")
            return False

    def shutdown(self) -> None:
        """Shutdown communication system"""
        self.shutdown_event.set()

        # Wait for threads
        for thread in [self.receiver_thread, self.sender_thread, self.processor_thread]:
            if thread:
                thread.join(timeout=2)

        # Close socket
        if self.socket:
            self.socket.close()

        logger.info("Fleet communication shutdown complete")

    def send_message(self, message: FleetMessage, target_address: Tuple[str, int]) -> bool:
        """Send message to another spacecraft"""
        try:
            # Serialize message
            message_data = pickle.dumps(asdict(message))

            # Add to outbound queue
            self.outbound_queue.put((message_data, target_address))

            # Track acknowledgment if required
            if message.requires_ack:
                self.acknowledgments[message.message_id] = {
                    'timestamp': time.time(),
                    'timeout': 10.0,  # 10 second timeout
                    'received': False
                }

            return True

        except Exception as e:
            logger.error(f"Failed to send message {message.message_id}: {e}")
            self.stats['communication_errors'] += 1
            return False

    def broadcast_message(self, message: FleetMessage,
                         target_addresses: List[Tuple[str, int]]) -> int:
        """Broadcast message to multiple spacecraft"""
        successful_sends = 0

        for address in target_addresses:
            if self.send_message(message, address):
                successful_sends += 1

        return successful_sends

    def register_message_handler(self, message_type: str, handler: Callable) -> None:
        """Register handler for specific message type"""
        self.message_handlers[message_type] = handler

    def get_pending_messages(self, spacecraft_id: str) -> List[FleetMessage]:
        """Get pending messages for specific spacecraft"""
        messages = []

        # Collect messages from queue without removing them
        temp_messages = []
        while not self.message_queue.empty():
            try:
                priority, message_dict = self.message_queue.get_nowait()
                message = FleetMessage(**message_dict)

                if message.recipient_id == spacecraft_id or message.recipient_id == "ALL":
                    messages.append(message)
                else:
                    # Put back messages for other spacecraft
                    temp_messages.append((priority, message_dict))

            except queue.Empty:
                break

        # Put back messages not for this spacecraft
        for priority, msg_dict in temp_messages:
            self.message_queue.put((priority, msg_dict))

        return messages

    def _start_communication_threads(self) -> None:
        """Start background communication threads"""
        self.receiver_thread = threading.Thread(target=self._message_receiver_loop)
        self.sender_thread = threading.Thread(target=self._message_sender_loop)
        self.processor_thread = threading.Thread(target=self._message_processor_loop)

        for thread in [self.receiver_thread, self.sender_thread, self.processor_thread]:
            thread.daemon = True
            thread.start()

    def _message_receiver_loop(self) -> None:
        """Receive incoming messages"""
        while not self.shutdown_event.is_set():
            try:
                data, address = self.socket.recvfrom(4096)
                message_dict = pickle.loads(data)
                message = FleetMessage(**message_dict)

                # Add to processing queue
                priority = -message.priority.value  # Negative for priority queue
                self.message_queue.put((priority, message_dict))

                self.stats['messages_received'] += 1

                # Send acknowledgment if required
                if message.requires_ack:
                    ack_message = FleetMessage(
                        message_id=str(uuid.uuid4()),
                        sender_id="SYSTEM",
                        recipient_id=message.sender_id,
                        message_type="ACKNOWLEDGMENT",
                        priority=CommunicationPriority.HIGH,
                        timestamp=time.time(),
                        data={'original_message_id': message.message_id}
                    )
                    self.send_message(ack_message, address)

            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"Error receiving message: {e}")
                self.stats['communication_errors'] += 1

    def _message_sender_loop(self) -> None:
        """Send outbound messages"""
        while not self.shutdown_event.is_set():
            try:
                message_data, address = self.outbound_queue.get(timeout=1.0)

                self.socket.sendto(message_data, address)
                self.stats['messages_sent'] += 1

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error sending message: {e}")
                self.stats['communication_errors'] += 1

    def _message_processor_loop(self) -> None:
        """Process received messages"""
        while not self.shutdown_event.is_set():
            try:
                priority, message_dict = self.message_queue.get(timeout=1.0)
                message = FleetMessage(**message_dict)

                # Check for acknowledgments
                if message.message_type == "ACKNOWLEDGMENT":
                    original_id = message.data.get('original_message_id')
                    if original_id in self.acknowledgments:
                        self.acknowledgments[original_id]['received'] = True
                        self.stats['acknowledgments_received'] += 1

                # Process with registered handler
                handler = self.message_handlers.get(message.message_type)
                if handler:
                    try:
                        handler(message)
                    except Exception as e:
                        logger.error(f"Error processing message {message.message_id}: {e}")

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in message processing: {e}")


class FleetCoordinator:
    """Main coordinator for fleet operations"""

    def __init__(self, fleet_id: str, spacecraft_id: str):
        self.fleet_id = fleet_id
        self.spacecraft_id = spacecraft_id
        self.role = FleetRole.FORMATION_FOLLOWER  # Default role

        # Core components
        self.formation_controller = FormationController()
        self.task_allocator = TaskAllocator()
        self.communication_manager = FleetCommunicationManager()

        # Fleet state
        self.spacecraft_registry = {}
        self.active_missions = {}
        self.active_formations = {}
        self.fleet_status = "INITIALIZING"

        # Configuration
        self.config = {
            'heartbeat_interval': 5.0,
            'state_update_interval': 1.0,
            'mission_check_interval': 2.0,
            'formation_update_interval': 0.5,
            'communication_timeout': 30.0
        }

        # Threading
        self.coordination_thread = None
        self.heartbeat_thread = None
        self.shutdown_event = threading.Event()

        # Register message handlers
        self._register_message_handlers()

    def initialize(self, role: FleetRole = FleetRole.FORMATION_FOLLOWER) -> bool:
        """Initialize fleet coordinator"""
        try:
            self.role = role
            logger.info(f"Initializing fleet coordinator as {role.value}")

            # Initialize communication
            if not self.communication_manager.initialize():
                return False

            # Start coordination threads
            self._start_coordination_threads()

            self.fleet_status = "ACTIVE"
            logger.info("Fleet coordinator initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize fleet coordinator: {e}")
            return False

    def shutdown(self) -> None:
        """Shutdown fleet coordinator"""
        logger.info("Shutting down fleet coordinator...")

        self.fleet_status = "SHUTTING_DOWN"
        self.shutdown_event.set()

        # Stop threads
        if self.coordination_thread:
            self.coordination_thread.join(timeout=3)
        if self.heartbeat_thread:
            self.heartbeat_thread.join(timeout=3)

        # Shutdown communication
        self.communication_manager.shutdown()

        self.fleet_status = "OFFLINE"
        logger.info("Fleet coordinator shutdown complete")

    def join_fleet(self, fleet_address: Tuple[str, int], spacecraft_info: SpacecraftInfo) -> bool:
        """Join an existing fleet"""
        try:
            # Send join request
            join_message = FleetMessage(
                message_id=str(uuid.uuid4()),
                sender_id=self.spacecraft_id,
                recipient_id="FLEET_COMMANDER",
                message_type="JOIN_REQUEST",
                priority=CommunicationPriority.HIGH,
                timestamp=time.time(),
                data={'spacecraft_info': asdict(spacecraft_info)},
                requires_ack=True
            )

            success = self.communication_manager.send_message(join_message, fleet_address)
            if success:
                logger.info(f"Sent join request to fleet at {fleet_address}")
                return True
            else:
                logger.error("Failed to send join request")
                return False

        except Exception as e:
            logger.error(f"Failed to join fleet: {e}")
            return False

    def create_formation(self, formation_type: str, spacecraft_ids: List[str],
                        parameters: Dict[str, Any]) -> str:
        """Create a new formation"""
        formation_id = f"FORM_{int(time.time())}_{len(self.active_formations)}"

        if self.formation_controller.create_formation(formation_id, formation_type,
                                                     spacecraft_ids, parameters):
            self.active_formations[formation_id] = {
                'created_by': self.spacecraft_id,
                'created_time': time.time(),
                'active': False
            }

            # Notify fleet members
            self._broadcast_formation_update(formation_id)

            return formation_id
        else:
            return ""

    def execute_mission(self, mission: FleetMission) -> bool:
        """Execute a fleet mission"""
        try:
            logger.info(f"Starting mission: {mission.name}")

            # Allocate tasks to spacecraft
            available_spacecraft = [info for info in self.spacecraft_registry.values()
                                  if info.spacecraft_id in mission.required_spacecraft]

            allocation = self.task_allocator.allocate_tasks(
                mission.tasks, available_spacecraft, 'GREEDY'
            )

            # Update mission status
            mission.status = MissionStatus.EXECUTING
            self.active_missions[mission.mission_id] = mission

            # Send task assignments
            for spacecraft_id, task_ids in allocation.items():
                if task_ids:
                    assignment_message = FleetMessage(
                        message_id=str(uuid.uuid4()),
                        sender_id=self.spacecraft_id,
                        recipient_id=spacecraft_id,
                        message_type="TASK_ASSIGNMENT",
                        priority=CommunicationPriority.HIGH,
                        timestamp=time.time(),
                        data={
                            'mission_id': mission.mission_id,
                            'task_ids': task_ids,
                            'tasks': [asdict(task) for task in mission.tasks if task.task_id in task_ids]
                        },
                        requires_ack=True
                    )

                    # Broadcast to all fleet members (simplified addressing)
                    self._broadcast_message(assignment_message)

            logger.info(f"Mission {mission.name} task assignments sent")
            return True

        except Exception as e:
            logger.error(f"Failed to execute mission {mission.name}: {e}")
            return False

    def update_spacecraft_state(self, spacecraft_info: SpacecraftInfo) -> None:
        """Update information about a spacecraft"""
        spacecraft_info.last_update = time.time()
        self.spacecraft_registry[spacecraft_info.spacecraft_id] = spacecraft_info

    def get_fleet_status(self) -> Dict[str, Any]:
        """Get current fleet status"""
        return {
            'fleet_id': self.fleet_id,
            'coordinator_role': self.role.value,
            'fleet_status': self.fleet_status,
            'spacecraft_count': len(self.spacecraft_registry),
            'active_missions': len(self.active_missions),
            'active_formations': len(self.active_formations),
            'communication_stats': self.communication_manager.stats,
            'spacecraft_list': list(self.spacecraft_registry.keys())
        }

    def _register_message_handlers(self) -> None:
        """Register handlers for different message types"""
        handlers = {
            'JOIN_REQUEST': self._handle_join_request,
            'STATE_UPDATE': self._handle_state_update,
            'TASK_ASSIGNMENT': self._handle_task_assignment,
            'TASK_STATUS': self._handle_task_status,
            'FORMATION_UPDATE': self._handle_formation_update,
            'EMERGENCY': self._handle_emergency,
            'HEARTBEAT': self._handle_heartbeat
        }

        for msg_type, handler in handlers.items():
            self.communication_manager.register_message_handler(msg_type, handler)

    def _handle_join_request(self, message: FleetMessage) -> None:
        """Handle spacecraft join requests"""
        if self.role != FleetRole.FLEET_COMMANDER:
            return  # Only commander handles join requests

        try:
            spacecraft_info = SpacecraftInfo(**message.data['spacecraft_info'])

            # Add to registry
            self.spacecraft_registry[spacecraft_info.spacecraft_id] = spacecraft_info

            # Send welcome message with fleet information
            welcome_message = FleetMessage(
                message_id=str(uuid.uuid4()),
                sender_id=self.spacecraft_id,
                recipient_id=spacecraft_info.spacecraft_id,
                message_type="JOIN_ACCEPTED",
                priority=CommunicationPriority.HIGH,
                timestamp=time.time(),
                data={
                    'fleet_id': self.fleet_id,
                    'fleet_roster': [asdict(sc) for sc in self.spacecraft_registry.values()]
                }
            )

            self._broadcast_message(welcome_message)
            logger.info(f"Accepted spacecraft {spacecraft_info.spacecraft_id} into fleet")

        except Exception as e:
            logger.error(f"Failed to handle join request: {e}")

    def _handle_state_update(self, message: FleetMessage) -> None:
        """Handle spacecraft state updates"""
        try:
            spacecraft_info = SpacecraftInfo(**message.data['spacecraft_info'])
            self.update_spacecraft_state(spacecraft_info)

        except Exception as e:
            logger.error(f"Failed to handle state update: {e}")

    def _handle_task_assignment(self, message: FleetMessage) -> None:
        """Handle task assignments"""
        try:
            mission_id = message.data['mission_id']
            task_ids = message.data['task_ids']
            tasks = [MissionTask(**task_data) for task_data in message.data['tasks']]

            logger.info(f"Received task assignment for mission {mission_id}: {task_ids}")

            # Update local mission tracking
            if mission_id not in self.active_missions:
                # Create placeholder mission
                self.active_missions[mission_id] = FleetMission(
                    mission_id=mission_id,
                    name=f"Mission_{mission_id}",
                    description="Assigned mission",
                    mission_type="ASSIGNED",
                    priority=5,
                    tasks=tasks,
                    required_spacecraft=[],
                    constraints={},
                    start_time=time.time()
                )

            # Send acknowledgment
            ack_message = FleetMessage(
                message_id=str(uuid.uuid4()),
                sender_id=self.spacecraft_id,
                recipient_id=message.sender_id,
                message_type="TASK_ACCEPTED",
                priority=CommunicationPriority.NORMAL,
                timestamp=time.time(),
                data={
                    'mission_id': mission_id,
                    'task_ids': task_ids,
                    'accepted': True
                }
            )

            self._broadcast_message(ack_message)

        except Exception as e:
            logger.error(f"Failed to handle task assignment: {e}")

    def _handle_task_status(self, message: FleetMessage) -> None:
        """Handle task status updates"""
        try:
            mission_id = message.data['mission_id']
            task_id = message.data['task_id']
            status = message.data['status']

            if mission_id in self.active_missions:
                mission = self.active_missions[mission_id]
                for task in mission.tasks:
                    if task.task_id == task_id:
                        task.status = status
                        if status == "COMPLETED":
                            task.completion_time = time.time()
                        break

                # Update mission completion percentage
                completed_tasks = sum(1 for task in mission.tasks if task.status == "COMPLETED")
                mission.completion_percentage = completed_tasks / len(mission.tasks)

                logger.info(f"Task {task_id} status updated to {status}")

        except Exception as e:
            logger.error(f"Failed to handle task status: {e}")

    def _handle_formation_update(self, message: FleetMessage) -> None:
        """Handle formation updates"""
        try:
            formation_id = message.data['formation_id']
            update_type = message.data['update_type']

            if update_type == "CREATED":
                formation_data = message.data['formation_data']
                logger.info(f"Formation {formation_id} created")

            elif update_type == "ACTIVATED":
                logger.info(f"Formation {formation_id} activated")

            elif update_type == "POSITION_UPDATE":
                target_position = np.array(message.data['target_position'])
                logger.debug(f"Formation position update for {formation_id}")

        except Exception as e:
            logger.error(f"Failed to handle formation update: {e}")

    def _handle_emergency(self, message: FleetMessage) -> None:
        """Handle emergency messages"""
        try:
            emergency_type = message.data['emergency_type']
            affected_spacecraft = message.data.get('affected_spacecraft', [])

            logger.critical(f"EMERGENCY: {emergency_type} affecting {affected_spacecraft}")

            # Take appropriate emergency actions
            if emergency_type == "COLLISION_RISK":
                self._handle_collision_emergency(message.data)
            elif emergency_type == "SYSTEM_FAILURE":
                self._handle_system_failure_emergency(message.data)
            elif emergency_type == "COMMUNICATION_LOSS":
                self._handle_communication_loss_emergency(message.data)

        except Exception as e:
            logger.error(f"Failed to handle emergency: {e}")

    def _handle_heartbeat(self, message: FleetMessage) -> None:
        """Handle heartbeat messages"""
        try:
            sender_id = message.sender_id
            if sender_id in self.spacecraft_registry:
                self.spacecraft_registry[sender_id].last_update = message.timestamp
                self.spacecraft_registry[sender_id].communication_status = True

        except Exception as e:
            logger.error(f"Failed to handle heartbeat: {e}")

    def _start_coordination_threads(self) -> None:
        """Start background coordination threads"""
        self.coordination_thread = threading.Thread(target=self._coordination_loop)
        self.heartbeat_thread = threading.Thread(target=self._heartbeat_loop)

        for thread in [self.coordination_thread, self.heartbeat_thread]:
            thread.daemon = True
            thread.start()

    def _coordination_loop(self) -> None:
        """Main coordination loop"""
        while not self.shutdown_event.is_set():
            try:
                current_time = time.time()

                # Update formations
                self._update_formations(current_time)

                # Check mission progress
                self._check_mission_progress(current_time)

                # Check spacecraft health
                self._check_spacecraft_health(current_time)

                # Handle timeouts
                self._handle_timeouts(current_time)

                time.sleep(self.config['state_update_interval'])

            except Exception as e:
                logger.error(f"Error in coordination loop: {e}")

    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeat messages"""
        while not self.shutdown_event.is_set():
            try:
                heartbeat_message = FleetMessage(
                    message_id=str(uuid.uuid4()),
                    sender_id=self.spacecraft_id,
                    recipient_id="ALL",
                    message_type="HEARTBEAT",
                    priority=CommunicationPriority.LOW,
                    timestamp=time.time(),
                    data={
                        'role': self.role.value,
                        'status': self.fleet_status,
                        'active_missions': len(self.active_missions),
                        'active_formations': len(self.active_formations)
                    }
                )

                self._broadcast_message(heartbeat_message)

                time.sleep(self.config['heartbeat_interval'])

            except Exception as e:
                logger.error(f"Error in heartbeat loop: {e}")

    def _broadcast_message(self, message: FleetMessage) -> None:
        """Broadcast message to all fleet members"""
        # Simplified: broadcast to known spacecraft addresses
        # In practice, would maintain actual network addresses
        for spacecraft_id in self.spacecraft_registry:
            if spacecraft_id != self.spacecraft_id:
                # Use spacecraft ID as address (simplified)
                address = ('127.0.0.1', 10000 + hash(spacecraft_id) % 1000)
                self.communication_manager.send_message(message, address)

    def _broadcast_formation_update(self, formation_id: str) -> None:
        """Broadcast formation update to fleet"""
        update_message = FleetMessage(
            message_id=str(uuid.uuid4()),
            sender_id=self.spacecraft_id,
            recipient_id="ALL",
            message_type="FORMATION_UPDATE",
            priority=CommunicationPriority.NORMAL,
            timestamp=time.time(),
            data={
                'formation_id': formation_id,
                'update_type': "CREATED",
                'formation_data': self.formation_controller.formations.get(formation_id, {})
            }
        )

        self._broadcast_message(update_message)

    def _update_formations(self, current_time: float) -> None:
        """Update active formations"""
        for formation_id in self.active_formations:
            if formation_id in self.formation_controller.formations:
                formation = self.formation_controller.formations[formation_id]

                if formation['active']:
                    # Get leader position (simplified)
                    leader_id = formation['spacecraft'][0]
                    if leader_id in self.spacecraft_registry:
                        leader_info = self.spacecraft_registry[leader_id]
                        updated_positions = self.formation_controller.update_formation(
                            formation_id, leader_info.position, leader_info.velocity
                        )

                        # Send position updates to followers
                        for spacecraft_id, target_pos in updated_positions.items():
                            if spacecraft_id != leader_id:
                                pos_update = FleetMessage(
                                    message_id=str(uuid.uuid4()),
                                    sender_id=self.spacecraft_id,
                                    recipient_id=spacecraft_id,
                                    message_type="FORMATION_UPDATE",
                                    priority=CommunicationPriority.NORMAL,
                                    timestamp=current_time,
                                    data={
                                        'formation_id': formation_id,
                                        'update_type': "POSITION_UPDATE",
                                        'target_position': target_pos.tolist()
                                    }
                                )

                                self._broadcast_message(pos_update)

    def _check_mission_progress(self, current_time: float) -> None:
        """Check progress of active missions"""
        completed_missions = []

        for mission_id, mission in self.active_missions.items():
            if mission.status == MissionStatus.EXECUTING:
                # Check if all tasks are completed
                all_completed = all(task.status == "COMPLETED" for task in mission.tasks)

                if all_completed:
                    mission.status = MissionStatus.COMPLETED
                    mission.completion_percentage = 1.0
                    completed_missions.append(mission_id)
                    logger.info(f"Mission {mission.name} completed successfully")

                # Check deadline
                elif mission.deadline and current_time > mission.deadline:
                    mission.status = MissionStatus.FAILED
                    completed_missions.append(mission_id)
                    logger.warning(f"Mission {mission.name} failed - deadline exceeded")

        # Clean up completed missions
        for mission_id in completed_missions:
            if mission_id in self.active_missions:
                del self.active_missions[mission_id]

    def _check_spacecraft_health(self, current_time: float) -> None:
        """Check health status of all spacecraft"""
        timeout = self.config['communication_timeout']

        for spacecraft_id, spacecraft_info in self.spacecraft_registry.items():
            time_since_update = current_time - spacecraft_info.last_update

            if time_since_update > timeout:
                spacecraft_info.communication_status = False
                logger.warning(f"Communication lost with spacecraft {spacecraft_id}")

                # Send emergency message
                if spacecraft_info.health_status > 0.5:  # Only if was healthy
                    emergency_msg = FleetMessage(
                        message_id=str(uuid.uuid4()),
                        sender_id=self.spacecraft_id,
                        recipient_id="ALL",
                        message_type="EMERGENCY",
                        priority=CommunicationPriority.EMERGENCY,
                        timestamp=current_time,
                        data={
                            'emergency_type': "COMMUNICATION_LOSS",
                            'affected_spacecraft': [spacecraft_id],
                            'last_contact': spacecraft_info.last_update
                        }
                    )

                    self._broadcast_message(emergency_msg)

    def _handle_timeouts(self, current_time: float) -> None:
        """Handle various timeouts"""
        # Handle acknowledgment timeouts
        expired_acks = []
        for msg_id, ack_info in self.communication_manager.acknowledgments.items():
            if not ack_info['received'] and current_time - ack_info['timestamp'] > ack_info['timeout']:
                expired_acks.append(msg_id)

        for msg_id in expired_acks:
            del self.communication_manager.acknowledgments[msg_id]
            logger.warning(f"Acknowledgment timeout for message {msg_id}")

    def _handle_collision_emergency(self, emergency_data: Dict) -> None:
        """Handle collision risk emergency"""
        affected_spacecraft = emergency_data.get('affected_spacecraft', [])

        # Send emergency stop commands
        for spacecraft_id in affected_spacecraft:
            if spacecraft_id in self.spacecraft_registry:
                emergency_stop = FleetMessage(
                    message_id=str(uuid.uuid4()),
                    sender_id=self.spacecraft_id,
                    recipient_id=spacecraft_id,
                    message_type="EMERGENCY_STOP",
                    priority=CommunicationPriority.EMERGENCY,
                    timestamp=time.time(),
                    data={'reason': 'COLLISION_RISK'}
                )

                self._broadcast_message(emergency_stop)

    def _handle_system_failure_emergency(self, emergency_data: Dict) -> None:
        """Handle system failure emergency"""
        affected_spacecraft = emergency_data.get('affected_spacecraft', [])
        failure_type = emergency_data.get('failure_type', 'UNKNOWN')

        logger.critical(f"System failure detected: {failure_type} on {affected_spacecraft}")

        # Redistribute tasks if necessary
        for spacecraft_id in affected_spacecraft:
            if spacecraft_id in self.spacecraft_registry:
                self.spacecraft_registry[spacecraft_id].health_status = 0.1

    def _handle_communication_loss_emergency(self, emergency_data: Dict) -> None:
        """Handle communication loss emergency"""
        affected_spacecraft = emergency_data.get('affected_spacecraft', [])

        # Mark spacecraft as communication lost
        for spacecraft_id in affected_spacecraft:
            if spacecraft_id in self.spacecraft_registry:
                self.spacecraft_registry[spacecraft_id].communication_status = False
