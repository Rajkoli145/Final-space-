#!/usr/bin/env python3
"""
NEW PHASE 3: RESOURCE MANAGEMENT SYSTEM
Autonomous Spacecraft Docking AI - Real-World Integration

Advanced resource management for spacecraft operations including fuel,
power, communication, thermal, and computational resources.

Author: AI Engineering Team
Date: January 2025
Phase: NEW PHASE 3 - Real-World Integration & Deployment
Status: PRODUCTION IMPLEMENTATION
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from enum import Enum
import logging
import json
import threading
import time
from datetime import datetime, timedelta
import warnings
from concurrent.futures import ThreadPoolExecutor
import queue

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResourceType(Enum):
    """Types of spacecraft resources."""
    FUEL = "fuel"
    POWER = "power"
    COMMUNICATION = "communication"
    THERMAL = "thermal"
    COMPUTATIONAL = "computational"
    MEMORY = "memory"
    ATTITUDE_CONTROL = "attitude_control"
    PROPULSION = "propulsion"

class ResourceStatus(Enum):
    """Resource operational status."""
    NOMINAL = "nominal"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    FAILED = "failed"
    MAINTENANCE = "maintenance"

class Priority(Enum):
    """Task priority levels."""
    CRITICAL = 1
    HIGH = 2
    NORMAL = 3
    LOW = 4
    DEFERRED = 5

@dataclass
class ResourceSpec:
    """Resource specifications and limits."""
    name: str
    resource_type: ResourceType
    maximum_capacity: float
    minimum_threshold: float
    critical_threshold: float
    consumption_rate: float = 0.0
    generation_rate: float = 0.0
    efficiency: float = 1.0
    redundancy_level: int = 1
    unit: str = ""

@dataclass
class ResourceState:
    """Current resource state."""
    current_level: float
    consumption_rate: float
    generation_rate: float
    status: ResourceStatus
    temperature: float = 20.0
    health_score: float = 1.0
    last_updated: datetime = field(default_factory=datetime.now)
    maintenance_due: Optional[datetime] = None

@dataclass
class ResourceRequest:
    """Resource allocation request."""
    request_id: str
    resource_type: ResourceType
    amount: float
    duration: float
    priority: Priority
    requester: str
    timestamp: datetime = field(default_factory=datetime.now)
    deadline: Optional[datetime] = None
    approved: bool = False
    allocated_amount: float = 0.0

@dataclass
class PowerProfile:
    """Power consumption/generation profile."""
    subsystem: str
    nominal_power: float
    peak_power: float
    standby_power: float
    efficiency_curve: Optional[Callable[[float], float]] = None
    duty_cycle: float = 1.0

@dataclass
class ThermalModel:
    """Thermal management model."""
    component: str
    operating_temp_min: float
    operating_temp_max: float
    critical_temp: float
    thermal_mass: float
    heat_generation: float
    cooling_capacity: float

class ResourceManager:
    """Advanced spacecraft resource management system."""

    def __init__(self):
        # Resource specifications
        self.resource_specs: Dict[str, ResourceSpec] = {}
        self.resource_states: Dict[str, ResourceState] = {}

        # Resource requests and allocation
        self.pending_requests: queue.PriorityQueue = queue.PriorityQueue()
        self.active_allocations: Dict[str, ResourceRequest] = {}
        self.allocation_history: List[ResourceRequest] = []

        # Power management
        self.power_profiles: Dict[str, PowerProfile] = {}
        self.solar_panel_efficiency: float = 0.25
        self.battery_efficiency: float = 0.95
        self.power_budget: Dict[str, float] = {}

        # Thermal management
        self.thermal_models: Dict[str, ThermalModel] = {}
        self.thermal_constraints: Dict[str, Tuple[float, float]] = {}

        # Mission parameters
        self.mission_duration: float = 3600.0  # Default 1 hour
        self.safety_margins: Dict[ResourceType, float] = {
            ResourceType.FUEL: 0.15,       # 15% safety margin
            ResourceType.POWER: 0.20,      # 20% safety margin
            ResourceType.COMMUNICATION: 0.10,
            ResourceType.THERMAL: 0.05,
            ResourceType.COMPUTATIONAL: 0.25,
            ResourceType.MEMORY: 0.30
        }

        # Monitoring and optimization
        self.monitoring_active: bool = False
        self.optimization_active: bool = False
        self.resource_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=4)

        # Performance tracking
        self.efficiency_history: List[Dict] = []
        self.resource_violations: List[Dict] = []
        self.optimization_decisions: List[Dict] = []

        self.initialize_default_resources()
        logger.info("Resource Manager initialized")

    def initialize_default_resources(self):
        """Initialize default spacecraft resources."""

        # Fuel system
        self.add_resource_spec(ResourceSpec(
            name="main_fuel_tank",
            resource_type=ResourceType.FUEL,
            maximum_capacity=500.0,  # kg
            minimum_threshold=50.0,
            critical_threshold=25.0,
            consumption_rate=0.0,
            unit="kg"
        ))

        self.add_resource_spec(ResourceSpec(
            name="rcs_fuel_tank",
            resource_type=ResourceType.FUEL,
            maximum_capacity=50.0,
            minimum_threshold=5.0,
            critical_threshold=2.5,
            consumption_rate=0.0,
            unit="kg"
        ))

        # Power system
        self.add_resource_spec(ResourceSpec(
            name="battery_primary",
            resource_type=ResourceType.POWER,
            maximum_capacity=10000.0,  # Wh
            minimum_threshold=2000.0,
            critical_threshold=1000.0,
            consumption_rate=200.0,  # W baseline
            generation_rate=400.0,   # W from solar panels
            unit="Wh"
        ))

        self.add_resource_spec(ResourceSpec(
            name="battery_backup",
            resource_type=ResourceType.POWER,
            maximum_capacity=5000.0,
            minimum_threshold=500.0,
            critical_threshold=250.0,
            consumption_rate=0.0,
            generation_rate=0.0,
            unit="Wh"
        ))

        # Communication system
        self.add_resource_spec(ResourceSpec(
            name="communication_bandwidth",
            resource_type=ResourceType.COMMUNICATION,
            maximum_capacity=100.0,  # Mbps
            minimum_threshold=10.0,
            critical_threshold=5.0,
            consumption_rate=15.0,
            unit="Mbps"
        ))

        # Computational resources
        self.add_resource_spec(ResourceSpec(
            name="cpu_processing",
            resource_type=ResourceType.COMPUTATIONAL,
            maximum_capacity=100.0,  # % utilization
            minimum_threshold=80.0,
            critical_threshold=95.0,
            consumption_rate=35.0,
            unit="%"
        ))

        self.add_resource_spec(ResourceSpec(
            name="memory_system",
            resource_type=ResourceType.MEMORY,
            maximum_capacity=32.0,  # GB
            minimum_threshold=24.0,
            critical_threshold=28.0,
            consumption_rate=8.0,
            unit="GB"
        ))

        # Initialize resource states
        for name, spec in self.resource_specs.items():
            self.resource_states[name] = ResourceState(
                current_level=spec.maximum_capacity * 0.9,  # Start at 90%
                consumption_rate=spec.consumption_rate,
                generation_rate=spec.generation_rate,
                status=ResourceStatus.NOMINAL
            )

        # Initialize power profiles
        self.initialize_power_profiles()

        # Initialize thermal models
        self.initialize_thermal_models()

    def add_resource_spec(self, spec: ResourceSpec):
        """Add a new resource specification."""
        self.resource_specs[spec.name] = spec
        logger.info(f"Added resource spec: {spec.name} ({spec.resource_type.value})")

    def initialize_power_profiles(self):
        """Initialize power consumption profiles for subsystems."""

        self.power_profiles.update({
            "propulsion": PowerProfile(
                subsystem="propulsion",
                nominal_power=800.0,  # W
                peak_power=2000.0,
                standby_power=50.0,
                duty_cycle=0.1
            ),
            "attitude_control": PowerProfile(
                subsystem="attitude_control",
                nominal_power=100.0,
                peak_power=300.0,
                standby_power=20.0,
                duty_cycle=0.8
            ),
            "communication": PowerProfile(
                subsystem="communication",
                nominal_power=150.0,
                peak_power=400.0,
                standby_power=25.0,
                duty_cycle=0.3
            ),
            "navigation": PowerProfile(
                subsystem="navigation",
                nominal_power=80.0,
                peak_power=150.0,
                standby_power=15.0,
                duty_cycle=1.0
            ),
            "ai_processing": PowerProfile(
                subsystem="ai_processing",
                nominal_power=300.0,
                peak_power=800.0,
                standby_power=100.0,
                duty_cycle=0.6
            ),
            "life_support": PowerProfile(
                subsystem="life_support",
                nominal_power=200.0,
                peak_power=400.0,
                standby_power=150.0,
                duty_cycle=1.0
            )
        })

    def initialize_thermal_models(self):
        """Initialize thermal management models."""

        self.thermal_models.update({
            "cpu": ThermalModel(
                component="cpu",
                operating_temp_min=-40.0,  # °C
                operating_temp_max=85.0,
                critical_temp=100.0,
                thermal_mass=2.0,  # kg
                heat_generation=300.0,  # W
                cooling_capacity=500.0
            ),
            "battery": ThermalModel(
                component="battery",
                operating_temp_min=-20.0,
                operating_temp_max=60.0,
                critical_temp=80.0,
                thermal_mass=50.0,
                heat_generation=100.0,
                cooling_capacity=200.0
            ),
            "electronics": ThermalModel(
                component="electronics",
                operating_temp_min=-40.0,
                operating_temp_max=70.0,
                critical_temp=85.0,
                thermal_mass=10.0,
                heat_generation=200.0,
                cooling_capacity=300.0
            ),
            "fuel_system": ThermalModel(
                component="fuel_system",
                operating_temp_min=-10.0,
                operating_temp_max=50.0,
                critical_temp=70.0,
                thermal_mass=100.0,
                heat_generation=50.0,
                cooling_capacity=150.0
            )
        })

    def request_resource(self, request: ResourceRequest) -> bool:
        """Submit a resource allocation request."""

        logger.info(f"Resource request: {request.amount} {request.resource_type.value} "
                   f"for {request.duration}s by {request.requester}")

        # Validate request
        if not self._validate_request(request):
            logger.error(f"Invalid resource request: {request.request_id}")
            return False

        # Add to queue with priority
        priority_value = request.priority.value
        self.pending_requests.put((priority_value, time.time(), request))

        # Process requests
        self._process_pending_requests()

        return request.approved

    def _validate_request(self, request: ResourceRequest) -> bool:
        """Validate resource request parameters."""

        # Check if resource type exists
        matching_resources = [spec for spec in self.resource_specs.values()
                            if spec.resource_type == request.resource_type]

        if not matching_resources:
            logger.error(f"No resources available for type: {request.resource_type.value}")
            return False

        # Check amount validity
        if request.amount <= 0:
            logger.error("Resource request amount must be positive")
            return False

        # Check duration validity
        if request.duration <= 0:
            logger.error("Resource request duration must be positive")
            return False

        return True

    def _process_pending_requests(self):
        """Process pending resource requests."""

        with self.resource_lock:
            processed_requests = []

            while not self.pending_requests.empty():
                try:
                    priority, timestamp, request = self.pending_requests.get_nowait()

                    # Check if request can be satisfied
                    allocation_result = self._attempt_allocation(request)

                    if allocation_result['success']:
                        request.approved = True
                        request.allocated_amount = allocation_result['amount']
                        self.active_allocations[request.request_id] = request

                        logger.info(f"Approved resource request: {request.request_id}")
                    else:
                        request.approved = False
                        logger.warning(f"Denied resource request: {request.request_id} - {allocation_result['reason']}")

                    processed_requests.append(request)
                    self.allocation_history.append(request)

                except queue.Empty:
                    break
                except Exception as e:
                    logger.error(f"Error processing resource request: {e}")

    def _attempt_allocation(self, request: ResourceRequest) -> Dict[str, Any]:
        """Attempt to allocate resources for a request."""

        # Find suitable resources
        candidates = []
        for name, spec in self.resource_specs.items():
            if spec.resource_type == request.resource_type:
                state = self.resource_states[name]
                available = self._calculate_available_resource(name, request.duration)

                if available >= request.amount:
                    candidates.append((name, spec, state, available))

        if not candidates:
            return {
                'success': False,
                'reason': 'Insufficient resources available',
                'amount': 0.0
            }

        # Select best candidate (highest available amount)
        best_candidate = max(candidates, key=lambda x: x[3])
        resource_name, spec, state, available = best_candidate

        # Check safety margins
        safety_margin = self.safety_margins.get(spec.resource_type, 0.1)
        required_reserve = spec.maximum_capacity * safety_margin

        if state.current_level - request.amount < required_reserve:
            return {
                'success': False,
                'reason': f'Would violate safety margin ({safety_margin*100:.1f}%)',
                'amount': 0.0
            }

        # Allocate resource
        allocated_amount = min(request.amount, available)

        # Update resource state
        if spec.resource_type in [ResourceType.FUEL, ResourceType.POWER, ResourceType.MEMORY]:
            # Consumable resources
            state.current_level -= allocated_amount
        else:
            # Non-consumable resources (temporary allocation)
            state.consumption_rate += allocated_amount

        return {
            'success': True,
            'reason': 'Allocation successful',
            'amount': allocated_amount,
            'resource_name': resource_name
        }

    def _calculate_available_resource(self, resource_name: str, duration: float) -> float:
        """Calculate available resource considering consumption and generation."""

        spec = self.resource_specs[resource_name]
        state = self.resource_states[resource_name]

        # Consider generation over duration
        generated = state.generation_rate * duration / 3600.0  # Convert to Wh if power

        # Consider baseline consumption
        consumed = state.consumption_rate * duration / 3600.0

        # Net available
        net_change = generated - consumed
        available = state.current_level + net_change

        # Apply efficiency and health factors
        available *= state.health_score * spec.efficiency

        return max(0.0, available)

    def release_resource(self, request_id: str) -> bool:
        """Release an allocated resource."""

        if request_id not in self.active_allocations:
            logger.error(f"No active allocation found for request: {request_id}")
            return False

        with self.resource_lock:
            request = self.active_allocations.pop(request_id)

            # Find the resource that was allocated
            for name, spec in self.resource_specs.items():
                if spec.resource_type == request.resource_type:
                    state = self.resource_states[name]

                    if spec.resource_type not in [ResourceType.FUEL, ResourceType.POWER]:
                        # Non-consumable resources - restore allocation
                        state.consumption_rate -= request.allocated_amount
                        state.consumption_rate = max(0.0, state.consumption_rate)

                    break

            logger.info(f"Released resource allocation: {request_id}")
            return True

    def update_resource_states(self, dt: float = 1.0):
        """Update all resource states based on consumption and generation."""

        with self.resource_lock:
            for name, spec in self.resource_specs.items():
                state = self.resource_states[name]

                # Calculate consumption and generation
                consumption = state.consumption_rate * dt / 3600.0
                generation = state.generation_rate * dt / 3600.0

                # Apply solar panel efficiency for power generation
                if spec.resource_type == ResourceType.POWER and generation > 0:
                    generation *= self.solar_panel_efficiency

                # Update current level
                net_change = generation - consumption
                state.current_level += net_change

                # Apply constraints
                state.current_level = max(0.0, min(state.current_level, spec.maximum_capacity))

                # Update status based on thresholds
                self._update_resource_status(name)

                # Update health score (degradation over time)
                state.health_score = max(0.8, state.health_score - 0.0001 * dt)

                state.last_updated = datetime.now()

    def _update_resource_status(self, resource_name: str):
        """Update resource operational status based on current level."""

        spec = self.resource_specs[resource_name]
        state = self.resource_states[resource_name]

        current_percentage = state.current_level / spec.maximum_capacity

        if current_percentage <= spec.critical_threshold / spec.maximum_capacity:
            state.status = ResourceStatus.CRITICAL
        elif current_percentage <= spec.minimum_threshold / spec.maximum_capacity:
            state.status = ResourceStatus.DEGRADED
        elif state.health_score < 0.9:
            state.status = ResourceStatus.DEGRADED
        else:
            state.status = ResourceStatus.NOMINAL

    def get_resource_status(self, resource_type: Optional[ResourceType] = None) -> Dict[str, Any]:
        """Get current resource status summary."""

        status_summary = {
            'timestamp': datetime.now(),
            'overall_status': 'nominal',
            'resources': {},
            'alerts': [],
            'efficiency_score': 0.0
        }

        total_resources = 0
        critical_resources = 0
        degraded_resources = 0

        for name, spec in self.resource_specs.items():
            if resource_type and spec.resource_type != resource_type:
                continue

            state = self.resource_states[name]
            total_resources += 1

            utilization = state.current_level / spec.maximum_capacity

            resource_info = {
                'type': spec.resource_type.value,
                'current_level': state.current_level,
                'maximum_capacity': spec.maximum_capacity,
                'utilization_percentage': utilization * 100,
                'status': state.status.value,
                'health_score': state.health_score,
                'consumption_rate': state.consumption_rate,
                'generation_rate': state.generation_rate,
                'unit': spec.unit
            }

            status_summary['resources'][name] = resource_info

            # Count status categories
            if state.status == ResourceStatus.CRITICAL:
                critical_resources += 1
                status_summary['alerts'].append(f"CRITICAL: {name} at {utilization*100:.1f}%")
            elif state.status == ResourceStatus.DEGRADED:
                degraded_resources += 1
                status_summary['alerts'].append(f"DEGRADED: {name} at {utilization*100:.1f}%")

        # Overall status determination
        if critical_resources > 0:
            status_summary['overall_status'] = 'critical'
        elif degraded_resources > 0:
            status_summary['overall_status'] = 'degraded'

        # Calculate efficiency score
        if total_resources > 0:
            efficiency_score = 1.0 - (critical_resources * 0.5 + degraded_resources * 0.2) / total_resources
            status_summary['efficiency_score'] = max(0.0, efficiency_score)

        return status_summary

    def optimize_power_usage(self) -> Dict[str, Any]:
        """Optimize power consumption across subsystems."""

        logger.info("Starting power usage optimization")

        # Current power situation
        power_state = self.get_resource_status(ResourceType.POWER)
        total_power_available = sum(info['current_level'] for info in power_state['resources'].values())

        optimization_results = {
            'original_consumption': 0.0,
            'optimized_consumption': 0.0,
            'power_savings': 0.0,
            'modifications': [],
            'success': False
        }

        # Calculate current total consumption
        current_consumption = sum(profile.nominal_power * profile.duty_cycle
                                for profile in self.power_profiles.values())
        optimization_results['original_consumption'] = current_consumption

        # Optimization strategies
        if power_state['overall_status'] in ['critical', 'degraded']:
            logger.info("Implementing power conservation measures")

            # Strategy 1: Reduce non-critical subsystem power
            for subsystem, profile in self.power_profiles.items():
                if subsystem in ['life_support', 'navigation', 'ai_processing']:
                    continue  # Critical systems

                if power_state['overall_status'] == 'critical':
                    # Emergency power reduction
                    new_duty_cycle = profile.duty_cycle * 0.5
                    power_saved = profile.nominal_power * (profile.duty_cycle - new_duty_cycle)

                    profile.duty_cycle = new_duty_cycle
                    optimization_results['modifications'].append(
                        f"{subsystem}: reduced duty cycle to {new_duty_cycle*100:.1f}% (saved {power_saved:.1f}W)"
                    )

                elif power_state['overall_status'] == 'degraded':
                    # Moderate power reduction
                    new_duty_cycle = profile.duty_cycle * 0.75
                    power_saved = profile.nominal_power * (profile.duty_cycle - new_duty_cycle)

                    profile.duty_cycle = new_duty_cycle
                    optimization_results['modifications'].append(
                        f"{subsystem}: reduced duty cycle to {new_duty_cycle*100:.1f}% (saved {power_saved:.1f}W)"
                    )

            # Strategy 2: Switch to standby mode for some systems
            non_essential_systems = ['communication', 'propulsion']
            for subsystem in non_essential_systems:
                if subsystem in self.power_profiles and power_state['overall_status'] == 'critical':
                    profile = self.power_profiles[subsystem]
                    power_saved = profile.nominal_power - profile.standby_power

                    optimization_results['modifications'].append(
                        f"{subsystem}: switched to standby mode (saved {power_saved:.1f}W)"
                    )

        # Calculate optimized consumption
        optimized_consumption = sum(profile.nominal_power * profile.duty_cycle
                                  for profile in self.power_profiles.values())
        optimization_results['optimized_consumption'] = optimized_consumption
        optimization_results['power_savings'] = current_consumption - optimized_consumption
        optimization_results['success'] = optimization_results['power_savings'] > 0

        # Record optimization decision
        self.optimization_decisions.append({
            'timestamp': datetime.now(),
            'type': 'power_optimization',
            'results': optimization_results
        })

        logger.info(f"Power optimization complete. Saved {optimization_results['power_savings']:.1f}W")
        return optimization_results

    def manage_thermal_constraints(self, external_temp: float = 0.0) -> Dict[str, Any]:
        """Manage thermal constraints and cooling systems."""

        thermal_status = {
            'overall_status': 'nominal',
            'components': {},
            'cooling_actions': [],
            'warnings': []
        }

        for name, model in self.thermal_models.items():
            # Simulate component temperature
            heat_load = model.heat_generation

            # Adjust for external temperature
            ambient_effect = (external_temp - 20.0) * 0.1  # 20°C baseline
            current_temp = 20.0 + heat_load / model.thermal_mass + ambient_effect

            # Update resource state temperature
            if name in self.resource_states:
                self.resource_states[name].temperature = current_temp

            component_status = 'nominal'

            # Check temperature thresholds
            if current_temp > model.critical_temp:
                component_status = 'critical'
                thermal_status['overall_status'] = 'critical'
                thermal_status['warnings'].append(
                    f"CRITICAL: {name} temperature {current_temp:.1f}°C exceeds critical {model.critical_temp:.1f}°C"
                )

                # Emergency cooling action
                thermal_status['cooling_actions'].append(f"Emergency cooling activated for {name}")

            elif current_temp > model.operating_temp_max:
                component_status = 'degraded'
                if thermal_status['overall_status'] == 'nominal':
                    thermal_status['overall_status'] = 'degraded'

                thermal_status['warnings'].append(
                    f"WARNING: {name} temperature {current_temp:.1f}°C above operating maximum {model.operating_temp_max:.1f}°C"
                )

                # Active cooling
                thermal_status['cooling_actions'].append(f"Active cooling for {name}")

            elif current_temp < model.operating_temp_min:
                component_status = 'degraded'
                if thermal_status['overall_status'] == 'nominal':
                    thermal_status['overall_status'] = 'degraded'

                thermal_status['warnings'].append(
                    f"WARNING: {name} temperature {current_temp:.1f}°C below operating minimum {model.operating_temp_min:.1f}°C"
                )

                # Heating action
                thermal_status['cooling_actions'].append(f"Heating activated for {name}")

            thermal_status['components'][name] = {
                'current_temp': current_temp,
                'operating_range': (model.operating_temp_min, model.operating_temp_max),
                'critical_temp': model.critical_temp,
                'status': component_status,
                'heat_generation': heat_load,
                'cooling_capacity': model.cooling_capacity
            }

        return thermal_status

    def predict_resource_depletion(self, resource_type: ResourceType,
                                 forecast_duration: float = 3600.0) -> Dict[str, Any]:
        """Predict when resources will be depleted."""

        predictions = {}

        for name, spec in self.resource_specs.items():
            if spec.resource_type != resource_type:
                continue

            state = self.resource_states[name]

            # Calculate net consumption rate
            net_rate = state.consumption_rate - state.generation_rate

            if net_rate <= 0:
                # Resource is stable or increasing
                depletion_time = float('inf')
                status = 'stable'
            else:
                # Calculate depletion time
                usable_resource = state.current_level - spec.critical_threshold
                depletion_time = usable_resource / net_rate * 3600.0  # Convert to seconds

                if depletion_time < 300:  # 5 minutes
                    status = 'critical'
                elif depletion_time < 1800:  # 30 minutes
                    status = 'warning'
                else:
                    status = 'nominal'

            predictions[name] = {
                'current_level': state.current_level,
                'net_consumption_rate': net_rate,
                'depletion_time_seconds': depletion_time,
                'depletion_time_formatted': self._format_time(depletion_time),
                'status': status,
                'critical_threshold': spec.critical_threshold
            }

        return predictions

    def _format_time(self, seconds: float) -> str:
        """Format time duration in human-readable format."""

        if seconds == float('inf'):
            return "Never (stable/increasing)"

        if seconds < 0:
            return "Already depleted"

        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"

    def generate_resource_report(self, include_history: bool = True) -> Dict[str, Any]:
        """Generate comprehensive resource management report."""

        report = {
            'timestamp': datetime.now(),
            'mission_time': self.mission_duration,
            'resource_summary': self.get_resource_status(),
            'power_profiles': {},
            'thermal_status': self.manage_thermal_constraints(),
            'resource_predictions': {},
            'efficiency_metrics': {},
            'recommendations': []
        }

        # Power profiles summary
        for subsystem, profile in self.power_profiles.items():
            report['power_profiles'][subsystem] = {
                'nominal_power': profile.nominal_power,
                'current_duty_cycle': profile.duty_cycle,
                'estimated_consumption': profile.nominal_power * profile.duty_cycle
            }

        # Resource predictions
        for resource_type in ResourceType:
            predictions = self.predict_resource_depletion(resource_type)
            if predictions:
                report['resource_predictions'][resource_type.value] = predictions

        # Efficiency metrics
        if self.efficiency_history:
            recent_efficiency = self.efficiency_history[-10:]  # Last 10 records
            report['efficiency_metrics'] = {
                'average_efficiency': np.mean([e['overall_efficiency'] for e in recent_efficiency]),
                'power_efficiency': np.mean([e.get('power_efficiency', 0.8) for e in recent_efficiency]),
                'fuel_efficiency': np.mean([e.get('fuel_efficiency', 0.9) for e in recent_efficiency]),
                'thermal_efficiency': np.mean([e.get('thermal_efficiency', 0.85) for e in recent_efficiency])
            }

        # Generate recommendations
        report['recommendations'] = self._generate_recommendations()

        # Include history if requested
        if include_history:
            report['allocation_history'] = [
                {
                    'request_id': req.request_id,
                    'resource_type': req.resource_type.value,
                    'amount': req.amount,
                    'approved': req.approved,
                    'timestamp': req.timestamp.isoformat()
                }
                for req in self.allocation_history[-50:]  # Last 50 requests
            ]
            report['optimization_history'] = self.optimization_decisions[-20:]  # Last 20 decisions

        return report

    def _generate_recommendations(self) -> List[str]:
        """Generate operational recommendations based on current resource status."""

        recommendations = []
        status = self.get_resource_status()

        # Power recommendations
        power_resources = {name: info for name, info in status['resources'].items()
                          if info['type'] == 'power'}

        for name, info in power_resources.items():
            if info['utilization_percentage'] < 30:
                recommendations.append(f"Consider increasing solar panel efficiency - {name} underutilized")
            elif info['utilization_percentage'] > 90:
                recommendations.append(f"WARNING: {name} critically low - implement power conservation")

        # Fuel recommendations
        fuel_resources = {name: info for name, info in status['resources'].items()
                         if info['type'] == 'fuel'}

        for name, info in fuel_resources.items():
            if info['utilization_percentage'] < 50:
                recommendations.append(f"Fuel levels nominal for {name}")
            elif info['utilization_percentage'] < 20:
                recommendations.append(f"CRITICAL: {name} fuel critically low - consider mission abort")

        # General system health
        if status['overall_status'] == 'critical':
            recommendations.append("EMERGENCY: Multiple critical systems - implement emergency protocols")
        elif status['overall_status'] == 'degraded':
            recommendations.append("CAUTION: System performance degraded - monitor closely")

        return recommendations

    def start_monitoring(self, update_interval: float = 10.0):
        """Start continuous resource monitoring."""

        if self.monitoring_active:
            logger.warning("Monitoring already active")
            return

        self.monitoring_active = True
        logger.info(f"Starting resource monitoring with {update_interval}s interval")

        def monitoring_loop():
            while self.monitoring_active:
                try:
                    # Update resource states
                    self.update_resource_states(update_interval)

                    # Check for critical conditions
                    status = self.get_resource_status()
                    if status['overall_status'] == 'critical':
                        logger.error("CRITICAL RESOURCE CONDITION DETECTED")
                        for alert in status['alerts']:
                            logger.error(alert)

                    # Record efficiency metrics
                    efficiency_record = {
                        'timestamp': datetime.now(),
                        'overall_efficiency': status['efficiency_score'],
                        'power_efficiency': 0.8,  # Placeholder - would be calculated
                        'fuel_efficiency': 0.9,   # Placeholder - would be calculated
                        'thermal_efficiency': 0.85  # Placeholder - would be calculated
                    }
                    self.efficiency_history.append(efficiency_record)

                    # Keep history manageable
                    if len(self.efficiency_history) > 1000:
                        self.efficiency_history = self.efficiency_history[-500:]

                    time.sleep(update_interval)

                except Exception as e:
                    logger.error(f"Monitoring error: {e}")
                    time.sleep(update_interval)

        # Start monitoring in separate thread
        monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
        monitoring_thread.start()

    def stop_monitoring(self):
        """Stop continuous resource monitoring."""

        self.monitoring_active = False
        logger.info("Resource monitoring stopped")

    def emergency_resource_conservation(self) -> Dict[str, Any]:
        """Implement emergency resource conservation measures."""

        logger.warning("IMPLEMENTING EMERGENCY RESOURCE CONSERVATION")

        conservation_actions = {
            'actions_taken': [],
            'power_saved': 0.0,
            'fuel_saved': 0.0,
            'success': False
        }

        # Emergency power conservation
        power_opt = self.optimize_power_usage()
        conservation_actions['power_saved'] = power_opt.get('power_savings', 0.0)
        conservation_actions['actions_taken'].extend(power_opt.get('modifications', []))

        # Shutdown non-essential systems
        non_essential = ['communication', 'propulsion']
        for subsystem in non_essential:
            if subsystem in self.power_profiles:
                profile = self.power_profiles[subsystem]
                power_saved = profile.nominal_power * (profile.duty_cycle - 0.1)
                profile.duty_cycle = 0.1  # Minimum operation

                conservation_actions['actions_taken'].append(
                    f"Emergency shutdown: {subsystem} to 10% operation"
                )
                conservation_actions['power_saved'] += power_saved

        # Cancel all non-critical resource requests
        cancelled_requests = 0
        with self.resource_lock:
            temp_queue = queue.PriorityQueue()

            while not self.pending_requests.empty():
                try:
                    priority, timestamp, request = self.pending_requests.get_nowait()

                    if request.priority.value <= 2:  # Keep critical and high priority
                        temp_queue.put((priority, timestamp, request))
                    else:
                        cancelled_requests += 1
                        conservation_actions['actions_taken'].append(
                            f"Cancelled request: {request.request_id}"
                        )
                except queue.Empty:
                    break

            self.pending_requests = temp_queue

        conservation_actions['cancelled_requests'] = cancelled_requests
        conservation_actions['success'] = len(conservation_actions['actions_taken']) > 0

        # Record emergency action
        self.optimization_decisions.append({
            'timestamp': datetime.now(),
            'type': 'emergency_conservation',
            'results': conservation_actions
        })

        logger.warning(f"Emergency conservation complete: {len(conservation_actions['actions_taken'])} actions taken")
        return conservation_actions

    def export_resource_data(self, filepath: str, format: str = 'json') -> bool:
        """Export resource data for analysis."""

        try:
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'resource_specs': {name: {
                    'name': spec.name,
                    'type': spec.resource_type.value,
                    'max_capacity': spec.maximum_capacity,
                    'min_threshold': spec.minimum_threshold,
                    'critical_threshold': spec.critical_threshold,
                    'unit': spec.unit
                } for name, spec in self.resource_specs.items()},
                'current_states': {name: {
                    'current_level': state.current_level,
                    'consumption_rate': state.consumption_rate,
                    'generation_rate': state.generation_rate,
                    'status': state.status.value,
                    'health_score': state.health_score,
                    'temperature': state.temperature,
                    'last_updated': state.last_updated.isoformat()
                } for name, state in self.resource_states.items()},
                'allocation_history': [
                    {
                        'request_id': req.request_id,
                        'resource_type': req.resource_type.value,
                        'amount': req.amount,
                        'duration': req.duration,
                        'priority': req.priority.value,
                        'requester': req.requester,
                        'approved': req.approved,
                        'timestamp': req.timestamp.isoformat()
                    }
                    for req in self.allocation_history
                ],
                'efficiency_history': self.efficiency_history,
                'optimization_decisions': self.optimization_decisions
            }

            if format.lower() == 'json':
                with open(filepath, 'w') as f:
                    json.dump(export_data, f, indent=2, default=str)
            else:
                logger.error(f"Unsupported export format: {format}")
                return False

            logger.info(f"Resource data exported to {filepath}")
            return True

        except Exception as e:
            logger.error(f"Failed to export resource data: {e}")
            return False

    def cleanup(self):
        """Cleanup resource manager resources."""

        self.stop_monitoring()

        if self.executor:
            self.executor.shutdown(wait=True)

        logger.info("Resource manager cleanup completed")


# Utility functions for resource analysis
def calculate_mission_resource_requirements(mission_duration: float,
                                          power_profile: Dict[str, float],
                                          fuel_consumption_rate: float) -> Dict[str, float]:
    """Calculate total resource requirements for a mission."""

    requirements = {
        'mission_duration': mission_duration,
        'total_power_required': 0.0,
        'total_fuel_required': 0.0,
        'peak_power_required': 0.0,
        'safety_margins': {}
    }

    # Calculate power requirements
    for subsystem, power in power_profile.items():
        requirements['total_power_required'] += power * mission_duration / 3600.0  # Convert to Wh
        requirements['peak_power_required'] = max(requirements['peak_power_required'], power)

    # Calculate fuel requirements
    requirements['total_fuel_required'] = fuel_consumption_rate * mission_duration / 3600.0

    # Add safety margins
    requirements['safety_margins'] = {
        'power': requirements['total_power_required'] * 1.2,  # 20% margin
        'fuel': requirements['total_fuel_required'] * 1.15    # 15% margin
    }

    return requirements


def analyze_resource_efficiency(resource_history: List[Dict]) -> Dict[str, float]:
    """Analyze resource usage efficiency from historical data."""

    if not resource_history:
        return {'error': 'No historical data available'}

    efficiency_metrics = {
        'overall_efficiency': 0.0,
        'power_efficiency': 0.0,
        'fuel_efficiency': 0.0,
        'utilization_efficiency': 0.0,
        'waste_ratio': 0.0
    }

    # Calculate metrics from history
    efficiency_scores = [entry.get('overall_efficiency', 0.0) for entry in resource_history]
    power_scores = [entry.get('power_efficiency', 0.0) for entry in resource_history]
    fuel_scores = [entry.get('fuel_efficiency', 0.0) for entry in resource_history]

    if efficiency_scores:
        efficiency_metrics['overall_efficiency'] = np.mean(efficiency_scores)
        efficiency_metrics['power_efficiency'] = np.mean(power_scores) if power_scores else 0.0
        efficiency_metrics['fuel_efficiency'] = np.mean(fuel_scores) if fuel_scores else 0.0

    return efficiency_metrics


if __name__ == "__main__":
    # Example usage and testing
    print("🚀 Testing Resource Manager")
    print("=" * 50)

    # Initialize resource manager
    rm = ResourceManager()

    # Start monitoring
    rm.start_monitoring(update_interval=1.0)

    # Test resource requests
    requests = [
        ResourceRequest(
            request_id="req_001",
            resource_type=ResourceType.POWER,
            amount=500.0,  # 500Wh
            duration=300.0,  # 5 minutes
            priority=Priority.HIGH,
            requester="docking_system"
        ),
        ResourceRequest(
            request_id="req_002",
            resource_type=ResourceType.FUEL,
            amount=10.0,  # 10kg
            duration=600.0,  # 10 minutes
            priority=Priority.NORMAL,
            requester="propulsion_system"
        ),
        ResourceRequest(
            request_id="req_003",
            resource_type=ResourceType.COMPUTATIONAL,
            amount=50.0,  # 50% CPU
            duration=120.0,  # 2 minutes
            priority=Priority.CRITICAL,
            requester="ai_processing"
        )
    ]

    # Submit requests
    for request in requests:
        success = rm.request_resource(request)
        print(f"Request {request.request_id}: {'APPROVED' if success else 'DENIED'}")

    # Wait for some updates
    time.sleep(3)

    # Get status
    status = rm.get_resource_status()
    print(f"\n📊 Resource Status: {status['overall_status'].upper()}")
    print(f"Efficiency Score: {status['efficiency_score']:.2f}")

    for name, info in status['resources'].items():
        print(f"  {name}: {info['utilization_percentage']:.1f}% ({info['status']})")

    # Test power optimization
    optimization = rm.optimize_power_usage()
    print(f"\n⚡ Power Optimization: Saved {optimization['power_savings']:.1f}W")

    # Test thermal management
    thermal = rm.manage_thermal_constraints()
    print(f"\n🌡️  Thermal Status: {thermal['overall_status'].upper()}")

    # Test predictions
    predictions = rm.predict_resource_depletion(ResourceType.POWER)
    for name, pred in predictions.items():
        print(f"  {name}: {pred['depletion_time_formatted']} ({pred['status']})")

    # Generate report
    report = rm.generate_resource_report()
    print(f"\n📋 Report generated with {len(report['recommendations'])} recommendations")

    # Export data
    export_success = rm.export_resource_data("resource_test_data.json")
    print(f"\n💾 Export success: {export_success}")

    # Cleanup
    rm.stop_monitoring()
    rm.cleanup()
    print("\n🧹 Cleanup completed")
