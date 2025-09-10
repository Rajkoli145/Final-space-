#!/usr/bin/env python3
"""
Universal Simulation Platform Adapter for Spacecraft Docking AI

This module provides a universal adapter that can interface with multiple
simulation platforms including Basilisk, Orbiter, and custom simulators.
It provides platform abstraction, automatic detection, and seamless data translation.

Part of Phase 6: Integration & Testing
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, Union, List, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import json
import time

from .base_interface import (
    SpacecraftAction, SpacecraftObservation, SimulationConfig,
    BaseSimulatorInterface
)


class SimulationPlatform(Enum):
    """Enumeration of supported simulation platforms."""
    MOCK = "mock"
    BASILISK = "basilisk"
    ORBITER = "orbiter"
    UNITY = "unity"
    GAZEBO = "gazebo"
    CUSTOM = "custom"
    AUTO_DETECT = "auto_detect"


@dataclass
class PlatformCapabilities:
    """Describes capabilities of a simulation platform."""
    name: str
    supports_real_time: bool
    supports_graphics: bool
    supports_physics: bool
    supports_telemetry: bool
    max_time_acceleration: float
    coordinate_systems: List[str]
    supported_scenarios: List[str]


@dataclass
class DataTranslationConfig:
    """Configuration for data translation between platforms."""
    position_scale: float = 1.0
    velocity_scale: float = 1.0
    acceleration_scale: float = 1.0
    angular_scale: float = 1.0
    force_scale: float = 1.0
    coordinate_transform: Optional[np.ndarray] = None
    time_scale: float = 1.0


class PlatformAdapter(ABC):
    """Abstract base class for platform-specific adapters."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.logger = logging.getLogger(f"{self.__class__.__name__}")
        self.is_initialized = False
        self.capabilities = self.get_capabilities()

    @abstractmethod
    def get_capabilities(self) -> PlatformCapabilities:
        """Return platform capabilities."""
        pass

    @abstractmethod
    def initialize_platform(self, scenario_config: Dict[str, Any]) -> bool:
        """Initialize the simulation platform."""
        pass

    @abstractmethod
    def reset_simulation(self) -> SpacecraftObservation:
        """Reset the simulation to initial state."""
        pass

    @abstractmethod
    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, Dict[str, Any]]:
        """Execute one simulation step."""
        pass

    @abstractmethod
    def close_platform(self):
        """Clean up and close the platform."""
        pass

    @abstractmethod
    def translate_action(self, action: SpacecraftAction) -> Any:
        """Translate universal action to platform-specific format."""
        pass

    @abstractmethod
    def translate_observation(self, platform_obs: Any) -> SpacecraftObservation:
        """Translate platform-specific observation to universal format."""
        pass


class MockPlatformAdapter(PlatformAdapter):
    """Adapter for mock simulation platform."""

    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        from .mock_simulator import MockSimulatorInterface
        self.simulator = MockSimulatorInterface(config)

    def get_capabilities(self) -> PlatformCapabilities:
        return PlatformCapabilities(
            name="Mock Simulator",
            supports_real_time=True,
            supports_graphics=False,
            supports_physics=True,
            supports_telemetry=True,
            max_time_acceleration=100.0,
            coordinate_systems=["ECI", "LVLH"],
            supported_scenarios=["basic", "intermediate", "advanced", "deep_space"]
        )

    def initialize_platform(self, scenario_config: Dict[str, Any]) -> bool:
        return self.simulator.initialize_simulation(scenario_config)

    def reset_simulation(self) -> SpacecraftObservation:
        return self.simulator.reset_simulation()

    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, Dict[str, Any]]:
        return self.simulator.step_simulation(action)

    def close_platform(self):
        self.simulator.close_simulation()

    def translate_action(self, action: SpacecraftAction) -> SpacecraftAction:
        return action  # No translation needed for mock

    def translate_observation(self, platform_obs: SpacecraftObservation) -> SpacecraftObservation:
        return platform_obs  # No translation needed for mock


class BasiliskPlatformAdapter(PlatformAdapter):
    """Adapter for NASA Basilisk simulation platform."""

    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.sim = None
        self.dynamics_module = None
        self.translation_config = DataTranslationConfig(
            position_scale=1000.0,  # Basilisk uses km, we use m
            velocity_scale=1000.0,
            coordinate_transform=np.eye(3)  # May need rotation matrix
        )

    def get_capabilities(self) -> PlatformCapabilities:
        return PlatformCapabilities(
            name="NASA Basilisk",
            supports_real_time=True,
            supports_graphics=True,
            supports_physics=True,
            supports_telemetry=True,
            max_time_acceleration=1000.0,
            coordinate_systems=["ECI", "Hill", "Planet"],
            supported_scenarios=["basic", "intermediate", "advanced", "deep_space", "multi_body"]
        )

    def initialize_platform(self, scenario_config: Dict[str, Any]) -> bool:
        try:
            # Import Basilisk modules
            from Basilisk.utilities import SimulationBaseClass
            from Basilisk.simulation import spacecraft

            # Create simulation
            self.sim = SimulationBaseClass.SimBaseClass()

            # Create spacecraft dynamics
            self.dynamics_module = spacecraft.Spacecraft()
            self.dynamics_module.ModelTag = "SpacecraftDynamics"

            # Configure initial conditions from scenario
            self._configure_initial_conditions(scenario_config)

            # Add modules to simulation
            self.sim.AddModelToTask("spacecraftTask", self.dynamics_module)

            self.is_initialized = True
            self.logger.info("Basilisk platform initialized successfully")
            return True

        except ImportError:
            self.logger.warning("Basilisk not available, falling back to mock simulation")
            return False
        except Exception as e:
            self.logger.error(f"Failed to initialize Basilisk: {e}")
            return False

    def _configure_initial_conditions(self, scenario_config: Dict[str, Any]):
        """Configure Basilisk initial conditions."""
        # Set initial position (convert from meters to km)
        initial_pos = scenario_config.get('initial_position', [100.0, 0.0, 0.0])
        initial_pos_km = [pos / 1000.0 for pos in initial_pos]

        # Set initial velocity
        initial_vel = scenario_config.get('initial_velocity', [0.0, 0.0, 0.0])
        initial_vel_km_s = [vel / 1000.0 for vel in initial_vel]

        # Configure spacecraft mass and inertia
        mass = scenario_config.get('spacecraft_mass', 1000.0)

        # Set parameters in Basilisk
        # Note: Actual Basilisk API calls would go here
        self.logger.info(f"Configured initial conditions: pos={initial_pos_km}, vel={initial_vel_km_s}, mass={mass}")

    def reset_simulation(self) -> SpacecraftObservation:
        if not self.is_initialized:
            raise RuntimeError("Platform not initialized")

        try:
            # Reset Basilisk simulation
            self.sim.ResetTask("spacecraftTask")

            # Get initial observation
            return self._get_current_observation()

        except Exception as e:
            self.logger.error(f"Failed to reset Basilisk simulation: {e}")
            raise

    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, Dict[str, Any]]:
        if not self.is_initialized:
            raise RuntimeError("Platform not initialized")

        try:
            # Translate and apply action
            basilisk_action = self.translate_action(action)
            self._apply_action(basilisk_action)

            # Step simulation
            self.sim.ConfigureStopTime(self.config.timestep)
            self.sim.ExecuteSimulation()

            # Get observation
            obs = self._get_current_observation()

            # Calculate reward and check termination
            reward = self._calculate_reward(obs, action)
            done = self._check_termination(obs)
            info = self._get_info(obs)

            return obs, reward, done, info

        except Exception as e:
            self.logger.error(f"Failed to step Basilisk simulation: {e}")
            raise

    def _apply_action(self, action: Any):
        """Apply action to Basilisk simulation."""
        # Apply thrust and torque commands to spacecraft
        # Note: Actual Basilisk API calls would go here
        pass

    def _get_current_observation(self) -> SpacecraftObservation:
        """Get current observation from Basilisk."""
        # Extract state from Basilisk simulation
        # Note: Actual Basilisk API calls would go here

        # Placeholder observation
        return SpacecraftObservation(
            relative_position=np.array([50.0, 0.0, 0.0]),
            relative_velocity=np.array([0.0, 0.0, 0.0]),
            relative_orientation=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.0, 0.0, 0.0]),
            distance_to_target=50.0,
            fuel_level=1.0,
            communication_delay=0.0,
            radiation_level=0.0
        )

    def _calculate_reward(self, obs: SpacecraftObservation, action: SpacecraftAction) -> float:
        """Calculate reward for current state."""
        # Implement Basilisk-specific reward calculation
        return -obs.distance_to_target * 0.01

    def _check_termination(self, obs: SpacecraftObservation) -> bool:
        """Check if simulation should terminate."""
        return obs.distance_to_target < 1.0 or obs.distance_to_target > 1000.0

    def _get_info(self, obs: SpacecraftObservation) -> Dict[str, Any]:
        """Get additional information."""
        return {
            'distance_to_target': obs.distance_to_target,
            'fuel_level': obs.fuel_level,
            'platform': 'basilisk'
        }

    def close_platform(self):
        if self.sim:
            # Clean up Basilisk simulation
            pass
        self.is_initialized = False

    def translate_action(self, action: SpacecraftAction) -> Dict[str, Any]:
        """Translate universal action to Basilisk format."""
        # Apply scaling and coordinate transformations
        thrust_scaled = action.thrust_command * self.translation_config.force_scale
        torque_scaled = action.torque_command * self.translation_config.force_scale

        return {
            'thrust': thrust_scaled.tolist(),
            'torque': torque_scaled.tolist(),
            'timestamp': time.time()
        }

    def translate_observation(self, basilisk_obs: Dict[str, Any]) -> SpacecraftObservation:
        """Translate Basilisk observation to universal format."""
        # Apply scaling and coordinate transformations
        position = np.array(basilisk_obs.get('position', [0, 0, 0])) * self.translation_config.position_scale
        velocity = np.array(basilisk_obs.get('velocity', [0, 0, 0])) * self.translation_config.velocity_scale

        return SpacecraftObservation(
            relative_position=position,
            relative_velocity=velocity,
            relative_orientation=np.array(basilisk_obs.get('orientation', [0, 0, 0])),
            angular_velocity=np.array(basilisk_obs.get('angular_velocity', [0, 0, 0])),
            distance_to_target=np.linalg.norm(position),
            fuel_level=basilisk_obs.get('fuel_level', 1.0),
            communication_delay=basilisk_obs.get('comm_delay', 0.0),
            radiation_level=basilisk_obs.get('radiation', 0.0)
        )


class OrbiterPlatformAdapter(PlatformAdapter):
    """Adapter for Orbiter Space Flight Simulator."""

    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.orbiter_interface = None

    def get_capabilities(self) -> PlatformCapabilities:
        return PlatformCapabilities(
            name="Orbiter Space Flight Simulator",
            supports_real_time=True,
            supports_graphics=True,
            supports_physics=True,
            supports_telemetry=True,
            max_time_acceleration=100000.0,
            coordinate_systems=["ECI", "Orbital", "Local"],
            supported_scenarios=["basic", "intermediate", "advanced", "orbital", "interplanetary"]
        )

    def initialize_platform(self, scenario_config: Dict[str, Any]) -> bool:
        try:
            # Initialize Orbiter interface
            # Note: This would require Orbiter SDK integration
            self.logger.info("Orbiter platform initialized (mock)")
            self.is_initialized = True
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize Orbiter: {e}")
            return False

    def reset_simulation(self) -> SpacecraftObservation:
        # Implement Orbiter reset
        return SpacecraftObservation(
            relative_position=np.array([100.0, 0.0, 0.0]),
            relative_velocity=np.array([0.0, 0.0, 0.0]),
            relative_orientation=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.0, 0.0, 0.0]),
            distance_to_target=100.0,
            fuel_level=1.0,
            communication_delay=0.0,
            radiation_level=0.0
        )

    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, Dict[str, Any]]:
        # Implement Orbiter step
        obs = self.reset_simulation()  # Placeholder
        reward = -obs.distance_to_target * 0.01
        done = False
        info = {'platform': 'orbiter'}
        return obs, reward, done, info

    def close_platform(self):
        self.is_initialized = False

    def translate_action(self, action: SpacecraftAction) -> Dict[str, Any]:
        return {
            'main_engine': np.linalg.norm(action.thrust_command),
            'rcs_translation': action.thrust_command.tolist(),
            'rcs_rotation': action.torque_command.tolist()
        }

    def translate_observation(self, orbiter_obs: Dict[str, Any]) -> SpacecraftObservation:
        return SpacecraftObservation(
            relative_position=np.array(orbiter_obs.get('position', [0, 0, 0])),
            relative_velocity=np.array(orbiter_obs.get('velocity', [0, 0, 0])),
            relative_orientation=np.array(orbiter_obs.get('orientation', [0, 0, 0])),
            angular_velocity=np.array(orbiter_obs.get('angular_velocity', [0, 0, 0])),
            distance_to_target=100.0,
            fuel_level=1.0,
            communication_delay=0.0,
            radiation_level=0.0
        )


class UniversalSimulationAdapter:
    """Universal adapter that can work with multiple simulation platforms."""

    def __init__(self,
                 platform: Union[SimulationPlatform, str] = SimulationPlatform.AUTO_DETECT,
                 config: Optional[SimulationConfig] = None,
                 fallback_platform: SimulationPlatform = SimulationPlatform.MOCK):

        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config or SimulationConfig()
        self.fallback_platform = fallback_platform

        # Initialize platform
        if isinstance(platform, str):
            platform = SimulationPlatform(platform)

        self.target_platform = platform
        self.current_platform = None
        self.adapter = None

        # Platform detection and initialization
        self._initialize_platform()

    def _initialize_platform(self):
        """Initialize the appropriate platform adapter."""
        if self.target_platform == SimulationPlatform.AUTO_DETECT:
            self.current_platform = self._detect_available_platform()
        else:
            self.current_platform = self.target_platform

        # Create appropriate adapter
        adapter_map = {
            SimulationPlatform.MOCK: MockPlatformAdapter,
            SimulationPlatform.BASILISK: BasiliskPlatformAdapter,
            SimulationPlatform.ORBITER: OrbiterPlatformAdapter,
        }

        adapter_class = adapter_map.get(self.current_platform)
        if adapter_class is None:
            self.logger.warning(f"Platform {self.current_platform} not supported, using mock")
            self.current_platform = SimulationPlatform.MOCK
            adapter_class = MockPlatformAdapter

        try:
            self.adapter = adapter_class(self.config)
            self.logger.info(f"Initialized adapter for platform: {self.current_platform.value}")
        except Exception as e:
            self.logger.error(f"Failed to initialize {self.current_platform.value}: {e}")
            if self.current_platform != self.fallback_platform:
                self.logger.info(f"Falling back to {self.fallback_platform.value}")
                self.current_platform = self.fallback_platform
                self.adapter = adapter_map[self.fallback_platform](self.config)
            else:
                raise

    def _detect_available_platform(self) -> SimulationPlatform:
        """Detect which simulation platform is available."""
        detection_order = [
            (SimulationPlatform.BASILISK, self._check_basilisk),
            (SimulationPlatform.ORBITER, self._check_orbiter),
            (SimulationPlatform.MOCK, lambda: True)  # Always available
        ]

        for platform, check_func in detection_order:
            try:
                if check_func():
                    self.logger.info(f"Detected available platform: {platform.value}")
                    return platform
            except Exception as e:
                self.logger.debug(f"Platform {platform.value} not available: {e}")
                continue

        return SimulationPlatform.MOCK

    def _check_basilisk(self) -> bool:
        """Check if Basilisk is available."""
        try:
            import Basilisk
            return True
        except ImportError:
            return False

    def _check_orbiter(self) -> bool:
        """Check if Orbiter is available."""
        # Check for Orbiter installation or API
        return False  # Not implemented yet

    def get_platform_info(self) -> Dict[str, Any]:
        """Get information about the current platform."""
        capabilities = self.adapter.capabilities
        return {
            'platform': self.current_platform.value,
            'capabilities': {
                'name': capabilities.name,
                'real_time': capabilities.supports_real_time,
                'graphics': capabilities.supports_graphics,
                'physics': capabilities.supports_physics,
                'telemetry': capabilities.supports_telemetry,
                'max_acceleration': capabilities.max_time_acceleration,
                'coordinate_systems': capabilities.coordinate_systems,
                'scenarios': capabilities.supported_scenarios
            },
            'config': {
                'timestep': self.config.timestep,
                'max_episode_steps': self.config.max_episode_steps
            }
        }

    def initialize_simulation(self, scenario_config: Dict[str, Any]) -> bool:
        """Initialize the simulation with given scenario."""
        try:
            return self.adapter.initialize_platform(scenario_config)
        except Exception as e:
            self.logger.error(f"Failed to initialize simulation: {e}")
            return False

    def reset_simulation(self) -> SpacecraftObservation:
        """Reset the simulation to initial state."""
        return self.adapter.reset_simulation()

    def step_simulation(self, action: SpacecraftAction) -> Tuple[SpacecraftObservation, float, bool, Dict[str, Any]]:
        """Execute one simulation step."""
        return self.adapter.step_simulation(action)

    def close_simulation(self):
        """Close the simulation and clean up."""
        if self.adapter:
            self.adapter.close_platform()

    def supports_feature(self, feature: str) -> bool:
        """Check if current platform supports a specific feature."""
        capabilities = self.adapter.capabilities
        feature_map = {
            'real_time': capabilities.supports_real_time,
            'graphics': capabilities.supports_graphics,
            'physics': capabilities.supports_physics,
            'telemetry': capabilities.supports_telemetry
        }
        return feature_map.get(feature, False)

    def get_supported_scenarios(self) -> List[str]:
        """Get list of scenarios supported by current platform."""
        return self.adapter.capabilities.supported_scenarios

    def benchmark_performance(self, num_steps: int = 1000) -> Dict[str, float]:
        """Benchmark simulation performance."""
        self.logger.info(f"Benchmarking platform performance ({num_steps} steps)")

        # Initialize with default scenario
        self.initialize_simulation({})
        obs = self.reset_simulation()

        start_time = time.time()

        for _ in range(num_steps):
            action = SpacecraftAction(
                thrust_command=np.array([0.1, 0, 0]),
                torque_command=np.array([0, 0, 0])
            )
            obs, reward, done, info = self.step_simulation(action)

            if done:
                obs = self.reset_simulation()

        end_time = time.time()
        total_time = end_time - start_time

        results = {
            'total_time': total_time,
            'steps_per_second': num_steps / total_time,
            'avg_step_time': total_time / num_steps * 1000,  # milliseconds
            'platform': self.current_platform.value
        }

        self.logger.info(f"Benchmark results: {results}")
        return results


def create_universal_adapter(platform: Union[str, SimulationPlatform] = "auto_detect",
                           config: Optional[Dict[str, Any]] = None) -> UniversalSimulationAdapter:
    """Factory function to create a universal simulation adapter."""
    sim_config = SimulationConfig()

    if config:
        for key, value in config.items():
            if hasattr(sim_config, key):
                setattr(sim_config, key, value)

    return UniversalSimulationAdapter(platform, sim_config)


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test universal adapter
    adapter = create_universal_adapter("auto_detect")

    print("Platform Info:")
    info = adapter.get_platform_info()
    print(json.dumps(info, indent=2))

    # Test simulation
    print("\nTesting simulation...")
    adapter.initialize_simulation({})
    obs = adapter.reset_simulation()

    for i in range(5):
        action = SpacecraftAction(
            thrust_command=np.array([0.1, 0, 0]),
            torque_command=np.array([0, 0, 0])
        )
        obs, reward, done, info = adapter.step_simulation(action)
        print(f"Step {i}: distance={obs.distance_to_target:.2f}, reward={reward:.2f}")

        if done:
            break

    # Benchmark
    print("\nBenchmarking...")
    benchmark_results = adapter.benchmark_performance(100)
    print(f"Performance: {benchmark_results['steps_per_second']:.1f} steps/sec")

    adapter.close_simulation()
    print("Universal adapter test completed!")
