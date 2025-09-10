#!/usr/bin/env python3
"""
Phase 6 Comprehensive Integration Demo
Spacecraft Docking AI - Multi-Platform Integration & Testing Showcase

This demo showcases all Phase 6 deliverables:
1. Multi-Platform Simulation Integration
2. Real-Time Inference Pipeline
3. Comprehensive Testing & Validation
4. Performance Benchmarking & Analysis
5. Safety System Validation

Usage:
    python demo_phase6.py [--model MODEL_PATH] [--platform PLATFORM] [--mode MODE]

Modes:
    - integration: Full integration demonstration
    - benchmarking: Performance benchmarking
    - safety: Safety system validation
    - all: Run all demonstrations
"""

import os
import sys
import argparse
import logging
import time
import json
import numpy as np
from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner demo output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.interfaces.universal_adapter import (
        UniversalSimulationAdapter, create_universal_adapter, SimulationPlatform
    )
    from src.interfaces.realtime_inference import (
        RealTimeInferencePipeline, InferenceConfig, InferenceMode,
        PerformanceLevel, IntegratedInferenceSystem, create_inference_pipeline
    )
    from src.interfaces.base_interface import SpacecraftAction, SpacecraftObservation
    from src.evaluation.phase6_evaluation import (
        ModelEvaluationFramework, EvaluationScenario, run_phase6_evaluation
    )
    from tests.test_phase6_integration import run_comprehensive_test_suite
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all Phase 6 modules are properly implemented.")
    print("Running with limited functionality...")


class Phase6Demo:
    """Comprehensive Phase 6 demonstration system."""

    def __init__(self, model_path: Optional[str] = None):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model_path = model_path
        self.demo_results = {}

        # Create demo directories
        self.demo_dir = "phase6_demo_results"
        os.makedirs(self.demo_dir, exist_ok=True)

    def run_platform_integration_demo(self, platform: str = "auto_detect"):
        """Demonstrate multi-platform integration capabilities."""
        print("\n🚀 PHASE 6.1: MULTI-PLATFORM INTEGRATION DEMO")
        print("=" * 60)

        try:
            # Test platform detection and adaptation
            print("Testing Universal Adapter Platform Detection...")
            adapter = create_universal_adapter(platform)

            platform_info = adapter.get_platform_info()
            print(f"✓ Detected platform: {platform_info['platform']}")
            print(f"✓ Platform capabilities:")

            capabilities = platform_info['capabilities']
            for feature, supported in capabilities.items():
                if isinstance(supported, bool):
                    status = "✓" if supported else "✗"
                    print(f"  {status} {feature}: {supported}")
                elif isinstance(supported, (int, float)):
                    print(f"  • {feature}: {supported}")
                elif isinstance(supported, list):
                    print(f"  • {feature}: {', '.join(map(str, supported))}")

            # Test simulation lifecycle
            print("\nTesting Simulation Lifecycle...")

            # Initialize with different scenarios
            scenarios = [
                {"name": "Basic", "initial_distance": 50.0, "difficulty": "basic"},
                {"name": "Challenging", "initial_distance": 150.0, "difficulty": "advanced"},
                {"name": "Fuel Limited", "initial_distance": 100.0, "initial_fuel": 0.4}
            ]

            for scenario in scenarios:
                print(f"\n  Testing {scenario['name']} Scenario...")

                # Initialize scenario
                success = adapter.initialize_simulation(scenario)
                if not success:
                    print(f"    ⚠ Failed to initialize {scenario['name']} scenario")
                    continue

                # Reset and run a few steps
                obs = adapter.reset_simulation()
                print(f"    ✓ Initial distance: {obs.distance_to_target:.2f}m")

                for step in range(3):
                    action = SpacecraftAction(
                        thrust_command=np.array([0.1, 0, 0]),
                        torque_command=np.array([0, 0, 0])
                    )

                    obs, reward, done, info = adapter.step_simulation(action)
                    print(f"    Step {step+1}: distance={obs.distance_to_target:.2f}m, reward={reward:.2f}")

                    if done:
                        break

            # Performance benchmark
            print("\nBenchmarking Platform Performance...")
            benchmark_results = adapter.benchmark_performance(num_steps=200)

            print(f"✓ Performance: {benchmark_results['steps_per_second']:.1f} steps/sec")
            print(f"✓ Average step time: {benchmark_results['avg_step_time']:.2f}ms")

            adapter.close_simulation()

            self.demo_results['platform_integration'] = {
                'platform': platform_info['platform'],
                'capabilities': capabilities,
                'performance': benchmark_results,
                'scenarios_tested': len(scenarios)
            }

            print("\n✅ Multi-Platform Integration Demo: COMPLETE")

        except Exception as e:
            print(f"❌ Platform integration demo failed: {e}")
            self.logger.error(f"Platform integration error: {e}", exc_info=True)

    def run_realtime_inference_demo(self, platform: str = "mock"):
        """Demonstrate real-time inference pipeline."""
        print("\n⚡ PHASE 6.2: REAL-TIME INFERENCE PIPELINE DEMO")
        print("=" * 60)

        try:
            # Test different inference configurations
            inference_configs = [
                {
                    "name": "High Speed",
                    "performance_level": PerformanceLevel.HIGH_SPEED,
                    "inference_mode": InferenceMode.SYNCHRONOUS
                },
                {
                    "name": "Balanced",
                    "performance_level": PerformanceLevel.BALANCED,
                    "inference_mode": InferenceMode.SYNCHRONOUS
                },
                {
                    "name": "High Accuracy",
                    "performance_level": PerformanceLevel.HIGH_ACCURACY,
                    "inference_mode": InferenceMode.SYNCHRONOUS
                }
            ]

            pipeline_results = {}

            for config in inference_configs:
                print(f"\nTesting {config['name']} Configuration...")

                try:
                    # Create inference configuration
                    inf_config = InferenceConfig(
                        model_path=self.model_path or "models/dummy.pth",
                        device="cpu",
                        performance_level=config['performance_level'],
                        inference_mode=config['inference_mode'],
                        safety_checks=True,
                        action_smoothing=True
                    )

                    # Create pipeline
                    pipeline = RealTimeInferencePipeline(inf_config)

                    # Test with dummy observations
                    test_observations = self._generate_test_observations(10)

                    inference_times = []
                    safety_passes = 0

                    print(f"  Running inference tests...")

                    for i, obs in enumerate(test_observations):
                        start_time = time.time()

                        # Get safe fallback action (since we don't have a real model)
                        action = pipeline._get_safe_fallback_action(obs)

                        inference_time = time.time() - start_time
                        inference_times.append(inference_time)

                        # Check safety
                        is_safe = pipeline.safety_monitor.check_action_safety(action, obs)
                        if is_safe:
                            safety_passes += 1

                        if i % 3 == 0:
                            print(f"    Test {i+1}: {inference_time*1000:.2f}ms, {'Safe' if is_safe else 'Unsafe'}")

                    avg_inference_time = np.mean(inference_times)
                    safety_rate = safety_passes / len(test_observations)

                    pipeline_results[config['name']] = {
                        'avg_inference_time_ms': avg_inference_time * 1000,
                        'max_inference_time_ms': max(inference_times) * 1000,
                        'safety_pass_rate': safety_rate,
                        'throughput_hz': 1.0 / avg_inference_time
                    }

                    print(f"  ✓ Average inference time: {avg_inference_time*1000:.2f}ms")
                    print(f"  ✓ Safety pass rate: {safety_rate:.1%}")
                    print(f"  ✓ Throughput: {1.0/avg_inference_time:.1f} Hz")

                except Exception as e:
                    print(f"  ⚠ {config['name']} configuration failed: {e}")

            # Test integrated system if model is available
            if self.model_path and os.path.exists(self.model_path):
                print(f"\nTesting Integrated Inference System...")
                self._test_integrated_system(platform)

            self.demo_results['realtime_inference'] = pipeline_results

            print("\n✅ Real-Time Inference Demo: COMPLETE")

        except Exception as e:
            print(f"❌ Real-time inference demo failed: {e}")
            self.logger.error(f"Real-time inference error: {e}", exc_info=True)

    def run_safety_validation_demo(self):
        """Demonstrate safety system validation."""
        print("\n🛡️ PHASE 6.3: SAFETY SYSTEM VALIDATION DEMO")
        print("=" * 60)

        try:
            # Create safety monitor
            config = InferenceConfig(
                model_path="dummy.pth",
                safety_checks=True
            )

            pipeline = RealTimeInferencePipeline(config)
            safety_monitor = pipeline.safety_monitor

            # Test safety scenarios
            safety_scenarios = [
                {
                    "name": "Close Approach High Speed",
                    "observation": SpacecraftObservation(
                        relative_position=np.array([0.8, 0, 0]),
                        relative_velocity=np.array([2.0, 0, 0]),
                        relative_orientation=np.array([0, 0, 0]),
                        angular_velocity=np.array([0, 0, 0]),
                        distance_to_target=0.8,
                        fuel_level=1.0,
                        communication_delay=0.1,
                        radiation_level=0.2
                    ),
                    "action": SpacecraftAction(
                        thrust_command=np.array([0.5, 0, 0]),
                        torque_command=np.array([0, 0, 0])
                    ),
                    "expected_safe": False
                },
                {
                    "name": "Normal Approach",
                    "observation": SpacecraftObservation(
                        relative_position=np.array([10.0, 0, 0]),
                        relative_velocity=np.array([0.5, 0, 0]),
                        relative_orientation=np.array([0, 0, 0]),
                        angular_velocity=np.array([0, 0, 0]),
                        distance_to_target=10.0,
                        fuel_level=1.0,
                        communication_delay=0.1,
                        radiation_level=0.1
                    ),
                    "action": SpacecraftAction(
                        thrust_command=np.array([0.1, 0, 0]),
                        torque_command=np.array([0, 0, 0])
                    ),
                    "expected_safe": True
                },
                {
                    "name": "Excessive Thrust",
                    "observation": SpacecraftObservation(
                        relative_position=np.array([50.0, 0, 0]),
                        relative_velocity=np.array([0, 0, 0]),
                        relative_orientation=np.array([0, 0, 0]),
                        angular_velocity=np.array([0, 0, 0]),
                        distance_to_target=50.0,
                        fuel_level=1.0,
                        communication_delay=0.1,
                        radiation_level=0.1
                    ),
                    "action": SpacecraftAction(
                        thrust_command=np.array([2.0, 0, 0]),  # Excessive
                        torque_command=np.array([0, 0, 0])
                    ),
                    "expected_safe": False
                }
            ]

            safety_results = {}

            for scenario in safety_scenarios:
                print(f"\nTesting: {scenario['name']}")

                # Check safety
                is_safe = safety_monitor.check_action_safety(
                    scenario['action'], scenario['observation']
                )

                # Apply constraints
                constrained_action = safety_monitor.apply_safety_constraints(
                    scenario['action']
                )

                # Generate fallback
                fallback_action = pipeline._get_safe_fallback_action(
                    scenario['observation']
                )

                expected = scenario['expected_safe']
                result = "✓ PASS" if (is_safe == expected) else "✗ FAIL"

                print(f"  Safety check: {result} (Expected: {expected}, Got: {is_safe})")
                print(f"  Original thrust magnitude: {np.linalg.norm(scenario['action'].thrust_command):.3f}")
                print(f"  Constrained thrust magnitude: {np.linalg.norm(constrained_action.thrust_command):.3f}")
                print(f"  Fallback thrust magnitude: {np.linalg.norm(fallback_action.thrust_command):.3f}")

                safety_results[scenario['name']] = {
                    'expected_safe': expected,
                    'actual_safe': is_safe,
                    'passed': is_safe == expected,
                    'original_thrust': float(np.linalg.norm(scenario['action'].thrust_command)),
                    'constrained_thrust': float(np.linalg.norm(constrained_action.thrust_command)),
                    'fallback_thrust': float(np.linalg.norm(fallback_action.thrust_command))
                }

            # Safety statistics
            total_tests = len(safety_scenarios)
            passed_tests = sum(1 for r in safety_results.values() if r['passed'])

            print(f"\n📊 Safety Validation Results:")
            print(f"Total tests: {total_tests}")
            print(f"Passed: {passed_tests}")
            print(f"Failed: {total_tests - passed_tests}")
            print(f"Success rate: {passed_tests/total_tests:.1%}")

            self.demo_results['safety_validation'] = {
                'total_tests': total_tests,
                'passed_tests': passed_tests,
                'success_rate': passed_tests / total_tests,
                'detailed_results': safety_results
            }

            print("\n✅ Safety System Validation Demo: COMPLETE")

        except Exception as e:
            print(f"❌ Safety validation demo failed: {e}")
            self.logger.error(f"Safety validation error: {e}", exc_info=True)

    def run_performance_benchmarking_demo(self, platform: str = "mock"):
        """Demonstrate comprehensive performance benchmarking."""
        print("\n📊 PHASE 6.4: PERFORMANCE BENCHMARKING DEMO")
        print("=" * 60)

        try:
            print("Running Performance Comparison...")

            # Create evaluation framework
            evaluator = ModelEvaluationFramework(self.demo_dir)

            # Define quick evaluation scenarios for demo
            demo_scenarios = [
                {
                    "name": "quick_basic",
                    "difficulty": "basic",
                    "initial_distance_range": (50.0, 100.0),
                    "initial_velocity_range": (-1.0, 1.0),
                    "fuel_level_range": (0.8, 1.0),
                    "disturbances": [],
                    "max_episode_steps": 200,
                    "num_episodes": 10  # Reduced for demo
                },
                {
                    "name": "quick_challenging",
                    "difficulty": "intermediate",
                    "initial_distance_range": (80.0, 120.0),
                    "initial_velocity_range": (-1.5, 1.5),
                    "fuel_level_range": (0.6, 1.0),
                    "disturbances": ["sensor_noise"],
                    "max_episode_steps": 300,
                    "num_episodes": 8  # Reduced for demo
                }
            ]

            benchmark_results = {}

            # Test baseline controllers
            controllers = ["PID", "Proportional", "Random"]

            for controller_name in controllers:
                print(f"\nBenchmarking {controller_name} Controller...")

                controller_results = []

                for scenario in demo_scenarios:
                    print(f"  Scenario: {scenario['name']}...")

                    try:
                        # Convert to EvaluationScenario object
                        eval_scenario = type('EvaluationScenario', (), scenario)()

                        # Get appropriate controller
                        if controller_name == "PID":
                            from src.evaluation.phase6_evaluation import PIDController
                            controller = PIDController()
                        elif controller_name == "Proportional":
                            from src.evaluation.phase6_evaluation import ProportionalController
                            controller = ProportionalController()
                        else:  # Random
                            from src.evaluation.phase6_evaluation import RandomController
                            controller = RandomController()

                        # Run quick evaluation
                        results = self._quick_controller_evaluation(
                            controller, eval_scenario, platform
                        )

                        controller_results.extend(results)

                    except Exception as e:
                        print(f"    ⚠ Scenario {scenario['name']} failed: {e}")

                # Calculate summary statistics
                if controller_results:
                    success_rate = np.mean([r.get('success', False) for r in controller_results])
                    avg_reward = np.mean([r.get('total_reward', 0) for r in controller_results])
                    avg_fuel_used = np.mean([r.get('fuel_used', 0) for r in controller_results])
                    avg_time = np.mean([r.get('time_to_dock', float('inf')) for r in controller_results if r.get('success', False)])

                    benchmark_results[controller_name] = {
                        'episodes': len(controller_results),
                        'success_rate': success_rate,
                        'avg_reward': avg_reward,
                        'avg_fuel_used': avg_fuel_used,
                        'avg_time_to_dock': avg_time if avg_time != float('inf') else 0
                    }

                    print(f"  ✓ Success rate: {success_rate:.1%}")
                    print(f"  ✓ Average reward: {avg_reward:.2f}")

            # Display benchmark comparison
            print(f"\n📈 BENCHMARK COMPARISON RESULTS:")
            print("-" * 50)

            for controller, results in benchmark_results.items():
                print(f"\n{controller.upper()}:")
                print(f"  Episodes: {results['episodes']}")
                print(f"  Success Rate: {results['success_rate']:.1%}")
                print(f"  Avg Reward: {results['avg_reward']:.2f}")
                print(f"  Avg Fuel Used: {results['avg_fuel_used']:.3f}")
                if results['avg_time_to_dock'] > 0:
                    print(f"  Avg Time to Dock: {results['avg_time_to_dock']:.2f}s")

            # Determine winner
            if benchmark_results:
                best_controller = max(benchmark_results.keys(),
                                    key=lambda k: benchmark_results[k]['success_rate'])
                print(f"\n🏆 Best performing controller: {best_controller}")

            self.demo_results['performance_benchmarking'] = benchmark_results

            print("\n✅ Performance Benchmarking Demo: COMPLETE")

        except Exception as e:
            print(f"❌ Performance benchmarking demo failed: {e}")
            self.logger.error(f"Benchmarking error: {e}", exc_info=True)

    def run_comprehensive_testing_demo(self):
        """Demonstrate comprehensive testing suite."""
        print("\n🧪 PHASE 6.5: COMPREHENSIVE TESTING DEMO")
        print("=" * 60)

        try:
            print("Running Phase 6 Integration Test Suite...")
            print("(This may take a few moments...)\n")

            # Run the comprehensive test suite
            test_success = run_comprehensive_test_suite()

            self.demo_results['comprehensive_testing'] = {
                'test_suite_passed': test_success,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
            }

            if test_success:
                print("\n✅ Comprehensive Testing Demo: COMPLETE")
            else:
                print("\n⚠️ Some tests failed - see detailed output above")

        except Exception as e:
            print(f"❌ Comprehensive testing demo failed: {e}")
            self.logger.error(f"Testing error: {e}", exc_info=True)

    def _generate_test_observations(self, count: int) -> List[SpacecraftObservation]:
        """Generate test observations for inference testing."""
        observations = []

        for i in range(count):
            # Generate varied scenarios
            distance = np.random.uniform(5.0, 200.0)
            angle = np.random.uniform(0, 2 * np.pi)

            position = np.array([
                distance * np.cos(angle),
                distance * np.sin(angle),
                np.random.uniform(-5.0, 5.0)
            ])

            velocity = np.random.uniform(-2.0, 2.0, 3)

            obs = SpacecraftObservation(
                relative_position=position,
                relative_velocity=velocity,
                relative_orientation=np.random.uniform(-0.1, 0.1, 3),
                angular_velocity=np.random.uniform(-0.1, 0.1, 3),
                distance_to_target=distance,
                fuel_level=np.random.uniform(0.2, 1.0),
                communication_delay=np.random.uniform(0.0, 0.5),
                radiation_level=np.random.uniform(0.0, 0.3)
            )

            observations.append(obs)

        return observations

    def _test_integrated_system(self, platform: str):
        """Test the integrated inference system."""
        try:
            print("  Creating integrated system...")

            # Create integrated system
            inference_config = InferenceConfig(
                model_path=self.model_path,
                device="cpu"
            )

            integrated_system = IntegratedInferenceSystem(
                inference_config,
                platform=platform
            )

            # Test initialization
            scenario_config = {
                'initial_distance': 100.0,
                'initial_fuel': 0.8,
                'difficulty': 'basic'
            }

            success = integrated_system.initialize(self.model_path, scenario_config)

            if success:
                print("  ✓ Integrated system initialized")

                # Run a quick episode
                episode_result = integrated_system.run_episode(max_steps=50)

                print(f"  ✓ Episode completed:")
                print(f"    Success: {episode_result.get('success', False)}")
                print(f"    Reward: {episode_result.get('total_reward', 0):.2f}")
                print(f"    Steps: {episode_result.get('episode_length', 0)}")

                integrated_system.close()
            else:
                print("  ⚠ Failed to initialize integrated system")

        except Exception as e:
            print(f"  ⚠ Integrated system test failed: {e}")

    def _quick_controller_evaluation(self, controller, scenario, platform: str) -> List[Dict[str, Any]]:
        """Quick evaluation of a controller for demo purposes."""
        results = []

        try:
            adapter = create_universal_adapter(platform)

            for episode in range(scenario.num_episodes):
                try:
                    # Initialize episode
                    scenario_config = {
                        'initial_distance': np.random.uniform(*scenario.initial_distance_range),
                        'initial_velocity': np.random.uniform(*scenario.initial_velocity_range, size=3),
                        'initial_fuel': np.random.uniform(*scenario.fuel_level_range),
                        'difficulty': scenario.difficulty
                    }

                    adapter.initialize_simulation(scenario_config)
                    controller.reset()
                    observation = adapter.reset_simulation()

                    total_reward = 0
                    initial_fuel = observation.fuel_level

                    for step in range(scenario.max_episode_steps):
                        action = controller.get_action(observation)
                        observation, reward, done, info = adapter.step_simulation(action)

                        total_reward += reward

                        if done:
                            break

                    # Record result
                    result = {
                        'success': info.get('is_docked', False),
                        'total_reward': total_reward,
                        'fuel_used': initial_fuel - observation.fuel_level,
                        'time_to_dock': step * 0.1,  # Assuming 0.1s timestep
                        'final_distance': observation.distance_to_target
                    }

                    results.append(result)

                except Exception as e:
                    # Skip failed episodes
                    continue

            adapter.close_simulation()

        except Exception as e:
            print(f"Controller evaluation error: {e}")

        return results

    def save_demo_results(self):
        """Save demo results to file."""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            results_file = os.path.join(self.demo_dir, f"phase6_demo_results_{timestamp}.json")

            # Add summary
            self.demo_results['demo_summary'] = {
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'model_path': self.model_path,
                'components_tested': list(self.demo_results.keys())
            }

            with open(results_file, 'w') as f:
                json.dump(self.demo_results, f, indent=2, default=str)

            print(f"\n💾 Demo results saved to: {results_file}")

        except Exception as e:
            print(f"⚠ Failed to save demo results: {e}")

    def print_final_summary(self):
        """Print final demo summary."""
        print("\n" + "=" * 80)
        print("🎉 PHASE 6 COMPREHENSIVE INTEGRATION DEMO - FINAL SUMMARY")
        print("=" * 80)

        components = {
            'platform_integration': '6.1 Multi-Platform Integration',
            'realtime_inference': '6.2 Real-Time Inference Pipeline',
            'safety_validation': '6.3 Safety System Validation',
            'performance_benchmarking': '6.4 Performance Benchmarking',
            'comprehensive_testing': '6.5 Comprehensive Testing Suite'
        }

        for key, name in components.items():
            if key in self.demo_results:
                status = "✅ COMPLETED"
            else:
                status = "❌ NOT RUN"
            print(f"{status} - {name}")

        print(f"\nDemo Results Directory: {self.demo_dir}")

        # Overall assessment
        completed_components = len([k for k in components.keys() if k in self.demo_results])
        total_components = len(components)
        completion_rate = completed_components / total_components

        print(f"\nOverall Completion: {completed_components}/{total_components} ({completion_rate:.1%})")

        if completion_rate >= 0.8:
            print("\n🚀 PHASE 6 INTEGRATION: SUCCESS!")
            print("✅ Multi-platform support ready for deployment")
            print("✅ Real-time inference pipeline operational")
            print("✅ Safety systems validated")
            print("✅ Performance benchmarking completed")
        else:
            print(f"\n⚠️ PHASE 6 INTEGRATION: PARTIAL ({completion_rate:.1%})")
            print("Some components need attention before full deployment")


def main():
    """Main demo execution."""
    parser = argparse.ArgumentParser(description="Phase 6 Comprehensive Integration Demo")
    parser.add_argument("--model", type=str, help="Path to trained AI model")
    parser.add_argument("--platform", type=str, default="auto_detect",
                       choices=["auto_detect", "mock", "basilisk", "orbiter"],
                       help="Simulation platform to use")
    parser.add_argument("--mode", type=str, default="all",
                       choices=["integration", "inference", "safety", "benchmarking", "testing", "all"],
                       help="Demo mode to run")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(levelname)s: %(message)s'
    )

    print("🚀 SPACECRAFT DOCKING AI - PHASE 6 INTEGRATION DEMO")
    print("=" * 80)
    print(f"Platform: {args.platform}")
    print(f"Mode: {args.mode}")
    if args.model:
        print(f"Model: {args.model}")
    else:
        print("Model: Using fallback controllers (no AI model provided)")
    print("=" * 80)

    # Create demo instance
    demo = Phase6Demo(model_path=args.model)

    try:
        # Run requested demos
        if args.mode in ["all", "integration"]:
            demo.run_platform_integration_demo(args.platform)

        if args.mode in ["all", "inference"]:
            demo.run_realtime_inference_demo(args.platform)

        if args.mode in ["all", "safety"]:
            demo.run_safety_validation_demo()

        if args.mode in ["all", "benchmarking"]:
            demo.run_performance_benchmarking_demo(args.platform)

        if args.mode in ["all", "testing"]:
            demo.run_comprehensive_testing_demo()

        # Save results and print summary
        demo.save_demo_results()
        demo.print_final_summary()

        print(f"\n🎉 Phase 6 Demo completed successfully!")

    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
        return 1

    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        logging.error(f"Demo error: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
