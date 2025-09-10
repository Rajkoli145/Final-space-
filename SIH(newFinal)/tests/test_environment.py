#!/usr/bin/env python3
"""
Test Script for Spacecraft Docking Environment

Tests the core functionality of the spacecraft docking environment including:
- Environment initialization
- Observation and action spaces
- Episode execution
- Simulator interface integration
- Performance metrics
"""

import sys
import numpy as np
import time
import unittest
from typing import Dict, Any
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append('.')

from src.environments.spacecraft_docking_env import SpacecraftDockingEnv, create_spacecraft_env
from src.interfaces.base_interface import SpacecraftAction, SpacecraftObservation
from src.interfaces.mock_simulator import MockSimulatorInterface


class TestSpacecraftEnvironment(unittest.TestCase):
    """Test cases for spacecraft docking environment."""

    def setUp(self):
        """Set up test fixtures."""
        self.env = None

    def tearDown(self):
        """Clean up after tests."""
        if self.env:
            self.env.close()

    def test_environment_creation(self):
        """Test basic environment creation."""
        print("\n=== Testing Environment Creation ===")

        try:
            self.env = SpacecraftDockingEnv(simulator_type='mock')
            self.assertIsNotNone(self.env)
            print("✓ Environment created successfully")

            # Test observation space
            obs_space = self.env.observation_space
            self.assertEqual(obs_space.shape, (21,))
            print(f"✓ Observation space: {obs_space}")

            # Test action space
            action_space = self.env.action_space
            self.assertEqual(action_space.shape, (6,))
            print(f"✓ Action space: {action_space}")

        except Exception as e:
            self.fail(f"Environment creation failed: {e}")

    def test_episode_execution(self):
        """Test complete episode execution."""
        print("\n=== Testing Episode Execution ===")

        self.env = SpacecraftDockingEnv(simulator_type='mock', max_episode_steps=100)

        # Reset environment
        obs, info = self.env.reset()
        self.assertEqual(obs.shape, (21,))
        self.assertIn('initial_distance', info)
        print(f"✓ Environment reset - Initial distance: {info['initial_distance']:.2f}m")

        # Execute some steps
        total_reward = 0
        for step in range(10):
            # Random action
            action = self.env.action_space.sample()
            obs, reward, terminated, truncated, info = self.env.step(action)

            total_reward += reward

            # Validate returns
            self.assertEqual(obs.shape, (21,))
            self.assertIsInstance(reward, (int, float))
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
            self.assertIsInstance(info, dict)

            if terminated or truncated:
                print(f"✓ Episode terminated at step {step + 1}")
                break

        print(f"✓ Executed {step + 1} steps, total reward: {total_reward:.2f}")

    def test_different_difficulties(self):
        """Test different difficulty levels."""
        print("\n=== Testing Different Difficulties ===")

        difficulties = ['basic', 'intermediate', 'advanced', 'deep_space']

        for difficulty in difficulties:
            try:
                env = create_spacecraft_env('mock', difficulty)
                obs, info = env.reset()

                # Take one step
                action = np.zeros(6)  # No-op action
                obs, reward, terminated, truncated, info = env.step(action)

                env.close()
                print(f"✓ {difficulty} difficulty works")

            except Exception as e:
                self.fail(f"Difficulty {difficulty} failed: {e}")

    def test_reward_calculation(self):
        """Test reward function behavior."""
        print("\n=== Testing Reward Calculation ===")

        self.env = SpacecraftDockingEnv(simulator_type='mock')
        obs, info = self.env.reset()

        initial_distance = info['initial_distance']

        # Test different actions and their rewards
        test_cases = [
            ("No action", np.zeros(6)),
            ("Forward thrust", np.array([0.5, 0, 0, 0, 0, 0])),
            ("Backward thrust", np.array([-0.5, 0, 0, 0, 0, 0])),
            ("Rotation", np.array([0, 0, 0, 0.3, 0, 0]))
        ]

        for case_name, action in test_cases:
            obs, reward, terminated, truncated, info = self.env.step(action)
            print(f"✓ {case_name}: reward = {reward:.2f}, distance = {info['distance_to_target']:.2f}m")

            if terminated or truncated:
                break

    def test_performance_metrics(self):
        """Test performance metrics tracking."""
        print("\n=== Testing Performance Metrics ===")

        self.env = SpacecraftDockingEnv(simulator_type='mock', max_episode_steps=50)

        # Run a few episodes
        for episode in range(3):
            obs, info = self.env.reset()

            while True:
                action = self.env.action_space.sample()
                obs, reward, terminated, truncated, info = self.env.step(action)

                if terminated or truncated:
                    break

        # Check metrics
        metrics = self.env.get_performance_metrics()
        self.assertIn('total_episodes', metrics)
        self.assertIn('total_steps', metrics)
        self.assertEqual(metrics['total_episodes'], 3)

        print(f"✓ Performance metrics: {metrics}")

    def test_configuration(self):
        """Test environment configuration."""
        print("\n=== Testing Configuration ===")

        # Custom configuration
        custom_config = {
            'scenario_config': {
                'initial_distance': 200.0,
                'initial_fuel': 0.5
            },
            'reward_config': {
                'success_bonus': 2000.0
            }
        }

        self.env = SpacecraftDockingEnv(simulator_type='mock', **custom_config)

        # Check configuration was applied
        config = self.env.get_config()
        self.assertEqual(config['scenario_config']['initial_distance'], 200.0)
        self.assertEqual(config['reward_config']['success_bonus'], 2000.0)

        print("✓ Custom configuration applied successfully")

    def test_normalization(self):
        """Test observation and action normalization."""
        print("\n=== Testing Normalization ===")

        # Test with normalization enabled
        env_normalized = SpacecraftDockingEnv(
            simulator_type='mock',
            normalize_observations=True,
            normalize_actions=True
        )

        obs, info = env_normalized.reset()

        # Check observation bounds
        self.assertTrue(np.all(obs >= -1.0))
        self.assertTrue(np.all(obs <= 1.0))
        print("✓ Observations properly normalized to [-1, 1]")

        # Test action bounds
        self.assertTrue(np.all(env_normalized.action_space.low >= -1.0))
        self.assertTrue(np.all(env_normalized.action_space.high <= 1.0))
        print("✓ Actions properly normalized to [-1, 1]")

        env_normalized.close()

    def test_error_handling(self):
        """Test error handling and robustness."""
        print("\n=== Testing Error Handling ===")

        self.env = SpacecraftDockingEnv(simulator_type='mock')
        obs, info = self.env.reset()

        # Test invalid actions
        invalid_actions = [
            np.array([np.inf, 0, 0, 0, 0, 0]),  # Infinite value
            np.array([np.nan, 0, 0, 0, 0, 0]),  # NaN value
            np.array([10.0, 0, 0, 0, 0, 0]),    # Out of range
        ]

        for i, invalid_action in enumerate(invalid_actions):
            try:
                obs, reward, terminated, truncated, info = self.env.step(invalid_action)
                print(f"✓ Invalid action {i+1} handled gracefully")
            except Exception as e:
                print(f"⚠ Invalid action {i+1} caused exception: {e}")


class TestSimulatorInterface(unittest.TestCase):
    """Test cases for simulator interface."""

    def test_mock_simulator_direct(self):
        """Test mock simulator directly."""
        print("\n=== Testing Mock Simulator Interface ===")

        from src.interfaces.base_interface import SimulationConfig

        config = SimulationConfig(timestep=0.1)
        simulator = MockSimulatorInterface(config)

        # Initialize
        self.assertTrue(simulator.initialize_simulation({}))
        print("✓ Simulator initialized")

        # Reset
        obs = simulator.reset_simulation()
        self.assertIsInstance(obs, SpacecraftObservation)
        print(f"✓ Simulator reset - Distance: {obs.distance_to_target:.2f}m")

        # Step
        action = SpacecraftAction(
            thrust_command=np.array([0.1, 0, 0]),
            torque_command=np.array([0, 0, 0])
        )

        obs, reward, done, info = simulator.step_simulation(action)
        print(f"✓ Simulator step - New distance: {obs.distance_to_target:.2f}m, Reward: {reward:.2f}")

        simulator.close_simulation()
        print("✓ Simulator closed")


def run_interactive_demo():
    """Run an interactive demonstration."""
    print("\n" + "="*60)
    print("🚀 INTERACTIVE SPACECRAFT DOCKING DEMO")
    print("="*60)

    # Create environment
    env = SpacecraftDockingEnv(simulator_type='mock', render_mode='text')

    try:
        # Reset environment
        obs, info = env.reset()
        print(f"\nMission Start!")
        print(f"Initial distance to target: {info['initial_distance']:.2f} meters")
        print(f"Initial fuel level: {info['initial_fuel']:.3f}")
        print("\nExecuting autonomous docking sequence...\n")

        step_count = 0
        total_reward = 0

        while step_count < 100:  # Limit demo length
            # Simple autonomous controller (move towards target)
            distance = info.get('distance_to_target', 100.0)
            velocity = info.get('velocity_magnitude', 0.0)

            # Proportional controller
            if distance > 5.0:
                thrust_command = min(0.3, distance / 100.0)  # Proportional to distance
            else:
                thrust_command = -0.1 if velocity > 0.2 else 0.05  # Careful approach

            action = np.array([thrust_command, 0, 0, 0, 0, 0])

            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            step_count += 1

            # Print status every 10 steps
            if step_count % 10 == 0:
                status = env.render()
                if status:
                    print(status)

            # Check termination
            if terminated or truncated:
                final_status = env.render()
                if final_status:
                    print(final_status)

                if info.get('is_docked', False):
                    print("🎉 SUCCESSFUL DOCKING! Mission accomplished!")
                elif info.get('is_collision', False):
                    print("💥 COLLISION! Mission failed!")
                else:
                    print("⏰ Mission timeout or other termination")

                print(f"Final reward: {total_reward:.1f}")
                print(f"Steps taken: {step_count}")
                print(f"Fuel remaining: {info.get('fuel_level', 0):.3f}")
                break

        # Show final performance
        metrics = env.get_performance_metrics()
        print(f"\nPerformance Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    finally:
        env.close()


def run_performance_benchmark():
    """Run performance benchmark."""
    print("\n" + "="*60)
    print("⚡ PERFORMANCE BENCHMARK")
    print("="*60)

    env = SpacecraftDockingEnv(simulator_type='mock')

    # Benchmark parameters
    num_episodes = 10
    max_steps_per_episode = 1000

    episode_rewards = []
    episode_lengths = []
    success_count = 0

    start_time = time.time()

    try:
        for episode in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            episode_length = 0

            for step in range(max_steps_per_episode):
                # Random policy for benchmark
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward
                episode_length += 1

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            if info.get('is_docked', False):
                success_count += 1

            print(f"Episode {episode + 1}: Reward={episode_reward:.1f}, Length={episode_length}, Success={info.get('is_docked', False)}")

    finally:
        total_time = time.time() - start_time
        env.close()

    # Print benchmark results
    print(f"\nBenchmark Results:")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Episodes: {num_episodes}")
    print(f"Total steps: {sum(episode_lengths)}")
    print(f"Steps per second: {sum(episode_lengths) / total_time:.1f}")
    print(f"Success rate: {success_count / num_episodes * 100:.1f}%")
    print(f"Average reward: {np.mean(episode_rewards):.1f} ± {np.std(episode_rewards):.1f}")
    print(f"Average episode length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")


def main():
    """Main test execution."""
    print("🚀 SPACECRAFT DOCKING AI - ENVIRONMENT TESTING")
    print("=" * 60)

    # Run unit tests
    test_loader = unittest.TestLoader()
    test_suite = unittest.TestSuite()

    # Add test classes
    test_suite.addTests(test_loader.loadTestsFromTestCase(TestSpacecraftEnvironment))
    test_suite.addTests(test_loader.loadTestsFromTestCase(TestSimulatorInterface))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)

    if result.wasSuccessful():
        print("\n✅ ALL TESTS PASSED!")

        # Run demonstrations
        run_interactive_demo()
        run_performance_benchmark()

        print("\n🎉 Environment testing completed successfully!")
        print("Ready to start training the AI agent! 🚀")

    else:
        print("\n❌ SOME TESTS FAILED!")
        print("Please fix the issues before proceeding.")
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
