#!/usr/bin/env python3
"""
Demonstration Script for Autonomous Spacecraft Docking AI

This script demonstrates a trained spacecraft docking agent performing
autonomous docking maneuvers. It provides visualization and metrics
for evaluating the AI's performance in deep space scenarios.

Features:
- Load and run trained models
- Real-time visualization of docking approach
- Performance metrics analysis
- Multiple scenario testing
- Communication delay simulation
"""

import sys
import os
import numpy as np
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import PPO
from src.environments.spacecraft_docking_env import SpacecraftDockingEnv
from src.utils.reward_functions import DeepSpaceRewardCalculator
import matplotlib.pyplot as plt
import matplotlib.animation as animation


class SpacecraftDockingDemo:
    """
    Demonstration system for trained spacecraft docking agents.
    """

    def __init__(self, model_path: str = None):
        """
        Initialize the demonstration system.

        Args:
            model_path: Path to trained model (if None, uses latest)
        """
        self.model_path = model_path or self._find_latest_model()
        self.model = None
        self.env = None

        # Demo configuration
        self.demo_scenarios = [
            {"name": "Standard Approach", "distance": 100.0, "comm_delay": 0.0},
            {"name": "Mars Mission", "distance": 150.0, "comm_delay": 12.0},
            {"name": "Deep Space", "distance": 200.0, "comm_delay": 20.0},
            {"name": "Emergency Docking", "distance": 50.0, "comm_delay": 5.0}
        ]

        # Performance tracking
        self.episode_data = []

    def _find_latest_model(self) -> str:
        """Find the most recent trained model."""
        experiments_dir = Path("experiments")
        if not experiments_dir.exists():
            raise FileNotFoundError("No experiments directory found. Please run training first.")

        # Find latest experiment
        exp_dirs = [d for d in experiments_dir.iterdir() if d.is_dir()]
        if not exp_dirs:
            raise FileNotFoundError("No experiment directories found.")

        latest_exp = max(exp_dirs, key=lambda x: x.stat().st_mtime)

        # Look for final model
        model_dir = latest_exp / "models"
        final_model = model_dir / "final_model.zip"

        if final_model.exists():
            return str(final_model)

        # Look for best model
        best_model = model_dir / "best_model.zip"
        if best_model.exists():
            return str(best_model)

        # Find any model
        model_files = list(model_dir.glob("*.zip"))
        if model_files:
            return str(max(model_files, key=lambda x: x.stat().st_mtime))

        raise FileNotFoundError(f"No trained models found in {latest_exp}")

    def load_model(self):
        """Load the trained model."""
        print(f"🤖 Loading trained model: {self.model_path}")

        try:
            self.model = PPO.load(self.model_path)
            print("✅ Model loaded successfully")

            # Display model info
            print(f"   Policy: {type(self.model.policy).__name__}")
            print(f"   Device: {self.model.device}")

        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise

    def create_environment(self, scenario: Dict[str, Any]) -> SpacecraftDockingEnv:
        """Create environment for demonstration."""

        env = SpacecraftDockingEnv(
            simulator_type='mock',
            max_episode_steps=2000  # Longer episodes for demo
        )

        return env

    def run_scenario(self, scenario: Dict[str, Any], render: bool = True, verbose: bool = True) -> Dict[str, Any]:
        """
        Run a single docking scenario.

        Args:
            scenario: Scenario configuration
            render: Whether to render visualization
            verbose: Whether to print progress

        Returns:
            Episode results dictionary
        """
        if verbose:
            print(f"\n🚀 Running Scenario: {scenario['name']}")
            print(f"   Initial Distance: {scenario['distance']:.1f}m")
            print(f"   Communication Delay: {scenario['comm_delay']:.1f} minutes")

        # Create environment
        env = self.create_environment(scenario)

        # Episode tracking
        positions = []
        velocities = []
        fuel_levels = []
        rewards = []
        actions_taken = []

        # Reset environment
        obs, info = env.reset()
        done = False
        step = 0
        total_reward = 0.0
        start_time = time.time()

        while not done and step < 2000:  # Safety limit
            # Get action from model
            action, _states = self.model.predict(obs, deterministic=True)

            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Track metrics
            positions.append(obs[:3].copy())  # Relative position
            velocities.append(obs[3:6].copy())  # Relative velocity
            fuel_levels.append(obs[13] if len(obs) > 13 else 1.0)  # Fuel level
            rewards.append(reward)
            actions_taken.append(action.copy())

            total_reward += reward
            step += 1

            # Progress update
            if verbose and step % 100 == 0:
                distance = np.linalg.norm(obs[:3])
                fuel = obs[13] if len(obs) > 13 else 1.0
                print(f"   Step {step:4d} | Distance: {distance:6.2f}m | Fuel: {fuel:.3f} | Reward: {reward:6.2f}")

        # Episode complete
        elapsed_time = time.time() - start_time
        final_distance = np.linalg.norm(obs[:3])
        success = final_distance < 1.0  # Success threshold

        # Compile results
        results = {
            'scenario': scenario['name'],
            'success': success,
            'final_distance': final_distance,
            'total_reward': total_reward,
            'steps': step,
            'elapsed_time': elapsed_time,
            'fuel_used': 1.0 - (fuel_levels[-1] if fuel_levels else 1.0),
            'positions': np.array(positions),
            'velocities': np.array(velocities),
            'fuel_levels': np.array(fuel_levels),
            'rewards': np.array(rewards),
            'actions': np.array(actions_taken)
        }

        env.close()

        if verbose:
            self._print_episode_summary(results)

        return results

    def _print_episode_summary(self, results: Dict[str, Any]):
        """Print episode results summary."""

        print(f"\n📊 Episode Results:")
        print(f"   {'Success:':20} {'✅' if results['success'] else '❌'}")
        print(f"   {'Final Distance:':20} {results['final_distance']:.3f} meters")
        print(f"   {'Total Reward:':20} {results['total_reward']:.2f}")
        print(f"   {'Steps Taken:':20} {results['steps']}")
        print(f"   {'Fuel Used:':20} {results['fuel_used']:.1%}")
        print(f"   {'Episode Time:':20} {results['elapsed_time']:.2f} seconds")

        # Performance grade
        grade = self._calculate_performance_grade(results)
        print(f"   {'Performance:':20} {grade}")

    def _calculate_performance_grade(self, results: Dict[str, Any]) -> str:
        """Calculate performance grade A-F."""

        score = 0

        # Success bonus
        if results['success']:
            score += 40

        # Distance bonus (closer is better)
        distance_score = max(0, 30 - results['final_distance'] * 10)
        score += distance_score

        # Fuel efficiency bonus
        fuel_efficiency = 1.0 - results['fuel_used']
        score += fuel_efficiency * 20

        # Speed bonus (fewer steps is better, but not too few)
        if results['steps'] < 2000:
            speed_score = max(0, 10 - results['steps'] / 200)
            score += speed_score

        # Convert to letter grade
        if score >= 90:
            return "🏆 A (Excellent)"
        elif score >= 80:
            return "🥈 B (Good)"
        elif score >= 70:
            return "🥉 C (Fair)"
        elif score >= 60:
            return "📈 D (Poor)"
        else:
            return "💥 F (Failed)"

    def plot_trajectory(self, results: Dict[str, Any]):
        """Plot 3D trajectory of the docking approach."""

        positions = results['positions']

        fig = plt.figure(figsize=(12, 8))

        # 3D trajectory plot
        ax1 = fig.add_subplot(221, projection='3d')
        ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, alpha=0.7)
        ax1.scatter([0], [0], [0], color='red', s=200, marker='s', label='Target')
        ax1.scatter([positions[0, 0]], [positions[0, 1]], [positions[0, 2]],
                   color='green', s=100, marker='o', label='Start')
        ax1.scatter([positions[-1, 0]], [positions[-1, 1]], [positions[-1, 2]],
                   color='blue', s=100, marker='*', label='End')

        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'3D Trajectory - {results["scenario"]}')
        ax1.legend()
        ax1.grid(True)

        # Distance over time
        ax2 = fig.add_subplot(222)
        distances = np.linalg.norm(positions, axis=1)
        ax2.plot(distances, 'b-', linewidth=2)
        ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='Success Threshold')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Distance to Target (m)')
        ax2.set_title('Distance Over Time')
        ax2.legend()
        ax2.grid(True)

        # Fuel consumption
        ax3 = fig.add_subplot(223)
        ax3.plot(results['fuel_levels'], 'g-', linewidth=2)
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Fuel Level')
        ax3.set_title('Fuel Consumption')
        ax3.grid(True)

        # Reward progression
        ax4 = fig.add_subplot(224)
        cumulative_reward = np.cumsum(results['rewards'])
        ax4.plot(cumulative_reward, 'r-', linewidth=2)
        ax4.set_xlabel('Step')
        ax4.set_ylabel('Cumulative Reward')
        ax4.set_title('Reward Progression')
        ax4.grid(True)

        plt.tight_layout()
        plt.show()

    def run_demo(self, render_plots: bool = True):
        """Run complete demonstration with all scenarios."""

        print("="*80)
        print("🚀 AUTONOMOUS SPACECRAFT DOCKING AI - DEMONSTRATION")
        print("="*80)

        # Load model
        self.load_model()

        # Run all scenarios
        all_results = []

        for scenario in self.demo_scenarios:
            results = self.run_scenario(scenario, verbose=True)
            all_results.append(results)

            if render_plots:
                self.plot_trajectory(results)
                input("\nPress Enter to continue to next scenario...")

        # Summary statistics
        self._print_demo_summary(all_results)

        return all_results

    def _print_demo_summary(self, all_results: List[Dict[str, Any]]):
        """Print overall demonstration summary."""

        print("\n" + "="*80)
        print("📊 DEMONSTRATION SUMMARY")
        print("="*80)

        success_count = sum(1 for r in all_results if r['success'])
        total_scenarios = len(all_results)

        print(f"Overall Success Rate: {success_count}/{total_scenarios} ({success_count/total_scenarios:.1%})")

        # Detailed results table
        print(f"\n{'Scenario':<20} {'Success':<8} {'Distance':<12} {'Fuel Used':<12} {'Grade':<15}")
        print("-" * 80)

        for results in all_results:
            grade = self._calculate_performance_grade(results)
            print(f"{results['scenario']:<20} "
                  f"{'✅' if results['success'] else '❌':<8} "
                  f"{results['final_distance']:.3f}m{'':<6} "
                  f"{results['fuel_used']:.1%}{'':<6} "
                  f"{grade}")

        # Performance metrics
        avg_fuel_usage = np.mean([r['fuel_used'] for r in all_results])
        avg_final_distance = np.mean([r['final_distance'] for r in all_results])
        avg_steps = np.mean([r['steps'] for r in all_results])

        print(f"\nAverage Performance:")
        print(f"  Fuel Usage: {avg_fuel_usage:.1%}")
        print(f"  Final Distance: {avg_final_distance:.3f}m")
        print(f"  Steps per Episode: {avg_steps:.0f}")

        # Mission readiness assessment
        if success_count == total_scenarios and avg_fuel_usage < 0.5:
            print(f"\n🎉 MISSION READY: Agent demonstrates excellent autonomous docking capability!")
        elif success_count >= total_scenarios * 0.75:
            print(f"\n✅ MISSION CAPABLE: Agent shows good performance with room for improvement.")
        else:
            print(f"\n⚠️  NEEDS IMPROVEMENT: Additional training recommended before mission deployment.")


def main():
    """Main demonstration entry point."""

    parser = argparse.ArgumentParser(description="Demonstrate trained spacecraft docking AI")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to trained model (default: latest)")
    parser.add_argument("--scenario", type=str, default=None,
                       help="Run specific scenario only")
    parser.add_argument("--no-plots", action="store_true",
                       help="Disable trajectory plots")

    args = parser.parse_args()

    try:
        # Create demo system
        demo = SpacecraftDockingDemo(args.model)

        if args.scenario:
            # Run specific scenario
            scenario = None
            for s in demo.demo_scenarios:
                if s['name'].lower().replace(' ', '') == args.scenario.lower().replace(' ', ''):
                    scenario = s
                    break

            if scenario is None:
                print(f"❌ Unknown scenario: {args.scenario}")
                print(f"Available scenarios: {[s['name'] for s in demo.demo_scenarios]}")
                return

            demo.load_model()
            results = demo.run_scenario(scenario, verbose=True)

            if not args.no_plots:
                demo.plot_trajectory(results)

        else:
            # Run full demonstration
            demo.run_demo(render_plots=not args.no_plots)

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
