#!/usr/bin/env python3
"""
Training Callbacks for Autonomous Spacecraft Docking AI

This module provides specialized callbacks for monitoring and enhancing
training of the deep space spacecraft docking agent. It includes callbacks for:
- Deep space specific metrics tracking
- Curriculum learning progression
- Performance monitoring and visualization
- Early stopping based on mission-critical metrics
- Real-time training dashboards
"""

import numpy as np
import matplotlib.pyplot as plt
import logging
import time
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from collections import deque
import json

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Figure


class DeepSpaceTrainingCallback(BaseCallback):
    """
    Callback for monitoring deep space specific training metrics.

    This callback tracks and logs metrics that are particularly important
    for spacecraft docking in deep space environments, such as fuel efficiency,
    safety margins, and autonomous decision-making quality.
    """

    def __init__(self,
                 log_dir: Union[str, Path],
                 reward_calculator=None,
                 log_freq: int = 1000,
                 plot_freq: int = 10000,
                 verbose: int = 1):
        """
        Initialize the deep space training callback.

        Args:
            log_dir: Directory for saving logs and plots
            reward_calculator: Reward calculator instance for detailed analysis
            log_freq: Frequency of metric logging (in steps)
            plot_freq: Frequency of plot generation (in steps)
            verbose: Verbosity level
        """
        super().__init__(verbose)

        self.log_dir = Path(log_dir)
        self.reward_calculator = reward_calculator
        self.log_freq = log_freq
        self.plot_freq = plot_freq

        # Metrics tracking
        self.episode_rewards = deque(maxlen=1000)
        self.episode_lengths = deque(maxlen=1000)
        self.success_rate = deque(maxlen=100)
        self.fuel_efficiency = deque(maxlen=1000)
        self.safety_violations = deque(maxlen=1000)
        self.docking_precision = deque(maxlen=1000)

        # Deep space specific metrics
        self.communication_delay_performance = deque(maxlen=500)
        self.autonomous_decision_quality = deque(maxlen=500)
        self.robustness_scores = deque(maxlen=500)

        # Training progress
        self.training_start_time = None
        self.last_log_time = None
        self.episodes_completed = 0
        self.successful_dockings = 0

        # Performance tracking
        self.best_success_rate = 0.0
        self.best_fuel_efficiency = 0.0
        self.consecutive_improvements = 0

        self._callback_logger = logging.getLogger(__name__)

    def _on_training_start(self) -> None:
        """Called when training starts."""
        self.training_start_time = time.time()
        self.last_log_time = self.training_start_time

        self._callback_logger.info("🚀 Deep Space Training Monitoring Started")
        self._callback_logger.info(f"Log directory: {self.log_dir}")
        self._callback_logger.info(f"Logging frequency: every {self.log_freq} steps")
        self._callback_logger.info(f"Plot frequency: every {self.plot_freq} steps")

        # Create subdirectories for different types of logs
        (self.log_dir / "metrics").mkdir(exist_ok=True)
        (self.log_dir / "plots").mkdir(exist_ok=True)
        (self.log_dir / "rewards").mkdir(exist_ok=True)

    def _on_step(self) -> bool:
        """Called after each step."""

        # Extract information from the environment
        if hasattr(self.training_env, 'get_attr'):
            try:
                # Get info from vectorized environment
                infos = self.training_env.get_attr('last_info')
                if infos and infos[0]:
                    self._update_metrics_from_info(infos[0])
            except:
                pass

        # Log metrics at specified frequency
        if self.num_timesteps % self.log_freq == 0:
            self._log_metrics()

        # Generate plots at specified frequency
        if self.num_timesteps % self.plot_freq == 0:
            self._generate_plots()

        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout."""
        if hasattr(self.locals, 'infos') and self.locals['infos']:
            for info in self.locals['infos']:
                if info:
                    self._update_metrics_from_info(info)

    def _update_metrics_from_info(self, info: Dict[str, Any]) -> None:
        """Update metrics from environment info."""

        # Episode completion
        if info.get('episode'):
            episode_info = info['episode']
            self.episode_rewards.append(episode_info.get('r', 0))
            self.episode_lengths.append(episode_info.get('l', 0))
            self.episodes_completed += 1

        # Success tracking
        if info.get('is_success', False) or info.get('docked', False):
            self.successful_dockings += 1
            self.success_rate.append(1.0)
        elif 'is_success' in info or 'docked' in info:
            self.success_rate.append(0.0)

        # Deep space specific metrics
        if 'fuel_efficiency' in info:
            self.fuel_efficiency.append(info['fuel_efficiency'])

        if 'safety_violation' in info:
            self.safety_violations.append(1.0 if info['safety_violation'] else 0.0)

        if 'docking_precision' in info:
            self.docking_precision.append(info['docking_precision'])

        if 'communication_delay' in info:
            delay_performance = info.get('delay_performance', 0.0)
            self.communication_delay_performance.append(delay_performance)

        if 'autonomous_score' in info:
            self.autonomous_decision_quality.append(info['autonomous_score'])

        if 'robustness_score' in info:
            self.robustness_scores.append(info['robustness_score'])

    def _log_metrics(self) -> None:
        """Log current training metrics."""

        current_time = time.time()
        elapsed_time = current_time - self.training_start_time
        steps_per_second = self.num_timesteps / elapsed_time

        # Calculate current success rate
        current_success_rate = np.mean(list(self.success_rate)) if self.success_rate else 0.0

        # Log to tensorboard/logger
        if len(self.episode_rewards) > 0:
            self.logger.record("train/episode_reward_mean", np.mean(self.episode_rewards))
            self.logger.record("train/episode_reward_std", np.std(self.episode_rewards))
            self.logger.record("train/episode_length_mean", np.mean(self.episode_lengths))

        self.logger.record("deep_space/success_rate", current_success_rate)
        self.logger.record("deep_space/episodes_completed", self.episodes_completed)
        self.logger.record("deep_space/successful_dockings", self.successful_dockings)

        if len(self.fuel_efficiency) > 0:
            self.logger.record("deep_space/fuel_efficiency_mean", np.mean(self.fuel_efficiency))

        if len(self.safety_violations) > 0:
            violation_rate = np.mean(self.safety_violations)
            self.logger.record("deep_space/safety_violation_rate", violation_rate)

        if len(self.docking_precision) > 0:
            self.logger.record("deep_space/docking_precision_mean", np.mean(self.docking_precision))

        if len(self.communication_delay_performance) > 0:
            self.logger.record("deep_space/comm_delay_performance",
                             np.mean(self.communication_delay_performance))

        if len(self.autonomous_decision_quality) > 0:
            self.logger.record("deep_space/autonomous_quality",
                             np.mean(self.autonomous_decision_quality))

        # Performance indicators
        self.logger.record("performance/steps_per_second", steps_per_second)
        self.logger.record("performance/training_time_hours", elapsed_time / 3600)

        # Check for improvements
        if current_success_rate > self.best_success_rate:
            self.best_success_rate = current_success_rate
            self.consecutive_improvements += 1
            self._callback_logger.info(f"🎉 New best success rate: {current_success_rate:.3f}")
        else:
            self.consecutive_improvements = 0

        # Verbose logging
        if self.verbose > 0 and current_time - self.last_log_time > 30:  # Every 30 seconds
            self._verbose_log(current_success_rate, elapsed_time)
            self.last_log_time = current_time

    def _verbose_log(self, success_rate: float, elapsed_time: float) -> None:
        """Verbose logging output."""

        avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0.0
        avg_fuel_eff = np.mean(self.fuel_efficiency) if self.fuel_efficiency else 0.0

        self._callback_logger.info("="*60)
        self._callback_logger.info(f"🚀 DEEP SPACE TRAINING UPDATE - Step {self.num_timesteps:,}")
        self._callback_logger.info(f"⏱️  Training time: {elapsed_time/3600:.2f} hours")
        self._callback_logger.info(f"📊 Episodes completed: {self.episodes_completed}")
        self._callback_logger.info(f"🎯 Success rate: {success_rate:.1%}")
        self._callback_logger.info(f"🏆 Successful dockings: {self.successful_dockings}")
        self._callback_logger.info(f"💰 Average reward: {avg_reward:.2f}")
        self._callback_logger.info(f"⛽ Fuel efficiency: {avg_fuel_eff:.3f}")
        self._callback_logger.info("="*60)

    def _generate_plots(self) -> None:
        """Generate training progress plots."""

        if len(self.episode_rewards) < 10:
            return

        try:
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f'Deep Space Training Progress - Step {self.num_timesteps:,}', fontsize=16)

            # Episode rewards
            axes[0, 0].plot(list(self.episode_rewards))
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)

            # Success rate
            if len(self.success_rate) > 1:
                success_window = min(50, len(self.success_rate))
                rolling_success = [np.mean(list(self.success_rate)[max(0, i-success_window):i+1])
                                 for i in range(len(self.success_rate))]
                axes[0, 1].plot(rolling_success)
                axes[0, 1].set_title(f'Success Rate (rolling {success_window})')
                axes[0, 1].set_ylabel('Success Rate')
                axes[0, 1].set_ylim(0, 1)
                axes[0, 1].grid(True)

            # Fuel efficiency
            if len(self.fuel_efficiency) > 0:
                axes[0, 2].plot(list(self.fuel_efficiency))
                axes[0, 2].set_title('Fuel Efficiency')
                axes[0, 2].set_ylabel('Efficiency')
                axes[0, 2].grid(True)

            # Episode lengths
            axes[1, 0].plot(list(self.episode_lengths))
            axes[1, 0].set_title('Episode Lengths')
            axes[1, 0].set_ylabel('Steps')
            axes[1, 0].grid(True)

            # Safety violations
            if len(self.safety_violations) > 0:
                violation_window = min(50, len(self.safety_violations))
                rolling_violations = [np.mean(list(self.safety_violations)[max(0, i-violation_window):i+1])
                                    for i in range(len(self.safety_violations))]
                axes[1, 1].plot(rolling_violations)
                axes[1, 1].set_title(f'Safety Violation Rate (rolling {violation_window})')
                axes[1, 1].set_ylabel('Violation Rate')
                axes[1, 1].grid(True)

            # Docking precision
            if len(self.docking_precision) > 0:
                axes[1, 2].plot(list(self.docking_precision))
                axes[1, 2].set_title('Docking Precision')
                axes[1, 2].set_ylabel('Precision (m)')
                axes[1, 2].grid(True)

            plt.tight_layout()

            # Save plot
            plot_path = self.log_dir / "plots" / f"training_progress_{self.num_timesteps}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            # Log figure to tensorboard if possible
            try:
                self.logger.record("deep_space/training_progress", Figure(fig, close=True), exclude=("stdout",))
            except:
                pass

        except Exception as e:
            self._callback_logger.warning(f"Failed to generate plots: {e}")

    def save_metrics(self) -> None:
        """Save metrics to file."""

        metrics_data = {
            'episode_rewards': list(self.episode_rewards),
            'episode_lengths': list(self.episode_lengths),
            'success_rate': list(self.success_rate),
            'fuel_efficiency': list(self.fuel_efficiency),
            'safety_violations': list(self.safety_violations),
            'docking_precision': list(self.docking_precision),
            'communication_delay_performance': list(self.communication_delay_performance),
            'autonomous_decision_quality': list(self.autonomous_decision_quality),
            'robustness_scores': list(self.robustness_scores),
            'episodes_completed': self.episodes_completed,
            'successful_dockings': self.successful_dockings,
            'best_success_rate': self.best_success_rate,
            'training_timesteps': self.num_timesteps
        }

        metrics_path = self.log_dir / "metrics" / f"metrics_{self.num_timesteps}.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics_data, f, indent=2)


class CurriculumLearningCallback(BaseCallback):
    """
    Callback for managing curriculum learning progression.

    This callback automatically adjusts the difficulty of the training
    environment based on the agent's performance, implementing a
    curriculum learning approach for spacecraft docking.
    """

    def __init__(self,
                 difficulty_stages: List[float] = [0.1, 0.3, 0.5, 0.7, 1.0],
                 progression_threshold: float = 0.8,
                 stability_window: int = 10000,
                 min_episodes_per_stage: int = 100,
                 verbose: int = 1):
        """
        Initialize curriculum learning callback.

        Args:
            difficulty_stages: List of difficulty levels (0.0 to 1.0)
            progression_threshold: Success rate needed to advance (0.0 to 1.0)
            stability_window: Steps to evaluate performance stability
            min_episodes_per_stage: Minimum episodes before considering advancement
            verbose: Verbosity level
        """
        super().__init__(verbose)

        self.difficulty_stages = difficulty_stages
        self.progression_threshold = progression_threshold
        self.stability_window = stability_window
        self.min_episodes_per_stage = min_episodes_per_stage

        self.current_stage = 0
        self.current_difficulty = difficulty_stages[0]
        self.stage_start_step = 0
        self.episodes_in_stage = 0
        self.success_history = deque(maxlen=100)

        self._callback_logger = logging.getLogger(__name__)

    def _on_training_start(self) -> None:
        """Called when training starts."""
        self._callback_logger.info("📚 Curriculum Learning Started")
        self._callback_logger.info(f"Difficulty stages: {self.difficulty_stages}")
        self._callback_logger.info(f"Starting difficulty: {self.current_difficulty}")
        self._callback_logger.info(f"Progression threshold: {self.progression_threshold}")

        # Set initial difficulty in environment
        self._update_environment_difficulty()

    def _on_step(self) -> bool:
        """Called after each step."""

        # Check if we should evaluate progression
        if (self.num_timesteps - self.stage_start_step) >= self.stability_window:
            if self.episodes_in_stage >= self.min_episodes_per_stage:
                self._evaluate_progression()

        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout."""
        if hasattr(self.locals, 'infos') and self.locals['infos']:
            for info in self.locals['infos']:
                if info and info.get('episode'):
                    self.episodes_in_stage += 1

                    # Track success
                    is_success = info.get('is_success', False) or info.get('docked', False)
                    self.success_history.append(1.0 if is_success else 0.0)

    def _evaluate_progression(self) -> None:
        """Evaluate whether to progress to next difficulty stage."""

        if self.current_stage >= len(self.difficulty_stages) - 1:
            return  # Already at maximum difficulty

        if len(self.success_history) < 20:
            return  # Not enough data

        # Calculate recent success rate
        recent_success_rate = np.mean(list(self.success_history)[-50:])

        self._callback_logger.info(f"📊 Evaluating curriculum progression:")
        self._callback_logger.info(f"   Current stage: {self.current_stage + 1}/{len(self.difficulty_stages)}")
        self._callback_logger.info(f"   Current difficulty: {self.current_difficulty}")
        self._callback_logger.info(f"   Recent success rate: {recent_success_rate:.3f}")
        self._callback_logger.info(f"   Episodes in stage: {self.episodes_in_stage}")

        # Check if ready for progression
        if recent_success_rate >= self.progression_threshold:
            self._advance_curriculum_stage()
        else:
            self._callback_logger.info(f"   Not ready to advance (need {self.progression_threshold:.3f})")

    def _advance_curriculum_stage(self) -> None:
        """Advance to the next curriculum stage."""

        self.current_stage += 1
        self.current_difficulty = self.difficulty_stages[self.current_stage]
        self.stage_start_step = self.num_timesteps
        self.episodes_in_stage = 0

        self._callback_logger.info("🎓 CURRICULUM ADVANCEMENT!")
        self._callback_logger.info(f"   Advanced to stage: {self.current_stage + 1}/{len(self.difficulty_stages)}")
        self._callback_logger.info(f"   New difficulty: {self.current_difficulty}")

        # Update environment difficulty
        self._update_environment_difficulty()

        # Log to tensorboard
        self.logger.record("curriculum/stage", self.current_stage)
        self.logger.record("curriculum/difficulty", self.current_difficulty)

    def _update_environment_difficulty(self) -> None:
        """Update the difficulty in the training environment."""

        try:
            if hasattr(self.training_env, 'env_method'):
                self.training_env.env_method('set_difficulty', self.current_difficulty)
            elif hasattr(self.training_env, 'set_difficulty'):
                self.training_env.set_difficulty(self.current_difficulty)
        except Exception as e:
            self._callback_logger.warning(f"Failed to update environment difficulty: {e}")


class EarlyStoppingCallback(BaseCallback):
    """
    Early stopping callback based on deep space mission-critical metrics.

    This callback implements intelligent early stopping that considers
    mission success criteria specific to spacecraft docking operations.
    """

    def __init__(self,
                 min_success_rate: float = 0.95,
                 min_fuel_efficiency: float = 0.8,
                 max_safety_violations: float = 0.05,
                 patience_steps: int = 100000,
                 evaluation_window: int = 50,
                 verbose: int = 1):
        """
        Initialize early stopping callback.

        Args:
            min_success_rate: Minimum success rate for mission readiness
            min_fuel_efficiency: Minimum fuel efficiency requirement
            max_safety_violations: Maximum acceptable safety violation rate
            patience_steps: Steps to wait after criteria met before stopping
            evaluation_window: Window size for performance evaluation
            verbose: Verbosity level
        """
        super().__init__(verbose)

        self.min_success_rate = min_success_rate
        self.min_fuel_efficiency = min_fuel_efficiency
        self.max_safety_violations = max_safety_violations
        self.patience_steps = patience_steps
        self.evaluation_window = evaluation_window

        self.success_history = deque(maxlen=evaluation_window)
        self.fuel_efficiency_history = deque(maxlen=evaluation_window)
        self.safety_violation_history = deque(maxlen=evaluation_window)

        self.criteria_met_step = None
        self.mission_ready = False

        self._callback_logger = logging.getLogger(__name__)

    def _on_step(self) -> bool:
        """Called after each step."""

        # Extract metrics from environment
        self._update_metrics()

        # Evaluate mission readiness
        if len(self.success_history) >= self.evaluation_window:
            self._evaluate_mission_readiness()

        # Check early stopping condition
        if self.mission_ready and self.criteria_met_step is not None:
            patience_elapsed = self.num_timesteps - self.criteria_met_step
            if patience_elapsed >= self.patience_steps:
                self._callback_logger.info("🛑 EARLY STOPPING: Mission readiness criteria sustained!")
                return False  # Stop training

        return True

    def _update_metrics(self) -> None:
        """Update metrics from environment."""

        try:
            if hasattr(self.training_env, 'get_attr'):
                infos = self.training_env.get_attr('last_info')
                if infos and infos[0]:
                    info = infos[0]

                    if info.get('episode'):
                        is_success = info.get('is_success', False) or info.get('docked', False)
                        self.success_history.append(1.0 if is_success else 0.0)

                        if 'fuel_efficiency' in info:
                            self.fuel_efficiency_history.append(info['fuel_efficiency'])

                        if 'safety_violation' in info:
                            violation = 1.0 if info['safety_violation'] else 0.0
                            self.safety_violation_history.append(violation)
        except:
            pass

    def _evaluate_mission_readiness(self) -> None:
        """Evaluate if the agent meets mission readiness criteria."""

        # Calculate current performance metrics
        success_rate = np.mean(self.success_history)
        fuel_efficiency = np.mean(self.fuel_efficiency_history) if self.fuel_efficiency_history else 0.0
        violation_rate = np.mean(self.safety_violation_history) if self.safety_violation_history else 1.0

        # Check if all criteria are met
        criteria_met = (
            success_rate >= self.min_success_rate and
            fuel_efficiency >= self.min_fuel_efficiency and
            violation_rate <= self.max_safety_violations
        )

        if criteria_met and not self.mission_ready:
            self.mission_ready = True
            self.criteria_met_step = self.num_timesteps

            self._callback_logger.info("🚀 MISSION READY CRITERIA MET!")
            self._callback_logger.info(f"   Success rate: {success_rate:.3f} (≥ {self.min_success_rate:.3f}) ✅")
            self._callback_logger.info(f"   Fuel efficiency: {fuel_efficiency:.3f} (≥ {self.min_fuel_efficiency:.3f}) ✅")
            self._callback_logger.info(f"   Safety violations: {violation_rate:.3f} (≤ {self.max_safety_violations:.3f}) ✅")
            self._callback_logger.info(f"   Patience period started: {self.patience_steps:,} steps")

        elif not criteria_met and self.mission_ready:
            self.mission_ready = False
            self.criteria_met_step = None

            self._callback_logger.info("⚠️  Mission readiness criteria no longer met")

        # Log current status
        self.logger.record("mission_ready/success_rate", success_rate)
        self.logger.record("mission_ready/fuel_efficiency", fuel_efficiency)
        self.logger.record("mission_ready/safety_violations", violation_rate)
        self.logger.record("mission_ready/criteria_met", float(criteria_met))
