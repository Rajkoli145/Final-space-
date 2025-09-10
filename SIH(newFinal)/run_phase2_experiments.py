#!/usr/bin/env python3
"""
Comprehensive Phase 2 Training Experiment Runner

This script orchestrates complete training experiments for NEW PHASE 2 of the
Spacecraft Docking AI system, featuring cutting-edge AI architectures:

1. Transformer-based decision making
2. Diffusion models for trajectory planning
3. Graph neural networks for fleet coordination
4. Advanced RL techniques (CQL, IQL, Decision Transformers, Multi-Agent, Hierarchical)

The runner provides:
- Multiple experiment configurations
- Automated hyperparameter sweeps
- Performance comparison across architectures
- Comprehensive logging and monitoring
- Result analysis and visualization

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.training.train_phase2_integrated import Phase2IntegratedTrainer, Phase2TrainingConfig
from src.monitoring.phase2_monitor import Phase2Monitor, create_default_monitoring_config


@dataclass
class ExperimentConfig:
    """Configuration for Phase 2 experiments"""

    # Experiment metadata
    name: str
    description: str

    # Architecture selection
    use_transformer: bool = True
    use_diffusion: bool = True
    use_fleet_coordination: bool = True

    # Training parameters
    total_timesteps: int = 10000
    batch_size: int = 32
    learning_rate: float = 1e-4

    # Environment settings
    scenario_type: str = "nominal"  # nominal, emergency, multi_spacecraft, extreme

    # Advanced features
    curriculum_learning: bool = False
    expert_demonstrations: bool = False
    safety_constraints: bool = True

    # Evaluation
    eval_episodes: int = 10
    eval_frequency: int = 1000

    # Resource settings
    device: str = "auto"  # auto, cpu, cuda
    num_workers: int = 4

    # Monitoring
    enable_monitoring: bool = True
    enable_visualization: bool = True
    save_interval: int = 500


class Phase2ExperimentRunner:
    """Orchestrates Phase 2 training experiments"""

    def __init__(self, base_save_dir: str = "experiments/phase2"):
        self.base_save_dir = Path(base_save_dir)
        self.base_save_dir.mkdir(exist_ok=True, parents=True)

        # Setup logging
        self.logger = self._setup_logging()

        # Experiment tracking
        self.experiments = []
        self.results = {}

        # Default experiments
        self.default_experiments = self._create_default_experiments()

    def _setup_logging(self) -> logging.Logger:
        """Setup comprehensive logging"""
        logger = logging.getLogger("Phase2ExperimentRunner")
        logger.setLevel(logging.INFO)

        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        log_file = self.base_save_dir / f"experiment_runner_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger

    def _create_default_experiments(self) -> List[ExperimentConfig]:
        """Create default experiment configurations"""
        experiments = []

        # 1. Baseline - Individual Architecture Tests
        experiments.extend([
            ExperimentConfig(
                name="transformer_only",
                description="Transformer-only baseline",
                use_transformer=True,
                use_diffusion=False,
                use_fleet_coordination=False,
                total_timesteps=5000,
                batch_size=16
            ),

            ExperimentConfig(
                name="diffusion_only",
                description="Diffusion planning only baseline",
                use_transformer=False,
                use_diffusion=True,
                use_fleet_coordination=False,
                total_timesteps=5000,
                batch_size=16
            ),

            ExperimentConfig(
                name="fleet_coordination_only",
                description="Fleet coordination GNN only baseline",
                use_transformer=False,
                use_diffusion=False,
                use_fleet_coordination=True,
                total_timesteps=5000,
                batch_size=16
            )
        ])

        # 2. Integrated System Tests
        experiments.extend([
            ExperimentConfig(
                name="full_integration",
                description="Full Phase 2 integration - all architectures",
                use_transformer=True,
                use_diffusion=True,
                use_fleet_coordination=True,
                total_timesteps=10000,
                batch_size=32
            ),

            ExperimentConfig(
                name="transformer_diffusion",
                description="Transformer + Diffusion integration",
                use_transformer=True,
                use_diffusion=True,
                use_fleet_coordination=False,
                total_timesteps=8000,
                batch_size=24
            ),

            ExperimentConfig(
                name="transformer_fleet",
                description="Transformer + Fleet coordination integration",
                use_transformer=True,
                use_diffusion=False,
                use_fleet_coordination=True,
                total_timesteps=8000,
                batch_size=24
            )
        ])

        # 3. Scenario Variations
        scenarios = ["nominal", "emergency", "multi_spacecraft", "extreme"]
        for scenario in scenarios:
            experiments.append(
                ExperimentConfig(
                    name=f"full_integration_{scenario}",
                    description=f"Full integration tested on {scenario} scenario",
                    use_transformer=True,
                    use_diffusion=True,
                    use_fleet_coordination=True,
                    scenario_type=scenario,
                    total_timesteps=8000,
                    batch_size=32
                )
            )

        # 4. Advanced Feature Tests
        experiments.extend([
            ExperimentConfig(
                name="curriculum_learning",
                description="Full integration with curriculum learning",
                use_transformer=True,
                use_diffusion=True,
                use_fleet_coordination=True,
                curriculum_learning=True,
                total_timesteps=12000,
                batch_size=32
            ),

            ExperimentConfig(
                name="expert_demonstrations",
                description="Full integration with expert demonstrations",
                use_transformer=True,
                use_diffusion=True,
                use_fleet_coordination=True,
                expert_demonstrations=True,
                total_timesteps=8000,
                batch_size=32
            ),

            ExperimentConfig(
                name="safety_constrained",
                description="Full integration with enhanced safety constraints",
                use_transformer=True,
                use_diffusion=True,
                use_fleet_coordination=True,
                safety_constraints=True,
                total_timesteps=10000,
                batch_size=32
            )
        ])

        # 5. Hyperparameter Variations
        learning_rates = [1e-5, 1e-4, 3e-4, 1e-3]
        batch_sizes = [16, 32, 64]

        for lr in learning_rates:
            for bs in batch_sizes:
                experiments.append(
                    ExperimentConfig(
                        name=f"hyperparams_lr{lr}_bs{bs}",
                        description=f"Hyperparameter test: LR={lr}, BS={bs}",
                        use_transformer=True,
                        use_diffusion=True,
                        use_fleet_coordination=True,
                        learning_rate=lr,
                        batch_size=bs,
                        total_timesteps=6000
                    )
                )

        return experiments

    def run_single_experiment(self, config: ExperimentConfig) -> Dict[str, Any]:
        """Run a single experiment with the given configuration"""

        self.logger.info(f"🚀 Starting experiment: {config.name}")
        self.logger.info(f"   Description: {config.description}")

        # Create experiment directory
        exp_dir = self.base_save_dir / config.name
        exp_dir.mkdir(exist_ok=True, parents=True)

        # Save experiment config
        config_file = exp_dir / "experiment_config.json"
        with open(config_file, 'w') as f:
            json.dump(asdict(config), f, indent=2)

        try:
            # Create training configuration
            training_config = Phase2TrainingConfig(
                total_timesteps=config.total_timesteps,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                eval_episodes=config.eval_episodes,
                eval_frequency=config.eval_frequency,
                save_dir=exp_dir,
                save_frequency=config.save_interval,

                # Architecture selection
                transformer=config.use_transformer,
                diffusion=config.use_diffusion,
                fleet_coordination=config.use_fleet_coordination,

                # Advanced features
                curriculum_learning=config.curriculum_learning,
                expert_demonstrations=config.expert_demonstrations,
                safety_constraints=config.safety_constraints,

                # Monitoring
                use_wandb=False  # Use our custom monitoring instead
            )

            # Create mock environments (replace with actual environments)
            env = self._create_mock_environment(config.scenario_type)
            eval_env = self._create_mock_environment(config.scenario_type)

            # Setup monitoring
            monitor = None
            if config.enable_monitoring:
                monitor_config = create_default_monitoring_config(
                    save_dir=str(exp_dir / "monitoring")
                )
                monitor_config.enable_visualization = config.enable_visualization
                monitor = Phase2Monitor(monitor_config)
                monitor.start_monitoring()

            # Create and run trainer
            trainer = Phase2IntegratedTrainer(training_config, env, eval_env)

            # Connect monitoring if enabled
            if monitor:
                # Override trainer's logging to connect with monitor
                original_log_method = trainer._log_training_metrics

                def monitored_log_method(losses, timestep, episode_reward):
                    # Call original logging
                    original_log_method(losses, timestep, episode_reward)

                    # Update monitor
                    monitor_metrics = {**losses, 'episode_reward': episode_reward}
                    monitor.update_training_metrics(monitor_metrics)

                trainer._log_training_metrics = monitored_log_method

            # Run training
            start_time = time.time()
            training_results = trainer.train()
            training_time = time.time() - start_time

            # Final evaluation
            final_eval = trainer.evaluate()

            # Stop monitoring
            if monitor:
                monitor.stop_monitoring()

            # Compile experiment results
            experiment_results = {
                'config': asdict(config),
                'training_results': training_results,
                'final_evaluation': final_eval,
                'training_time': training_time,
                'timestamp': datetime.now().isoformat(),
                'status': 'SUCCESS'
            }

            # Save results
            results_file = exp_dir / "experiment_results.json"
            with open(results_file, 'w') as f:
                json.dump(experiment_results, f, indent=2)

            self.logger.info(f"✅ Experiment {config.name} completed successfully!")
            self.logger.info(f"   Training time: {training_time:.2f}s")
            self.logger.info(f"   Final success rate: {final_eval.get('eval/success_rate', 0.0):.3f}")
            self.logger.info(f"   Results saved to: {exp_dir}")

            return experiment_results

        except Exception as e:
            self.logger.error(f"❌ Experiment {config.name} failed: {str(e)}")

            # Save error information
            error_results = {
                'config': asdict(config),
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'status': 'FAILED'
            }

            error_file = exp_dir / "experiment_error.json"
            with open(error_file, 'w') as f:
                json.dump(error_results, f, indent=2)

            return error_results

    def _create_mock_environment(self, scenario_type: str):
        """Create mock environment for testing (replace with actual environment)"""
        from unittest.mock import Mock
        import numpy as np

        mock_env = Mock()
        mock_env.reset.return_value = np.random.randn(64)

        # Customize based on scenario type
        if scenario_type == "emergency":
            mock_env.step.return_value = (
                np.random.randn(64),  # next_obs
                np.random.uniform(-2, 1),  # reward (more challenging)
                np.random.random() < 0.1,  # done
                {'success': np.random.random() < 0.3, 'collision': np.random.random() < 0.1}
            )
        elif scenario_type == "multi_spacecraft":
            mock_env.step.return_value = (
                np.random.randn(64),
                np.random.uniform(-1, 2),
                np.random.random() < 0.08,
                {'success': np.random.random() < 0.6, 'collision': np.random.random() < 0.05}
            )
        elif scenario_type == "extreme":
            mock_env.step.return_value = (
                np.random.randn(64),
                np.random.uniform(-3, 0.5),  # Very challenging
                np.random.random() < 0.15,
                {'success': np.random.random() < 0.2, 'collision': np.random.random() < 0.2}
            )
        else:  # nominal
            mock_env.step.return_value = (
                np.random.randn(64),
                np.random.uniform(-0.5, 2),  # Easier rewards
                np.random.random() < 0.05,
                {'success': np.random.random() < 0.8, 'collision': np.random.random() < 0.02}
            )

        mock_env.action_space.sample.return_value = np.random.randn(6)
        return mock_env

    def run_experiment_suite(self, experiments: Optional[List[ExperimentConfig]] = None) -> Dict[str, Any]:
        """Run a complete suite of experiments"""

        if experiments is None:
            experiments = self.default_experiments

        self.logger.info(f"🚀 Starting Phase 2 Experiment Suite")
        self.logger.info(f"   Total experiments: {len(experiments)}")
        self.logger.info(f"   Base save directory: {self.base_save_dir}")

        suite_start_time = time.time()
        suite_results = {
            'start_time': datetime.now().isoformat(),
            'total_experiments': len(experiments),
            'experiment_results': {},
            'summary_statistics': {}
        }

        # Run experiments
        successful_experiments = 0
        failed_experiments = 0

        for i, exp_config in enumerate(experiments):
            self.logger.info(f"\n--- Experiment {i+1}/{len(experiments)} ---")

            result = self.run_single_experiment(exp_config)
            suite_results['experiment_results'][exp_config.name] = result

            if result['status'] == 'SUCCESS':
                successful_experiments += 1
            else:
                failed_experiments += 1

        # Calculate suite statistics
        suite_time = time.time() - suite_start_time

        suite_results.update({
            'end_time': datetime.now().isoformat(),
            'total_time': suite_time,
            'successful_experiments': successful_experiments,
            'failed_experiments': failed_experiments,
            'success_rate': successful_experiments / len(experiments)
        })

        # Generate summary statistics
        self._generate_suite_summary(suite_results)

        # Save suite results
        suite_file = self.base_save_dir / f"experiment_suite_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(suite_file, 'w') as f:
            json.dump(suite_results, f, indent=2)

        self.logger.info(f"\n🏆 Phase 2 Experiment Suite Completed!")
        self.logger.info(f"   Total time: {suite_time/3600:.2f} hours")
        self.logger.info(f"   Successful experiments: {successful_experiments}/{len(experiments)}")
        self.logger.info(f"   Results saved to: {suite_file}")

        return suite_results

    def _generate_suite_summary(self, suite_results: Dict[str, Any]):
        """Generate summary analysis of experiment suite"""

        successful_results = [
            result for result in suite_results['experiment_results'].values()
            if result['status'] == 'SUCCESS'
        ]

        if not successful_results:
            self.logger.warning("No successful experiments to analyze")
            return

        # Performance analysis
        success_rates = [
            result['final_evaluation'].get('eval/success_rate', 0.0)
            for result in successful_results
        ]

        training_times = [
            result['training_time']
            for result in successful_results
        ]

        # Architecture comparison
        architecture_performance = {}
        for result in successful_results:
            config = result['config']
            arch_key = f"T{int(config['use_transformer'])}D{int(config['use_diffusion'])}F{int(config['use_fleet_coordination'])}"

            if arch_key not in architecture_performance:
                architecture_performance[arch_key] = []

            architecture_performance[arch_key].append(result['final_evaluation'].get('eval/success_rate', 0.0))

        # Calculate statistics
        suite_results['summary_statistics'] = {
            'mean_success_rate': np.mean(success_rates),
            'std_success_rate': np.std(success_rates),
            'best_success_rate': np.max(success_rates),
            'worst_success_rate': np.min(success_rates),
            'mean_training_time': np.mean(training_times),
            'total_training_time': np.sum(training_times),
            'architecture_performance': {
                arch: {
                    'mean': np.mean(rates),
                    'std': np.std(rates),
                    'count': len(rates)
                }
                for arch, rates in architecture_performance.items()
            }
        }

        # Find best experiments
        best_exp = max(successful_results, key=lambda x: x['final_evaluation'].get('eval/success_rate', 0.0))
        suite_results['best_experiment'] = {
            'name': best_exp['config']['name'],
            'success_rate': best_exp['final_evaluation'].get('eval/success_rate', 0.0),
            'description': best_exp['config']['description']
        }

        # Generate visualization
        self._create_summary_plots(suite_results)

    def _create_summary_plots(self, suite_results: Dict[str, Any]):
        """Create summary visualization plots"""

        try:
            # Set style
            plt.style.use('seaborn-v0_8')
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('NEW PHASE 2 - Experiment Suite Results', fontsize=16, fontweight='bold')

            successful_results = [
                result for result in suite_results['experiment_results'].values()
                if result['status'] == 'SUCCESS'
            ]

            if not successful_results:
                return

            # Plot 1: Success Rate Distribution
            success_rates = [result['final_evaluation'].get('eval/success_rate', 0.0) for result in successful_results]
            axes[0, 0].hist(success_rates, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 0].set_title('Success Rate Distribution')
            axes[0, 0].set_xlabel('Success Rate')
            axes[0, 0].set_ylabel('Number of Experiments')
            axes[0, 0].axvline(np.mean(success_rates), color='red', linestyle='--', label=f'Mean: {np.mean(success_rates):.3f}')
            axes[0, 0].legend()

            # Plot 2: Training Time vs Success Rate
            training_times = [result['training_time'] / 60 for result in successful_results]  # Convert to minutes
            axes[0, 1].scatter(training_times, success_rates, alpha=0.6, s=50)
            axes[0, 1].set_title('Training Time vs Success Rate')
            axes[0, 1].set_xlabel('Training Time (minutes)')
            axes[0, 1].set_ylabel('Success Rate')

            # Add trend line
            z = np.polyfit(training_times, success_rates, 1)
            p = np.poly1d(z)
            axes[0, 1].plot(training_times, p(training_times), "r--", alpha=0.8)

            # Plot 3: Architecture Performance Comparison
            arch_perf = suite_results['summary_statistics']['architecture_performance']
            if arch_perf:
                arch_names = list(arch_perf.keys())
                arch_means = [arch_perf[name]['mean'] for name in arch_names]
                arch_stds = [arch_perf[name]['std'] for name in arch_names]

                axes[1, 0].bar(arch_names, arch_means, yerr=arch_stds, capsize=5, alpha=0.7, color='lightgreen')
                axes[1, 0].set_title('Architecture Performance Comparison')
                axes[1, 0].set_xlabel('Architecture Configuration')
                axes[1, 0].set_ylabel('Mean Success Rate')
                axes[1, 0].tick_params(axis='x', rotation=45)

            # Plot 4: Experiment Status Summary
            statuses = [result['status'] for result in suite_results['experiment_results'].values()]
            status_counts = {status: statuses.count(status) for status in set(statuses)}

            axes[1, 1].pie(status_counts.values(), labels=status_counts.keys(), autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('Experiment Status Summary')

            plt.tight_layout()

            # Save plot
            plot_file = self.base_save_dir / f"experiment_suite_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()

            self.logger.info(f"📊 Summary plots saved to: {plot_file}")

        except Exception as e:
            self.logger.error(f"Failed to create summary plots: {e}")

    def create_custom_experiment(self, **kwargs) -> ExperimentConfig:
        """Create a custom experiment configuration"""

        defaults = {
            'name': f"custom_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'description': "Custom experiment configuration",
            'use_transformer': True,
            'use_diffusion': True,
            'use_fleet_coordination': True,
            'total_timesteps': 10000,
            'batch_size': 32,
            'learning_rate': 1e-4
        }

        # Update defaults with provided kwargs
        defaults.update(kwargs)

        return ExperimentConfig(**defaults)


def main():
    """Main entry point for experiment runner"""

    parser = argparse.ArgumentParser(description="NEW PHASE 2 - Experiment Runner")
    parser.add_argument('--mode', choices=['single', 'suite', 'custom'], default='suite',
                       help='Experiment mode: single, suite, or custom')
    parser.add_argument('--experiment', type=str,
                       help='Specific experiment name (for single mode)')
    parser.add_argument('--save-dir', type=str, default='experiments/phase2',
                       help='Base directory for saving results')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick experiments with reduced timesteps')
    parser.add_argument('--config', type=str,
                       help='Path to custom experiment configuration file')

    args = parser.parse_args()

    # Create experiment runner
    runner = Phase2ExperimentRunner(args.save_dir)

    print("🚀 NEW PHASE 2 - Spacecraft Docking AI Experiment Runner")
    print("=" * 60)

    if args.mode == 'suite':
        # Run full experiment suite
        experiments = runner.default_experiments

        # Quick mode - reduce timesteps for faster testing
        if args.quick:
            for exp in experiments:
                exp.total_timesteps = min(1000, exp.total_timesteps // 5)
            print("⚡ Quick mode: Reduced timesteps for faster testing")

        suite_results = runner.run_experiment_suite(experiments)

        print(f"\n🏆 Experiment Suite Results Summary:")
        print(f"   Total experiments: {suite_results['total_experiments']}")
        print(f"   Successful: {suite_results['successful_experiments']}")
        print(f"   Failed: {suite_results['failed_experiments']}")
        print(f"   Success rate: {suite_results['success_rate']:.1%}")
        print(f"   Total time: {suite_results['total_time']/3600:.2f} hours")

        if 'best_experiment' in suite_results:
            best = suite_results['best_experiment']
            print(f"   Best experiment: {best['name']} (Success rate: {best['success_rate']:.3f})")

    elif args.mode == 'single':
        # Run single experiment
        if not args.experiment:
            print("❌ Please specify experiment name with --experiment")
            return

        # Find experiment by name
        experiment = None
        for exp in runner.default_experiments:
            if exp.name == args.experiment:
                experiment = exp
                break

        if not experiment:
            print(f"❌ Experiment '{args.experiment}' not found")
            print("Available experiments:")
            for exp in runner.default_experiments:
                print(f"   - {exp.name}: {exp.description}")
            return

        if args.quick:
            experiment.total_timesteps = min(1000, experiment.total_timesteps // 5)

        result = runner.run_single_experiment(experiment)

        if result['status'] == 'SUCCESS':
            print(f"\n✅ Experiment completed successfully!")
            print(f"   Final success rate: {result['final_evaluation'].get('eval/success_rate', 0.0):.3f}")
            print(f"   Training time: {result['training_time']:.2f}s")
        else:
            print(f"\n❌ Experiment failed: {result.get('error', 'Unknown error')}")

    elif args.mode == 'custom':
        # Custom experiment from config file
        if not args.config:
            print("❌ Please specify config file with --config")
            return

        try:
            with open(args.config, 'r') as f:
                custom_config = json.load(f)

            experiment = runner.create_custom_experiment(**custom_config)

            if args.quick:
                experiment.total_timesteps = min(1000, experiment.total_timesteps // 5)

            result = runner.run_single_experiment(experiment)

            if result['status'] == 'SUCCESS':
                print(f"\n✅ Custom experiment completed successfully!")
                print(f"   Final success rate: {result['final_evaluation'].get('eval/success_rate', 0.0):.3f}")
            else:
                print(f"\n❌ Custom experiment failed: {result.get('error', 'Unknown error')}")

        except Exception as e:
            print(f"❌ Failed to load custom config: {e}")

    print("\n🎯 Phase 2 Experiment Runner completed!")


if __name__ == "__main__":
    main()
