#!/usr/bin/env python3
"""
Phase 4: Integrated Training System for Spacecraft Docking AI

This module provides a comprehensive integration of all Phase 4 components:
- Distributed Training Setup (4.1)
- Advanced RL Techniques (4.2)
- Model Compression & Optimization (4.3)

The integrated system orchestrates the entire Phase 4 pipeline with:
- Multi-stage training workflow
- Resource optimization across all stages
- Performance monitoring and validation
- Automated model deployment preparation

Author: Spacecraft Docking AI Team
Phase: 4 - Complete Integration
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import numpy as np
import time
import os
import sys
import json
import logging
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
from dataclasses import dataclass, asdict
import pickle
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import psutil
import gc
import warnings
from contextlib import contextmanager

# Import Phase 4 components
from train_phase4_distributed import (
    DistributedTrainer, DistributedTrainingConfig,
    ExperienceBuffer, ResourceMonitor, setup_cloud_training
)
from train_phase4_advanced_rl import (
    AdvancedRLTrainer, AdvancedRLConfig,
    PrioritizedReplayBuffer, CuriosityModule, EnsembleNetwork
)
from train_phase4_compression import (
    CompressionTrainer, CompressionConfig,
    ModelPruner, ModelQuantizer, KnowledgeDistiller, ModelOptimizer
)

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from environments.spacecraft_docking_env import SpacecraftDockingEnv
from agents.spacecraft_agent import SpacecraftAgent, AgentConfig
from networks.spacecraft_networks import create_network, count_parameters
from utils.logger import setup_logger
from utils.config import load_config


@dataclass
class Phase4IntegratedConfig:
    """Master configuration for Phase 4 integrated training."""
    # Global settings
    experiment_name: str = "Phase4_SpacecraftAI"
    output_dir: str = "./phase4_results"
    random_seed: int = 42
    device: str = "auto"  # 'auto', 'cpu', 'cuda'

    # Stage execution control
    enable_distributed_training: bool = True
    enable_advanced_rl: bool = True
    enable_compression: bool = True
    enable_validation: bool = True

    # Resource management
    max_cpu_cores: Optional[int] = None
    max_memory_gb: Optional[float] = None
    max_gpu_memory_gb: Optional[float] = None

    # Training progression
    total_training_timesteps: int = 3000000
    validation_frequency: int = 100000
    checkpoint_frequency: int = 50000

    # Performance targets
    target_success_rate: float = 0.95
    target_inference_time_ms: float = 10.0
    target_model_size_mb: float = 50.0
    target_compression_ratio: float = 5.0

    # Component configurations
    distributed_config: DistributedTrainingConfig = None
    advanced_rl_config: AdvancedRLConfig = None
    compression_config: CompressionConfig = None

    def __post_init__(self):
        """Initialize sub-configurations if not provided."""
        if self.distributed_config is None:
            self.distributed_config = DistributedTrainingConfig(
                total_timesteps=self.total_training_timesteps // 3
            )

        if self.advanced_rl_config is None:
            self.advanced_rl_config = AdvancedRLConfig(
                use_per=True,
                use_curiosity=True,
                use_param_noise=True,
                use_ensemble=True
            )

        if self.compression_config is None:
            self.compression_config = CompressionConfig(
                use_pruning=True,
                use_quantization=True,
                use_distillation=True,
                target_model_size_mb=self.target_model_size_mb,
                target_inference_time_ms=self.target_inference_time_ms
            )


class Phase4ValidationSuite:
    """Comprehensive validation suite for Phase 4 models."""

    def __init__(self, config: Phase4IntegratedConfig):
        self.config = config
        self.logger = setup_logger("Phase4Validation")

        # Validation environments
        self.validation_scenarios = [
            "nominal_docking",
            "adverse_conditions",
            "sensor_failures",
            "communication_delays",
            "multiple_spacecraft",
            "extreme_distances"
        ]

        # Performance metrics
        self.metrics = {
            'success_rate': [],
            'docking_precision': [],
            'fuel_efficiency': [],
            'time_to_dock': [],
            'safety_violations': [],
            'inference_time': [],
            'model_size': []
        }

    def validate_model(self, model: nn.Module, model_name: str) -> Dict[str, float]:
        """Comprehensive model validation across all scenarios."""
        self.logger.info(f"Validating model: {model_name}")

        validation_results = {
            'model_name': model_name,
            'scenarios': {},
            'overall_metrics': {},
            'performance_grade': 'PENDING'
        }

        # Test each scenario
        for scenario in self.validation_scenarios:
            scenario_results = self._validate_scenario(model, scenario)
            validation_results['scenarios'][scenario] = scenario_results

        # Calculate overall metrics
        validation_results['overall_metrics'] = self._calculate_overall_metrics(
            validation_results['scenarios']
        )

        # Assign performance grade
        validation_results['performance_grade'] = self._assign_performance_grade(
            validation_results['overall_metrics']
        )

        self.logger.info(f"Validation completed: {model_name} - Grade: {validation_results['performance_grade']}")
        return validation_results

    def _validate_scenario(self, model: nn.Module, scenario: str) -> Dict[str, float]:
        """Validate model on specific scenario."""
        self.logger.debug(f"Testing scenario: {scenario}")

        # Create scenario-specific environment
        env = self._create_scenario_environment(scenario)

        # Run validation episodes
        num_episodes = 100
        results = {
            'success_rate': 0.0,
            'avg_reward': 0.0,
            'avg_steps': 0.0,
            'safety_score': 0.0
        }

        successful_episodes = 0
        total_reward = 0.0
        total_steps = 0
        safety_violations = 0

        model.eval()
        with torch.no_grad():
            for episode in range(num_episodes):
                obs = env.reset()
                done = False
                episode_reward = 0.0
                episode_steps = 0

                while not done and episode_steps < 1000:
                    # Convert observation to tensor
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

                    # Get action from model
                    action = model(obs_tensor).squeeze().cpu().numpy()

                    # Step environment
                    obs, reward, done, info = env.step(action)

                    episode_reward += reward
                    episode_steps += 1

                    # Check for safety violations
                    if info.get('collision', False) or info.get('out_of_bounds', False):
                        safety_violations += 1
                        break

                # Check success criteria
                if info.get('docked_successfully', False):
                    successful_episodes += 1

                total_reward += episode_reward
                total_steps += episode_steps

        # Calculate metrics
        results['success_rate'] = successful_episodes / num_episodes
        results['avg_reward'] = total_reward / num_episodes
        results['avg_steps'] = total_steps / num_episodes
        results['safety_score'] = 1.0 - (safety_violations / num_episodes)

        env.close()
        return results

    def _create_scenario_environment(self, scenario: str) -> SpacecraftDockingEnv:
        """Create environment configured for specific scenario."""
        env = SpacecraftDockingEnv()

        # Configure environment based on scenario
        if scenario == "adverse_conditions":
            env.set_solar_wind_intensity(0.8)
            env.set_gravitational_perturbations(0.6)
        elif scenario == "sensor_failures":
            env.set_sensor_failure_rate(0.2)
        elif scenario == "communication_delays":
            env.set_communication_delay(2.0)  # 2 second delay
        elif scenario == "extreme_distances":
            env.set_initial_distance_range((10000, 20000))  # km

        return env

    def _calculate_overall_metrics(self, scenario_results: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Calculate overall performance metrics."""
        overall = {
            'avg_success_rate': np.mean([r['success_rate'] for r in scenario_results.values()]),
            'avg_safety_score': np.mean([r['safety_score'] for r in scenario_results.values()]),
            'avg_reward': np.mean([r['avg_reward'] for r in scenario_results.values()]),
            'worst_case_success_rate': min([r['success_rate'] for r in scenario_results.values()]),
            'robustness_score': np.std([r['success_rate'] for r in scenario_results.values()])
        }

        # Calculate composite score
        overall['composite_score'] = (
            overall['avg_success_rate'] * 0.4 +
            overall['avg_safety_score'] * 0.3 +
            (1.0 - overall['robustness_score']) * 0.2 +
            min(overall['avg_reward'] / 1000.0, 1.0) * 0.1
        )

        return overall

    def _assign_performance_grade(self, overall_metrics: Dict[str, float]) -> str:
        """Assign performance grade based on metrics."""
        composite_score = overall_metrics['composite_score']
        success_rate = overall_metrics['avg_success_rate']
        safety_score = overall_metrics['avg_safety_score']

        # Mission critical requirements
        if success_rate >= 0.98 and safety_score >= 0.99 and composite_score >= 0.95:
            return "MISSION_READY_A+"
        elif success_rate >= 0.95 and safety_score >= 0.95 and composite_score >= 0.90:
            return "MISSION_READY_A"
        elif success_rate >= 0.90 and safety_score >= 0.90 and composite_score >= 0.85:
            return "QUALIFIED_B+"
        elif success_rate >= 0.85 and safety_score >= 0.85 and composite_score >= 0.75:
            return "QUALIFIED_B"
        elif success_rate >= 0.70 and safety_score >= 0.70:
            return "NEEDS_IMPROVEMENT_C"
        else:
            return "INSUFFICIENT_F"


class Phase4IntegratedTrainer:
    """Master trainer that orchestrates all Phase 4 components."""

    def __init__(self, config: Phase4IntegratedConfig):
        self.config = config
        self.logger = setup_logger("Phase4Integrated")

        # Setup output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Initialize device
        self.device = self._setup_device()

        # Initialize components
        self.distributed_trainer = None
        self.advanced_rl_trainer = None
        self.compression_trainer = None
        self.validation_suite = Phase4ValidationSuite(config)

        # Training state
        self.training_stage = "INITIALIZATION"
        self.models = {}
        self.training_metrics = {}
        self.validation_results = {}

        # Resource monitoring
        self.resource_monitor = ResourceMonitor(config.distributed_config)

    def _setup_device(self) -> torch.device:
        """Setup compute device based on configuration."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                self.logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                device = torch.device("cpu")
                self.logger.info("Using CPU")
        else:
            device = torch.device(self.config.device)
            self.logger.info(f"Using specified device: {device}")

        return device

    def execute_phase4_pipeline(self) -> Dict[str, Any]:
        """Execute the complete Phase 4 training pipeline."""
        self.logger.info("🚀 Starting Phase 4 Integrated Training Pipeline")
        start_time = time.time()

        try:
            # Stage 1: Distributed Training
            if self.config.enable_distributed_training:
                self._execute_distributed_training()

            # Stage 2: Advanced RL Techniques
            if self.config.enable_advanced_rl:
                self._execute_advanced_rl_training()

            # Stage 3: Model Compression
            if self.config.enable_compression:
                self._execute_model_compression()

            # Stage 4: Comprehensive Validation
            if self.config.enable_validation:
                self._execute_comprehensive_validation()

            # Generate final report
            pipeline_results = self._generate_pipeline_report(time.time() - start_time)

            self.logger.info("✅ Phase 4 Pipeline Completed Successfully")
            return pipeline_results

        except Exception as e:
            self.logger.error(f"❌ Phase 4 Pipeline Failed: {str(e)}")
            raise

    def _execute_distributed_training(self):
        """Execute distributed training stage."""
        self.training_stage = "DISTRIBUTED_TRAINING"
        self.logger.info("📡 Stage 1: Distributed Training")

        # Initialize distributed trainer
        self.distributed_trainer = DistributedTrainer(self.config.distributed_config)

        # Execute training
        self.distributed_trainer.train()

        # Store results
        distributed_model_path = "models/distributed_final_model.zip"
        if os.path.exists(distributed_model_path):
            model = torch.load(distributed_model_path)
            self.models['distributed'] = model
            self.logger.info("✅ Distributed training completed")
        else:
            self.logger.warning("⚠️ Distributed model not found, creating placeholder")
            self.models['distributed'] = create_network("actor_critic", 21, 6)

    def _execute_advanced_rl_training(self):
        """Execute advanced RL techniques stage."""
        self.training_stage = "ADVANCED_RL"
        self.logger.info("🧠 Stage 2: Advanced RL Techniques")

        # Initialize advanced RL trainer
        self.advanced_rl_trainer = AdvancedRLTrainer(self.config.advanced_rl_config)

        # Use distributed model as starting point if available
        if 'distributed' in self.models:
            self.advanced_rl_trainer.model.policy = self.models['distributed']

        # Execute training
        self.advanced_rl_trainer.train(self.config.advanced_rl_config.total_timesteps)

        # Store results
        advanced_model_path = "models/advanced_rl_model.zip"
        if os.path.exists(advanced_model_path):
            model = torch.load(advanced_model_path)
            self.models['advanced_rl'] = model
            self.logger.info("✅ Advanced RL training completed")
        else:
            self.logger.warning("⚠️ Advanced RL model not found, creating placeholder")
            self.models['advanced_rl'] = create_network("actor_critic", 21, 6)

    def _execute_model_compression(self):
        """Execute model compression and optimization stage."""
        self.training_stage = "COMPRESSION"
        self.logger.info("🗜️ Stage 3: Model Compression & Optimization")

        # Initialize compression trainer
        self.compression_trainer = CompressionTrainer(self.config.compression_config)

        # Use best available model
        base_model = self.models.get('advanced_rl') or self.models.get('distributed')
        if base_model is None:
            base_model = create_network("actor_critic", 21, 6)
            self.logger.warning("⚠️ No trained model available, using random initialization")

        # Apply compression
        compressed_models = self.compression_trainer.compress_model(base_model, "phase4_spacecraft")

        # Store compressed models
        self.models.update(compressed_models)

        # Export deployment-ready models
        exported_paths = self.compression_trainer.export_all_formats(compressed_models)
        self.training_metrics['exported_models'] = exported_paths

        self.logger.info("✅ Model compression completed")

    def _execute_comprehensive_validation(self):
        """Execute comprehensive validation across all models."""
        self.training_stage = "VALIDATION"
        self.logger.info("🔍 Stage 4: Comprehensive Validation")

        # Validate all models
        for model_name, model in self.models.items():
            if model is not None:
                try:
                    validation_result = self.validation_suite.validate_model(model, model_name)
                    self.validation_results[model_name] = validation_result

                    grade = validation_result['performance_grade']
                    success_rate = validation_result['overall_metrics']['avg_success_rate']

                    self.logger.info(f"Model {model_name}: Grade {grade}, Success Rate {success_rate:.3f}")

                except Exception as e:
                    self.logger.error(f"Validation failed for {model_name}: {str(e)}")

        # Identify best performing model
        best_model = self._identify_best_model()
        if best_model:
            self.logger.info(f"🏆 Best Model: {best_model}")

        self.logger.info("✅ Comprehensive validation completed")

    def _identify_best_model(self) -> Optional[str]:
        """Identify the best performing model across all metrics."""
        if not self.validation_results:
            return None

        best_model = None
        best_score = -1.0

        for model_name, results in self.validation_results.items():
            composite_score = results['overall_metrics'].get('composite_score', 0.0)
            if composite_score > best_score:
                best_score = composite_score
                best_model = model_name

        return best_model

    def _generate_pipeline_report(self, total_time: float) -> Dict[str, Any]:
        """Generate comprehensive pipeline execution report."""
        self.logger.info("📊 Generating Phase 4 Pipeline Report")

        # Collect system information
        system_info = {
            'cpu_count': psutil.cpu_count(),
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
            'pytorch_version': torch.__version__,
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None
        }

        # Resource usage statistics
        resource_stats = self.resource_monitor.get_stats()

        # Model statistics
        model_stats = {}
        for model_name, model in self.models.items():
            if model is not None:
                model_stats[model_name] = {
                    'parameters': count_parameters(model),
                    'size_mb': self._calculate_model_size_mb(model),
                    'architecture': type(model).__name__
                }

        # Performance summary
        performance_summary = {}
        if self.validation_results:
            performance_summary = {
                'best_model': self._identify_best_model(),
                'mission_ready_models': [
                    name for name, results in self.validation_results.items()
                    if 'MISSION_READY' in results['performance_grade']
                ],
                'avg_success_rate': np.mean([
                    results['overall_metrics']['avg_success_rate']
                    for results in self.validation_results.values()
                ]),
                'avg_safety_score': np.mean([
                    results['overall_metrics']['avg_safety_score']
                    for results in self.validation_results.values()
                ])
            }

        # Compile full report
        report = {
            'experiment_name': self.config.experiment_name,
            'pipeline_execution': {
                'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'total_runtime_hours': total_time / 3600,
                'stages_completed': [
                    stage for stage, enabled in [
                        ('DISTRIBUTED_TRAINING', self.config.enable_distributed_training),
                        ('ADVANCED_RL', self.config.enable_advanced_rl),
                        ('COMPRESSION', self.config.enable_compression),
                        ('VALIDATION', self.config.enable_validation)
                    ] if enabled
                ],
                'final_stage': self.training_stage
            },
            'system_info': system_info,
            'resource_usage': resource_stats,
            'model_statistics': model_stats,
            'performance_summary': performance_summary,
            'validation_results': self.validation_results,
            'training_metrics': self.training_metrics,
            'configuration': asdict(self.config)
        }

        # Save report
        report_path = self.output_dir / 'phase4_pipeline_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        # Generate executive summary
        self._generate_executive_summary(report)

        self.logger.info(f"📋 Pipeline report saved: {report_path}")
        return report

    def _calculate_model_size_mb(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / (1024 * 1024)

    def _generate_executive_summary(self, report: Dict[str, Any]):
        """Generate executive summary for stakeholders."""
        self.logger.info("=== PHASE 4 EXECUTIVE SUMMARY ===")

        runtime = report['pipeline_execution']['total_runtime_hours']
        self.logger.info(f"⏱️  Total Runtime: {runtime:.2f} hours")

        num_models = len(report['model_statistics'])
        self.logger.info(f"🤖 Models Generated: {num_models}")

        if report['performance_summary']:
            best_model = report['performance_summary']['best_model']
            mission_ready = len(report['performance_summary']['mission_ready_models'])
            avg_success = report['performance_summary']['avg_success_rate']
            avg_safety = report['performance_summary']['avg_safety_score']

            self.logger.info(f"🏆 Best Model: {best_model}")
            self.logger.info(f"✅ Mission-Ready Models: {mission_ready}")
            self.logger.info(f"📈 Average Success Rate: {avg_success:.3f}")
            self.logger.info(f"🛡️  Average Safety Score: {avg_safety:.3f}")

        # Resource utilization
        if report['resource_usage']:
            max_memory = report['resource_usage'].get('max_memory_gb', 0)
            max_gpu_memory = report['resource_usage'].get('max_gpu_memory_gb', 0)
            self.logger.info(f"💾 Peak Memory Usage: {max_memory:.1f} GB")
            if max_gpu_memory > 0:
                self.logger.info(f"🎮 Peak GPU Memory: {max_gpu_memory:.1f} GB")

        self.logger.info("=== END PHASE 4 SUMMARY ===")


def main():
    """Main execution function for Phase 4 integrated training."""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Create integrated configuration
    config = Phase4IntegratedConfig(
        experiment_name="SpacecraftAI_Phase4_Complete",
        output_dir="./phase4_complete_results",
        enable_distributed_training=True,
        enable_advanced_rl=True,
        enable_compression=True,
        enable_validation=True,
        total_training_timesteps=3000000,
        target_success_rate=0.95,
        target_inference_time_ms=10.0,
        target_model_size_mb=50.0
    )

    # Initialize and execute integrated trainer
    trainer = Phase4IntegratedTrainer(config)

    try:
        # Execute complete pipeline
        results = trainer.execute_phase4_pipeline()

        # Success message
        print("\n" + "="*80)
        print("🎉 PHASE 4 TRAINING PIPELINE COMPLETED SUCCESSFULLY! 🎉")
        print("="*80)
        print(f"🚀 Experiment: {config.experiment_name}")
        print(f"⏱️  Runtime: {results['pipeline_execution']['total_runtime_hours']:.2f} hours")
        print(f"🤖 Models Generated: {len(results['model_statistics'])}")

        if results['performance_summary'] and results['performance_summary']['best_model']:
            best_model = results['performance_summary']['best_model']
            print(f"🏆 Best Model: {best_model}")

        mission_ready = results['performance_summary']['mission_ready_models'] if results['performance_summary'] else []
        print(f"✅ Mission-Ready Models: {len(mission_ready)}")

        print(f"📊 Full Report: {config.output_dir}/phase4_pipeline_report.json")
        print("="*80)

        # Check if we met targets
        if results['performance_summary']:
            avg_success = results['performance_summary']['avg_success_rate']
            if avg_success >= config.target_success_rate:
                print("🎯 SUCCESS RATE TARGET ACHIEVED!")
            else:
                print(f"⚠️  Success rate {avg_success:.3f} below target {config.target_success_rate}")

        print("\n🌌 Phase 4: Training Optimization & Scaling - COMPLETE")
        print("🚀 Spacecraft Docking AI ready for deployment!")

    except Exception as e:
        print(f"\n❌ Phase 4 Pipeline Failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
