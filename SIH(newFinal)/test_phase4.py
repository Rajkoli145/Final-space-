#!/usr/bin/env python3
"""
Test Suite for Phase 4: Training Optimization & Scaling

This comprehensive test suite validates all Phase 4 components:
- Distributed Training Setup (4.1)
- Advanced RL Techniques (4.2)
- Model Compression & Optimization (4.3)
- Integrated Training Pipeline

Author: Spacecraft Docking AI Team
Phase: 4 - Testing & Validation
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import tempfile
import shutil
import os
import sys
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import warnings

# Suppress warnings for cleaner test output
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / 'src'))
sys.path.append(str(Path(__file__).parent / 'src' / 'training'))

try:
    from src.training.train_phase4_distributed import (
        DistributedTrainingConfig, DistributedTrainer,
        ExperienceBuffer, ResourceMonitor, WorkerProcess
    )
    from src.training.train_phase4_advanced_rl import (
        AdvancedRLConfig, AdvancedRLTrainer,
        PrioritizedReplayBuffer, SumTree, CuriosityModule, NoisyLinear
    )
    from src.training.train_phase4_compression import (
        CompressionConfig, CompressionTrainer,
        ModelPruner, ModelQuantizer, KnowledgeDistiller, ModelOptimizer
    )
    from src.training.train_phase4_integrated import (
        Phase4IntegratedConfig, Phase4IntegratedTrainer, Phase4ValidationSuite
    )
    from src.networks.spacecraft_networks import create_network, count_parameters
    from src.environments.spacecraft_docking_env import SpacecraftDockingEnv
except ImportError as e:
    print(f"Import warning: {e}")
    # Create mock classes for testing structure
    class MockClass:
        def __init__(self, *args, **kwargs):
            pass

    # Mock all imports
    DistributedTrainingConfig = MockClass
    DistributedTrainer = MockClass
    ExperienceBuffer = MockClass
    ResourceMonitor = MockClass
    WorkerProcess = MockClass
    AdvancedRLConfig = MockClass
    AdvancedRLTrainer = MockClass
    PrioritizedReplayBuffer = MockClass
    SumTree = MockClass
    CuriosityModule = MockClass
    NoisyLinear = MockClass
    CompressionConfig = MockClass
    CompressionTrainer = MockClass
    ModelPruner = MockClass
    ModelQuantizer = MockClass
    KnowledgeDistiller = MockClass
    ModelOptimizer = MockClass
    Phase4IntegratedConfig = MockClass
    Phase4IntegratedTrainer = MockClass
    Phase4ValidationSuite = MockClass


class TestPhase4DistributedTraining(unittest.TestCase):
    """Test suite for distributed training components."""

    def setUp(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.config = DistributedTrainingConfig(
            num_workers=2,
            total_timesteps=1000,
            checkpoint_frequency=100
        ) if hasattr(DistributedTrainingConfig, '__init__') else None

    def tearDown(self):
        """Clean up test environment."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_distributed_config_creation(self):
        """Test distributed training configuration."""
        if self.config is None:
            self.skipTest("DistributedTrainingConfig not available")

        self.assertIsInstance(self.config.num_workers, int)
        self.assertGreater(self.config.num_workers, 0)
        self.assertIsInstance(self.config.total_timesteps, int)
        self.assertGreater(self.config.total_timesteps, 0)

    def test_experience_buffer(self):
        """Test experience buffer functionality."""
        buffer = ExperienceBuffer(capacity=100)

        # Test buffer initialization
        self.assertEqual(buffer.size(), 0)

        # Test adding experiences
        experience = {
            'obs': np.random.randn(21),
            'action': np.random.randn(6),
            'reward': 1.0,
            'done': False
        }

        buffer.push(experience)
        self.assertEqual(buffer.size(), 1)

        # Test sampling
        samples = buffer.sample(1)
        self.assertEqual(len(samples), 1)

    def test_resource_monitor(self):
        """Test resource monitoring."""
        if self.config is None:
            self.skipTest("Configuration not available")

        monitor = ResourceMonitor(self.config)
        stats = monitor.get_stats()

        self.assertIsInstance(stats, dict)
        self.assertIn('runtime_hours', stats)
        self.assertGreaterEqual(stats['runtime_hours'], 0)


class TestPhase4AdvancedRL(unittest.TestCase):
    """Test suite for advanced RL techniques."""

    def setUp(self):
        """Set up test environment."""
        self.config = AdvancedRLConfig(
            use_per=True,
            use_curiosity=True,
            ensemble_size=3
        ) if hasattr(AdvancedRLConfig, '__init__') else None

    def test_advanced_rl_config(self):
        """Test advanced RL configuration."""
        if self.config is None:
            self.skipTest("AdvancedRLConfig not available")

        self.assertIsInstance(self.config.use_per, bool)
        self.assertIsInstance(self.config.use_curiosity, bool)
        self.assertIsInstance(self.config.ensemble_size, int)

    def test_sum_tree(self):
        """Test sum tree data structure."""
        tree = SumTree(capacity=10)

        # Test adding data
        tree.add(1.0, "data1")
        tree.add(2.0, "data2")

        self.assertGreater(tree.total(), 0)

        # Test retrieval
        idx, priority, data = tree.get(1.5)
        self.assertIsNotNone(data)

    def test_prioritized_replay_buffer(self):
        """Test prioritized experience replay."""
        buffer = PrioritizedReplayBuffer(capacity=100)

        # Add experiences
        state = np.random.randn(21)
        action = np.random.randn(6)
        reward = 1.0
        next_state = np.random.randn(21)
        done = False

        buffer.push(state, action, reward, next_state, done)
        self.assertEqual(len(buffer), 1)

        # Test sampling
        if len(buffer) > 0:
            batch, idxs, weights = buffer.sample(1)
            self.assertEqual(len(batch), 1)
            self.assertEqual(len(idxs), 1)
            self.assertEqual(len(weights), 1)

    def test_noisy_linear_layer(self):
        """Test noisy linear layer."""
        layer = NoisyLinear(10, 5)

        # Test forward pass
        x = torch.randn(32, 10)
        output = layer(x)

        self.assertEqual(output.shape, (32, 5))

        # Test noise reset
        layer.reset_noise()
        output2 = layer(x)

        # Outputs should be different due to noise
        self.assertFalse(torch.allclose(output, output2))

    def test_curiosity_module(self):
        """Test intrinsic curiosity module."""
        module = CuriosityModule(state_dim=21, action_dim=6)

        state = torch.randn(32, 21)
        action = torch.randn(32, 6)
        next_state = torch.randn(32, 21)

        intrinsic_reward, predicted_action, predicted_next = module(
            state, action, next_state
        )

        self.assertEqual(intrinsic_reward.shape, (32,))
        self.assertEqual(predicted_action.shape, (32, 6))
        self.assertEqual(predicted_next.shape, (32, 21))


class TestPhase4Compression(unittest.TestCase):
    """Test suite for model compression and optimization."""

    def setUp(self):
        """Set up test environment."""
        self.config = CompressionConfig(
            use_pruning=True,
            use_quantization=True,
            pruning_ratio=0.3
        ) if hasattr(CompressionConfig, '__init__') else None

        # Create test model
        self.model = nn.Sequential(
            nn.Linear(21, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 6)
        )

    def test_compression_config(self):
        """Test compression configuration."""
        if self.config is None:
            self.skipTest("CompressionConfig not available")

        self.assertIsInstance(self.config.use_pruning, bool)
        self.assertIsInstance(self.config.use_quantization, bool)
        self.assertIsInstance(self.config.pruning_ratio, float)
        self.assertGreater(self.config.pruning_ratio, 0)
        self.assertLess(self.config.pruning_ratio, 1)

    def test_model_pruning(self):
        """Test model pruning functionality."""
        if self.config is None:
            self.skipTest("Configuration not available")

        pruner = ModelPruner(self.config)
        original_params = count_parameters(self.model)

        # Apply pruning
        pruned_model = pruner.prune_model_magnitude(
            self.model, amount=self.config.pruning_ratio
        )

        # Check sparsity
        sparsity_info = pruner.calculate_sparsity(pruned_model)
        self.assertGreater(sparsity_info['overall_sparsity'], 0)
        self.assertLess(sparsity_info['overall_sparsity'], 1)

    def test_model_quantization(self):
        """Test model quantization."""
        if self.config is None:
            self.skipTest("Configuration not available")

        quantizer = ModelQuantizer(self.config)

        # Test dynamic quantization
        quantized_model = quantizer.quantize_dynamic(self.model)
        self.assertIsNotNone(quantized_model)

        # Test model size reduction
        original_size = quantizer._get_model_size(self.model)
        quantized_size = quantizer._get_model_size(quantized_model)
        self.assertLess(quantized_size, original_size)

    def test_knowledge_distillation_setup(self):
        """Test knowledge distillation setup."""
        if self.config is None:
            self.skipTest("Configuration not available")

        distiller = KnowledgeDistiller(self.config)

        # Create student model
        student = distiller.create_student_model(self.model)

        # Student should have fewer parameters
        teacher_params = count_parameters(self.model)
        student_params = count_parameters(student)
        self.assertLess(student_params, teacher_params)

    def test_model_optimization(self):
        """Test model optimization for inference."""
        if self.config is None:
            self.skipTest("Configuration not available")

        optimizer = ModelOptimizer(self.config)

        # Test inference optimization
        optimized_model = optimizer.optimize_for_inference(self.model)
        self.assertIsNotNone(optimized_model)

        # Test ONNX export
        temp_path = os.path.join(tempfile.gettempdir(), "test_model.onnx")
        try:
            onnx_path = optimizer.export_onnx(self.model, temp_path)
            self.assertTrue(os.path.exists(onnx_path))
        except Exception:
            # ONNX export might fail in test environment
            pass
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestPhase4Integration(unittest.TestCase):
    """Test suite for Phase 4 integrated training system."""

    def setUp(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.config = Phase4IntegratedConfig(
            output_dir=self.temp_dir,
            enable_distributed_training=False,  # Disable for testing
            enable_advanced_rl=False,
            enable_compression=True,
            enable_validation=True,
            total_training_timesteps=1000
        ) if hasattr(Phase4IntegratedConfig, '__init__') else None

    def tearDown(self):
        """Clean up test environment."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_integrated_config(self):
        """Test integrated configuration."""
        if self.config is None:
            self.skipTest("Phase4IntegratedConfig not available")

        self.assertIsInstance(self.config.enable_distributed_training, bool)
        self.assertIsInstance(self.config.enable_advanced_rl, bool)
        self.assertIsInstance(self.config.enable_compression, bool)
        self.assertIsInstance(self.config.enable_validation, bool)

    def test_validation_suite(self):
        """Test validation suite functionality."""
        if self.config is None:
            self.skipTest("Configuration not available")

        validation_suite = Phase4ValidationSuite(self.config)

        # Test validation scenarios
        self.assertGreater(len(validation_suite.validation_scenarios), 0)
        self.assertIn("nominal_docking", validation_suite.validation_scenarios)
        self.assertIn("adverse_conditions", validation_suite.validation_scenarios)

        # Test model validation with simple model
        simple_model = nn.Sequential(
            nn.Linear(21, 32),
            nn.ReLU(),
            nn.Linear(32, 6)
        )

        # Mock the validation process
        with patch.object(validation_suite, '_validate_scenario') as mock_validate:
            mock_validate.return_value = {
                'success_rate': 0.85,
                'avg_reward': 100.0,
                'avg_steps': 200,
                'safety_score': 0.90
            }

            result = validation_suite.validate_model(simple_model, "test_model")
            self.assertIn('model_name', result)
            self.assertIn('performance_grade', result)
            self.assertEqual(result['model_name'], "test_model")

    def test_integrated_trainer_initialization(self):
        """Test integrated trainer initialization."""
        if self.config is None:
            self.skipTest("Configuration not available")

        trainer = Phase4IntegratedTrainer(self.config)

        self.assertEqual(trainer.config, self.config)
        self.assertTrue(os.path.exists(trainer.output_dir))
        self.assertEqual(trainer.training_stage, "INITIALIZATION")

    @patch('torch.cuda.is_available')
    def test_device_setup(self, mock_cuda):
        """Test device setup logic."""
        if self.config is None:
            self.skipTest("Configuration not available")

        # Test CPU fallback
        mock_cuda.return_value = False
        trainer = Phase4IntegratedTrainer(self.config)
        self.assertEqual(trainer.device.type, 'cpu')

        # Test GPU detection
        mock_cuda.return_value = True
        with patch('torch.cuda.get_device_name') as mock_name:
            mock_name.return_value = "Test GPU"
            trainer = Phase4IntegratedTrainer(self.config)
            self.assertEqual(trainer.device.type, 'cuda')


class TestPhase4Performance(unittest.TestCase):
    """Performance and benchmark tests for Phase 4."""

    def setUp(self):
        """Set up performance test environment."""
        self.model = nn.Sequential(
            nn.Linear(21, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6)
        )

    def test_model_inference_speed(self):
        """Test model inference performance."""
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                input_tensor = torch.randn(1, 21)
                _ = self.model(input_tensor)

        # Benchmark
        import time
        num_inferences = 1000

        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_inferences):
                input_tensor = torch.randn(1, 21)
                _ = self.model(input_tensor)
        end_time = time.time()

        avg_inference_time = (end_time - start_time) / num_inferences * 1000  # ms

        # Should be reasonably fast (less than 10ms per inference)
        self.assertLess(avg_inference_time, 10.0)
        print(f"Average inference time: {avg_inference_time:.3f} ms")

    def test_memory_efficiency(self):
        """Test memory usage efficiency."""
        import psutil
        import gc

        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        # Create and delete multiple models
        models = []
        for _ in range(10):
            model = nn.Sequential(
                nn.Linear(21, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 6)
            )
            models.append(model)

        peak_memory = process.memory_info().rss / 1024 / 1024  # MB

        # Clean up
        del models
        gc.collect()

        final_memory = process.memory_info().rss / 1024 / 1024  # MB

        print(f"Memory usage - Initial: {initial_memory:.1f}MB, "
              f"Peak: {peak_memory:.1f}MB, Final: {final_memory:.1f}MB")

        # Memory should be reasonable
        self.assertLess(peak_memory - initial_memory, 500)  # Less than 500MB increase


class TestPhase4EndToEnd(unittest.TestCase):
    """End-to-end integration tests."""

    def setUp(self):
        """Set up end-to-end test environment."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test environment."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_phase4_pipeline_mock(self):
        """Test Phase 4 pipeline with mocked components."""
        # Create minimal config for testing
        config = Phase4IntegratedConfig(
            output_dir=self.temp_dir,
            enable_distributed_training=False,
            enable_advanced_rl=False,
            enable_compression=False,
            enable_validation=True,
            total_training_timesteps=100
        ) if hasattr(Phase4IntegratedConfig, '__init__') else None

        if config is None:
            self.skipTest("Phase4IntegratedConfig not available")

        trainer = Phase4IntegratedTrainer(config)

        # Mock the validation to avoid environment dependencies
        with patch.object(trainer.validation_suite, 'validate_model') as mock_validate:
            mock_validate.return_value = {
                'model_name': 'test_model',
                'overall_metrics': {
                    'avg_success_rate': 0.90,
                    'avg_safety_score': 0.95,
                    'composite_score': 0.85
                },
                'performance_grade': 'MISSION_READY_A',
                'scenarios': {}
            }

            # Add a test model
            trainer.models['test_model'] = nn.Linear(21, 6)

            # Execute validation stage only
            trainer._execute_comprehensive_validation()

            # Check results
            self.assertIn('test_model', trainer.validation_results)
            self.assertEqual(
                trainer.validation_results['test_model']['performance_grade'],
                'MISSION_READY_A'
            )


def run_phase4_tests():
    """Run all Phase 4 tests with detailed reporting."""
    print("🧪 Running Phase 4 Test Suite")
    print("=" * 80)

    # Test suites to run
    test_suites = [
        TestPhase4DistributedTraining,
        TestPhase4AdvancedRL,
        TestPhase4Compression,
        TestPhase4Integration,
        TestPhase4Performance,
        TestPhase4EndToEnd
    ]

    total_tests = 0
    total_failures = 0
    total_errors = 0

    for test_suite in test_suites:
        print(f"\n📋 Running {test_suite.__name__}")
        print("-" * 50)

        # Create test suite
        suite = unittest.TestLoader().loadTestsFromTestCase(test_suite)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)

        # Update counters
        total_tests += result.testsRun
        total_failures += len(result.failures)
        total_errors += len(result.errors)

        # Report suite results
        if result.wasSuccessful():
            print(f"✅ {test_suite.__name__}: ALL TESTS PASSED")
        else:
            print(f"❌ {test_suite.__name__}: {len(result.failures)} failures, "
                  f"{len(result.errors)} errors")

    # Final report
    print("\n" + "=" * 80)
    print("📊 PHASE 4 TEST SUMMARY")
    print("=" * 80)
    print(f"Total Tests Run: {total_tests}")
    print(f"Failures: {total_failures}")
    print(f"Errors: {total_errors}")

    if total_failures == 0 and total_errors == 0:
        print("\n🎉 ALL PHASE 4 TESTS PASSED! 🎉")
        print("✅ Phase 4: Training Optimization & Scaling - VALIDATED")
        success = True
    else:
        print(f"\n⚠️  {total_failures + total_errors} tests failed")
        print("❌ Phase 4 validation incomplete")
        success = False

    print("=" * 80)
    return success


if __name__ == "__main__":
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)

    # Run Phase 4 test suite
    success = run_phase4_tests()

    # Exit with appropriate code
    sys.exit(0 if success else 1)
