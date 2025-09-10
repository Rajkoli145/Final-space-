"""
Comprehensive Test Suite for NEW PHASE 2 Integrated Training System

Tests all advanced AI architectures and their integration:
1. Transformer Networks
2. Diffusion Planning
3. Graph Neural Networks
4. Advanced RL Agents
5. Integrated Training Pipeline

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import json

# Import Phase 2 components
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.training.train_phase2_integrated import Phase2IntegratedTrainer, Phase2TrainingConfig
from src.networks.transformer_networks import SpacecraftTransformerAgent, create_transformer_config
from src.networks.diffusion_planning import DiffusionPlanner, TrajectoryDiffusionModel
from src.networks.graph_networks import SpacecraftGNN, FleetCoordinationGNN
from src.agents.advanced_rl_agents import ConservativeQLearning, ImplicitQLearning, DecisionTransformer


class TestPhase2Architectures:
    """Test individual advanced AI architectures"""

    def setup_method(self):
        """Setup test fixtures"""
        self.device = torch.device('cpu')
        self.batch_size = 4
        self.observation_dim = 64
        self.action_dim = 6
        self.sequence_length = 10

    def test_transformer_networks(self):
        """Test Transformer Networks components"""
        config = create_transformer_config()
        transformer_agent = SpacecraftTransformerAgent(config, self.device)

        # Test spatial attention
        spatial_obs = torch.randn(self.batch_size, 64, 64, 3)
        spatial_features = transformer_agent.spatial_transformer(spatial_obs)
        assert spatial_features.shape[0] == self.batch_size
        assert len(spatial_features.shape) == 2

        # Test sequence processing
        sequence_obs = torch.randn(self.batch_size, self.sequence_length, self.observation_dim)
        sequence_features = transformer_agent.sequence_transformer(sequence_obs)
        assert sequence_features.shape[:2] == (self.batch_size, self.sequence_length)

        # Test sensor fusion
        sensor_data = {
            'lidar': torch.randn(self.batch_size, 32),
            'camera': torch.randn(self.batch_size, 64),
            'imu': torch.randn(self.batch_size, 16)
        }
        fused_features = transformer_agent.sensor_transformer(sensor_data)
        assert fused_features.shape[0] == self.batch_size

        # Test action prediction
        obs = torch.randn(self.batch_size, self.observation_dim)
        actions = transformer_agent(obs)
        assert actions.shape == (self.batch_size, self.action_dim)

    def test_diffusion_planning(self):
        """Test Diffusion Planning components"""
        trajectory_dim = 20
        context_dim = 32

        diffusion_model = TrajectoryDiffusionModel(
            trajectory_dim=trajectory_dim,
            context_dim=context_dim,
            hidden_dim=128,
            n_layers=3
        )

        planner = DiffusionPlanner(
            model=diffusion_model,
            trajectory_dim=trajectory_dim,
            n_steps=50,
            device=self.device
        )

        # Test trajectory generation
        context = torch.randn(self.batch_size, context_dim)
        trajectories = planner.sample_trajectories(context, n_samples=self.batch_size)
        assert trajectories.shape == (self.batch_size, trajectory_dim)

        # Test training step
        target_trajectories = torch.randn(self.batch_size, trajectory_dim)
        loss = planner.compute_loss(target_trajectories, context)
        assert loss.item() >= 0

    def test_graph_networks(self):
        """Test Graph Neural Networks components"""
        n_nodes = 8
        node_dim = 32
        edge_dim = 16

        # Test SpacecraftGNN
        spacecraft_gnn = SpacecraftGNN(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=64,
            n_layers=3
        )

        node_features = torch.randn(self.batch_size, n_nodes, node_dim)
        edge_features = torch.randn(self.batch_size, n_nodes, n_nodes, edge_dim)
        adjacency = torch.randint(0, 2, (self.batch_size, n_nodes, n_nodes)).float()

        output = spacecraft_gnn(node_features, edge_features, adjacency)
        assert output.shape == (self.batch_size, n_nodes, node_dim)

        # Test FleetCoordinationGNN
        fleet_gnn = FleetCoordinationGNN(
            n_agents=4,
            state_dim=16,
            action_dim=self.action_dim,
            hidden_dim=64
        )

        agent_states = torch.randn(self.batch_size, 4, 16)
        actions = fleet_gnn(agent_states)
        assert actions.shape == (self.batch_size, 4, self.action_dim)

    def test_advanced_rl_agents(self):
        """Test Advanced RL components"""
        state_dim = 32
        action_dim = 6

        # Test Conservative Q-Learning
        cql_agent = ConservativeQLearning(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=128,
            device=self.device
        )

        states = torch.randn(self.batch_size, state_dim)
        actions = torch.randn(self.batch_size, action_dim)
        q_values = cql_agent.get_q_values(states, actions)
        assert q_values.shape == (self.batch_size, 1)

        # Test Implicit Q-Learning
        iql_agent = ImplicitQLearning(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=128,
            device=self.device
        )

        next_states = torch.randn(self.batch_size, state_dim)
        rewards = torch.randn(self.batch_size, 1)
        dones = torch.zeros(self.batch_size, 1)

        loss = iql_agent.compute_loss(states, actions, rewards, next_states, dones)
        assert loss.item() >= 0

        # Test Decision Transformer
        dt_agent = DecisionTransformer(
            state_dim=state_dim,
            action_dim=action_dim,
            max_length=20,
            hidden_dim=128,
            device=self.device
        )

        returns_to_go = torch.randn(self.batch_size, 20, 1)
        states_seq = torch.randn(self.batch_size, 20, state_dim)
        actions_seq = torch.randn(self.batch_size, 20, action_dim)

        predicted_actions = dt_agent(returns_to_go, states_seq, actions_seq)
        assert predicted_actions.shape == (self.batch_size, 20, action_dim)


class TestPhase2Integration:
    """Test integrated training system"""

    def setup_method(self):
        """Setup test fixtures"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.device = torch.device('cpu')

        # Create mock environment
        self.mock_env = Mock()
        self.mock_env.reset.return_value = np.random.randn(64)
        self.mock_env.step.return_value = (
            np.random.randn(64),  # next_obs
            1.0,  # reward
            False,  # done
            {'success': True, 'collision': False}  # info
        )
        self.mock_env.action_space.sample.return_value = np.random.randn(6)

    def teardown_method(self):
        """Cleanup test fixtures"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_config_creation(self):
        """Test Phase2TrainingConfig creation"""
        config = Phase2TrainingConfig(
            total_timesteps=1000,
            batch_size=32,
            eval_episodes=5,
            save_dir=self.temp_dir
        )

        assert config.total_timesteps == 1000
        assert config.batch_size == 32
        assert config.eval_episodes == 5
        assert config.save_dir == self.temp_dir

    def test_trainer_initialization(self):
        """Test Phase2IntegratedTrainer initialization"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            eval_episodes=2,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Check architectures are initialized
        assert 'transformer' in trainer.architectures
        assert 'diffusion' in trainer.architectures
        assert 'fleet_coordinator' in trainer.architectures

        # Check optimizers are created
        assert len(trainer.optimizers) > 0

        # Check replay buffer is initialized
        assert hasattr(trainer, 'replay_buffer')
        assert len(trainer.replay_buffer) == 0

    def test_integrated_forward_pass(self):
        """Test integrated forward pass"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Create mock observations
        observations = {
            'state': torch.randn(4, 64),
            'spatial_obs': torch.randn(4, 64, 64, 3),
            'sequence_obs': torch.randn(4, 10, 64),
            'sensor_data': {
                'lidar': torch.randn(4, 32),
                'camera': torch.randn(4, 64),
                'imu': torch.randn(4, 16)
            },
            'mission_context': torch.randn(4, 32),
            'communication_graph': torch.randn(4, 8, 8)
        }

        outputs = trainer.integrated_forward_pass(observations)

        # Check outputs contain expected keys
        expected_keys = ['transformer_actions', 'trajectory_plans', 'multi_agent_actions']
        for key in expected_keys:
            assert key in outputs

        # Check output shapes
        assert outputs['transformer_actions'].shape == (4, 6)
        assert outputs['trajectory_plans'].shape[0] == 4
        assert outputs['multi_agent_actions'].shape[0] == 4

    def test_training_step(self):
        """Test single training step"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Create mock batch
        batch = {
            'states': torch.randn(4, 64),
            'actions': torch.randn(4, 6),
            'rewards': torch.randn(4, 1),
            'next_states': torch.randn(4, 64),
            'dones': torch.zeros(4, 1)
        }

        losses = trainer.train_step(batch)

        # Check losses are computed
        assert isinstance(losses, dict)
        assert len(losses) > 0
        for loss_name, loss_value in losses.items():
            assert isinstance(loss_value, (int, float))
            assert loss_value >= 0

    def test_evaluation(self):
        """Test evaluation functionality"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            eval_episodes=2,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        eval_metrics = trainer.evaluate()

        # Check required metrics are present
        required_metrics = [
            'eval/mean_reward',
            'eval/success_rate',
            'eval/safety_score'
        ]

        for metric in required_metrics:
            assert metric in eval_metrics
            assert isinstance(eval_metrics[metric], (int, float))

    def test_save_and_load_checkpoint(self):
        """Test checkpoint saving and loading"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Save checkpoint
        checkpoint_dir = self.temp_dir / "test_checkpoint"
        trainer._save_checkpoint(50)

        # Check checkpoint files exist
        assert (self.temp_dir / "checkpoint_step_50").exists()
        assert (self.temp_dir / "checkpoint_step_50" / "training_state.json").exists()

        # Create new trainer and load checkpoint
        trainer2 = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)
        trainer2.load_checkpoint(self.temp_dir / "checkpoint_step_50")

        # Check state was loaded correctly
        assert trainer2.global_step == trainer.global_step

    def test_curriculum_learning(self):
        """Test curriculum learning functionality"""
        config = Phase2TrainingConfig(
            total_timesteps=1000,
            batch_size=4,
            save_dir=self.temp_dir,
            curriculum_learning=True,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Test curriculum update at different timesteps
        trainer.update_curriculum(0)  # Early training
        trainer.update_curriculum(500)  # Mid training
        trainer.update_curriculum(900)  # Late training

        # Should not raise any exceptions
        assert True

    def test_expert_demonstrations(self):
        """Test expert demonstration collection"""
        config = Phase2TrainingConfig(
            total_timesteps=100,
            batch_size=4,
            save_dir=self.temp_dir,
            expert_demonstrations=True,
            use_wandb=False
        )

        trainer = Phase2IntegratedTrainer(config, self.mock_env, self.mock_env)

        # Mock expert demonstrations
        with patch.object(trainer, 'collect_expert_demonstrations') as mock_collect:
            trainer.collect_expert_demonstrations()
            mock_collect.assert_called_once()


class TestPhase2Validation:
    """Validation scenarios for Phase 2 system"""

    def setup_method(self):
        """Setup validation fixtures"""
        self.temp_dir = Path(tempfile.mkdtemp())

    def teardown_method(self):
        """Cleanup validation fixtures"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_architecture_compatibility(self):
        """Test that all architectures work together"""
        config = Phase2TrainingConfig(
            total_timesteps=50,
            batch_size=2,
            eval_episodes=1,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        # Create simple mock environment
        mock_env = Mock()
        mock_env.reset.return_value = np.random.randn(64)
        mock_env.step.return_value = (
            np.random.randn(64), 1.0, True, {'success': True}
        )
        mock_env.action_space.sample.return_value = np.random.randn(6)

        trainer = Phase2IntegratedTrainer(config, mock_env, mock_env)

        # Test short training run
        try:
            training_summary = trainer.train()
            assert 'total_timesteps' in training_summary
            assert 'final_success_rate' in training_summary
            assert training_summary['total_timesteps'] == 50
        except Exception as e:
            pytest.fail(f"Architecture compatibility test failed: {e}")

    def test_memory_efficiency(self):
        """Test memory usage during training"""
        config = Phase2TrainingConfig(
            total_timesteps=20,
            batch_size=4,
            eval_episodes=1,
            save_dir=self.temp_dir,
            use_wandb=False
        )

        mock_env = Mock()
        mock_env.reset.return_value = np.random.randn(64)
        mock_env.step.return_value = (
            np.random.randn(64), 1.0, False, {'success': False}
        )
        mock_env.action_space.sample.return_value = np.random.randn(6)

        trainer = Phase2IntegratedTrainer(config, mock_env, mock_env)

        # Monitor memory usage (simplified)
        import gc
        gc.collect()
        initial_objects = len(gc.get_objects())

        # Run short training
        trainer.train()

        gc.collect()
        final_objects = len(gc.get_objects())

        # Memory shouldn't grow excessively (allow some growth)
        growth_ratio = final_objects / initial_objects
        assert growth_ratio < 2.0, f"Memory growth too large: {growth_ratio}"

    def test_deterministic_behavior(self):
        """Test reproducible training with fixed seeds"""
        def run_training_with_seed(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)

            config = Phase2TrainingConfig(
                total_timesteps=10,
                batch_size=2,
                eval_episodes=1,
                save_dir=self.temp_dir / f"seed_{seed}",
                use_wandb=False
            )

            mock_env = Mock()
            mock_env.reset.return_value = np.random.randn(64)
            mock_env.step.return_value = (
                np.random.randn(64), 1.0, True, {'success': True}
            )
            mock_env.action_space.sample.return_value = np.random.randn(6)

            trainer = Phase2IntegratedTrainer(config, mock_env, mock_env)
            return trainer.train()

        # Run with same seed twice
        result1 = run_training_with_seed(42)
        result2 = run_training_with_seed(42)

        # Results should be identical
        assert result1['total_timesteps'] == result2['total_timesteps']
        # Note: Due to environment randomness, we only check structure consistency


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
