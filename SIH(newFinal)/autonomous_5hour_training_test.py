#!/usr/bin/env python3
"""
🚀 AUTONOMOUS 5-HOUR TRAINING TEST
Spacecraft Docking AI - Extended Training Session

This script runs a comprehensive 5-hour training session that can execute
independently on any system. It creates a complete transfer folder with
all trained models, logs, and results for seamless integration back to
the main development environment.

DESIGNED FOR:
- Independent execution on separate laptop
- Clean folder structure for easy transfer
- No interference with main development
- Complete training data preservation
- Seamless integration capabilities

EXECUTION: python3 autonomous_5hour_training_test.py
DURATION: 5 hours (18,000 seconds)
OUTPUT: ./5HOUR_TRAINING_RESULTS/ folder ready for transfer
"""

import os
import sys
import time
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime, timedelta
import pickle
import shutil
import traceback
from typing import Dict, List, Any, Optional, Tuple
import threading
import queue
import psutil

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)

class SpacecraftDockingEnvironment:
    """Simplified spacecraft docking environment for 5-hour training."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset environment to initial state."""
        self.position = np.random.uniform(-100, -50, 3)  # Start away from target
        self.velocity = np.random.uniform(-0.5, 0.5, 3)
        self.target_position = np.array([0.0, 0.0, 0.0])
        self.fuel = 1.0
        self.time_step = 0
        self.max_steps = 1000
        return self._get_observation()

    def _get_observation(self):
        """Get current observation state."""
        distance = np.linalg.norm(self.position - self.target_position)
        relative_pos = self.position - self.target_position
        return np.concatenate([
            relative_pos,           # 3 dims
            self.velocity,          # 3 dims
            [distance],            # 1 dim
            [self.fuel],           # 1 dim
            [self.time_step / self.max_steps]  # 1 dim
        ]).astype(np.float32)

    def step(self, action):
        """Execute action and return next state."""
        # Action is thrust vector (3D)
        thrust = np.clip(action, -1.0, 1.0)

        # Physics update
        dt = 0.1
        acceleration = thrust * 0.5  # Thrust efficiency
        self.velocity += acceleration * dt
        self.position += self.velocity * dt

        # Fuel consumption
        fuel_used = np.linalg.norm(thrust) * 0.01
        self.fuel = max(0.0, self.fuel - fuel_used)

        self.time_step += 1

        # Calculate reward
        distance = np.linalg.norm(self.position - self.target_position)
        velocity_magnitude = np.linalg.norm(self.velocity)

        # Reward components
        distance_reward = -distance * 0.1
        velocity_penalty = -velocity_magnitude * 0.05
        fuel_penalty = -fuel_used * 0.1

        # Success bonus
        success_bonus = 0.0
        if distance < 1.0 and velocity_magnitude < 0.1:
            success_bonus = 100.0

        reward = distance_reward + velocity_penalty + fuel_penalty + success_bonus

        # Terminal conditions
        done = (distance < 1.0 and velocity_magnitude < 0.1) or \
               self.fuel <= 0.0 or \
               self.time_step >= self.max_steps or \
               distance > 200.0

        return self._get_observation(), reward, done, {
            'distance': distance,
            'fuel_remaining': self.fuel,
            'success': distance < 1.0 and velocity_magnitude < 0.1
        }

class SpacecraftPolicyNetwork(nn.Module):
    """Neural network for spacecraft docking policy."""

    def __init__(self, obs_dim=9, action_dim=3, hidden_sizes=[256, 256, 128]):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Build network layers
        layers = []
        prev_size = obs_dim

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_size = hidden_size

        # Output layer
        layers.append(nn.Linear(prev_size, action_dim))
        layers.append(nn.Tanh())  # Bound actions to [-1, 1]

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, 0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, obs):
        return self.network(obs)

class FiveHourTrainingManager:
    """Manages the complete 5-hour training session."""

    def __init__(self):
        self.start_time = datetime.now()
        self.training_duration = 5 * 3600  # 5 hours in seconds
        self.output_dir = "./5HOUR_TRAINING_RESULTS"

        # Setup logging
        self.setup_logging()

        # Training components
        self.env = SpacecraftDockingEnvironment()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SpacecraftPolicyNetwork().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=3e-4)

        # Training metrics
        self.episode_count = 0
        self.total_steps = 0
        self.total_reward = 0.0
        self.success_count = 0
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []

        # Data collection - optimized for 16GB RAM
        self.replay_buffer = []
        self.max_buffer_size = 200000  # Increased for more RAM

        # Monitoring
        self.performance_history = []
        self.system_metrics = []

        self.logger.info("🚀 5-Hour Training Manager Initialized")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Optimized for RTX 4050 + i5-13450HX + 16GB RAM")
        self.logger.info(f"Start Time: {self.start_time}")
        self.logger.info(f"Estimated End Time: {self.start_time + timedelta(hours=5)}")

    def setup_logging(self):
        """Setup comprehensive logging system."""
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Setup logger
        self.logger = logging.getLogger('5HourTraining')
        self.logger.setLevel(logging.INFO)

        # File handler
        log_file = os.path.join(self.output_dir, f'training_log_{self.start_time.strftime("%Y%m%d_%H%M%S")}.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    def collect_experience(self, batch_size=32):
        """Collect experience from environment interaction."""
        obs = self.env.reset()
        episode_reward = 0.0
        episode_steps = 0
        episode_data = []

        while episode_steps < 1000:  # Max episode length
            # Get action from current policy
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                action = self.model(obs_tensor).cpu().numpy().squeeze()

                # Add exploration noise
                noise = np.random.normal(0, 0.1, size=action.shape)
                action = np.clip(action + noise, -1.0, 1.0)

            # Execute action
            next_obs, reward, done, info = self.env.step(action)

            # Store experience
            episode_data.append({
                'obs': obs.copy(),
                'action': action.copy(),
                'reward': reward,
                'next_obs': next_obs.copy(),
                'done': done
            })

            episode_reward += reward
            episode_steps += 1
            self.total_steps += 1

            obs = next_obs

            if done:
                break

        # Add episode data to replay buffer
        self.replay_buffer.extend(episode_data)
        if len(self.replay_buffer) > self.max_buffer_size:
            self.replay_buffer = self.replay_buffer[-self.max_buffer_size:]

        # Update statistics
        self.episode_count += 1
        self.total_reward += episode_reward
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_steps)

        # Check success
        final_info = episode_data[-1] if episode_data else {'success': False}
        if final_info.get('success', False):
            self.success_count += 1

        return episode_reward, episode_steps, final_info.get('success', False)

    def train_policy(self, batch_size=256):
        """Train the policy network using collected experience - optimized for RTX 4050."""
        if len(self.replay_buffer) < batch_size:
            return 0.0

        # Sample batch - larger for GPU efficiency
        batch_indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in batch_indices]

        # Prepare batch tensors
        obs_batch = torch.FloatTensor([exp['obs'] for exp in batch]).to(self.device)
        action_batch = torch.FloatTensor([exp['action'] for exp in batch]).to(self.device)
        reward_batch = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_obs_batch = torch.FloatTensor([exp['next_obs'] for exp in batch]).to(self.device)
        done_batch = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)

        # Forward pass
        predicted_actions = self.model(obs_batch)

        # Simple behavioral cloning loss (for stable training)
        bc_loss = nn.MSELoss()(predicted_actions, action_batch)

        # Reward-weighted loss (simple policy gradient)
        advantages = reward_batch - reward_batch.mean()
        pg_loss = -(predicted_actions * action_batch.detach() * advantages.unsqueeze(1)).mean()

        # Combined loss
        total_loss = bc_loss + 0.1 * pg_loss

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return total_loss.item()

    def evaluate_performance(self, num_episodes=10):
        """Evaluate current policy performance."""
        self.model.eval()
        eval_rewards = []
        eval_success_count = 0

        for _ in range(num_episodes):
            obs = self.env.reset()
            episode_reward = 0.0

            for step in range(1000):
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    action = self.model(obs_tensor).cpu().numpy().squeeze()

                next_obs, reward, done, info = self.env.step(action)
                episode_reward += reward
                obs = next_obs

                if done:
                    if info.get('success', False):
                        eval_success_count += 1
                    break

            eval_rewards.append(episode_reward)

        self.model.train()

        avg_reward = np.mean(eval_rewards)
        success_rate = eval_success_count / num_episodes

        return avg_reward, success_rate

    def monitor_system_resources(self):
        """Monitor system resource usage."""
        try:
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            gpu_info = {}

            if torch.cuda.is_available():
                gpu_info = {
                    'gpu_memory_used': torch.cuda.memory_allocated() / 1024**3,  # GB
                    'gpu_memory_total': torch.cuda.get_device_properties(0).total_memory / 1024**3,  # GB
                    'gpu_utilization': torch.cuda.utilization() if hasattr(torch.cuda, 'utilization') else 0
                }

            metrics = {
                'timestamp': time.time(),
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_used_gb': memory.used / 1024**3,
                'memory_available_gb': memory.available / 1024**3,
                **gpu_info
            }

            self.system_metrics.append(metrics)
            return metrics

        except Exception as e:
            self.logger.warning(f"Failed to collect system metrics: {e}")
            return {}

    def save_checkpoint(self, checkpoint_type="regular"):
        """Save training checkpoint."""
        checkpoint_data = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
            'total_reward': self.total_reward,
            'success_count': self.success_count,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'performance_history': self.performance_history,
            'training_time': (datetime.now() - self.start_time).total_seconds(),
            'checkpoint_type': checkpoint_type
        }

        # Save checkpoint
        checkpoint_path = os.path.join(
            self.output_dir,
            f'checkpoint_{checkpoint_type}_{datetime.now().strftime("%H%M%S")}.pt'
        )
        torch.save(checkpoint_data, checkpoint_path)

        # Save model separately for easy loading
        model_path = os.path.join(self.output_dir, f'model_{checkpoint_type}.pt')
        torch.save(self.model.state_dict(), model_path)

        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        return checkpoint_path

    def generate_training_report(self):
        """Generate comprehensive training report."""
        elapsed_time = (datetime.now() - self.start_time).total_seconds()

        # Calculate statistics
        avg_episode_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0.0
        avg_episode_length = np.mean(self.episode_lengths) if self.episode_lengths else 0.0
        success_rate = self.success_count / self.episode_count if self.episode_count > 0 else 0.0
        episodes_per_hour = self.episode_count / (elapsed_time / 3600) if elapsed_time > 0 else 0.0

        # Recent performance (last 100 episodes)
        recent_rewards = self.episode_rewards[-100:] if len(self.episode_rewards) >= 100 else self.episode_rewards
        recent_avg_reward = np.mean(recent_rewards) if recent_rewards else 0.0

        report = {
            'training_summary': {
                'start_time': self.start_time.isoformat(),
                'elapsed_time_hours': elapsed_time / 3600,
                'total_episodes': self.episode_count,
                'total_steps': self.total_steps,
                'episodes_per_hour': episodes_per_hour,
                'steps_per_second': self.total_steps / elapsed_time if elapsed_time > 0 else 0.0
            },
            'performance_metrics': {
                'average_episode_reward': avg_episode_reward,
                'average_episode_length': avg_episode_length,
                'success_rate': success_rate,
                'total_successes': self.success_count,
                'recent_average_reward': recent_avg_reward
            },
            'training_progress': {
                'replay_buffer_size': len(self.replay_buffer),
                'performance_evaluations': len(self.performance_history),
                'system_metrics_collected': len(self.system_metrics)
            },
            'system_info': {
                'device': str(self.device),
                'cuda_available': torch.cuda.is_available(),
                'model_parameters': sum(p.numel() for p in self.model.parameters()),
                'final_system_metrics': self.system_metrics[-1] if self.system_metrics else {}
            }
        }

        # Save report
        report_path = os.path.join(self.output_dir, 'training_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        return report

    def run_5hour_training(self):
        """Execute the complete 5-hour training session."""
        self.logger.info("🚀 Starting 5-Hour Autonomous Training Session")
        self.logger.info("=" * 80)

        try:
            last_checkpoint_time = time.time()
            last_evaluation_time = time.time()
            last_report_time = time.time()
            checkpoint_interval = 1800  # 30 minutes
            evaluation_interval = 600   # 10 minutes
            report_interval = 300       # 5 minutes

            while (datetime.now() - self.start_time).total_seconds() < self.training_duration:
                current_time = time.time()
                elapsed_hours = (datetime.now() - self.start_time).total_seconds() / 3600

                # Collect experience and train - optimized training frequency for RTX 4050
                episode_reward, episode_steps, success = self.collect_experience()
                # Train more frequently with GPU
                if self.episode_count % 2 == 0 or len(self.replay_buffer) > 1000:
                    loss = self.train_policy()
                else:
                    loss = 0.0

                # Periodic evaluation
                if current_time - last_evaluation_time > evaluation_interval:
                    avg_reward, success_rate = self.evaluate_performance()
                    self.performance_history.append({
                        'time': current_time,
                        'elapsed_hours': elapsed_hours,
                        'avg_reward': avg_reward,
                        'success_rate': success_rate,
                        'episode_count': self.episode_count,
                        'total_steps': self.total_steps
                    })
                    self.success_rates.append(success_rate)
                    last_evaluation_time = current_time

                    self.logger.info(f"Evaluation at {elapsed_hours:.2f}h: Avg Reward: {avg_reward:.2f}, Success Rate: {success_rate:.3f}")

                # Periodic checkpointing
                if current_time - last_checkpoint_time > checkpoint_interval:
                    self.save_checkpoint(f"hour_{int(elapsed_hours)}")
                    last_checkpoint_time = current_time

                # Periodic reporting
                if current_time - last_report_time > report_interval:
                    self.monitor_system_resources()
                    avg_recent_reward = np.mean(self.episode_rewards[-50:]) if len(self.episode_rewards) >= 50 else episode_reward
                    recent_success_rate = np.mean([1 if r > 50 else 0 for r in self.episode_rewards[-50:]]) if len(self.episode_rewards) >= 50 else (1 if success else 0)

                    self.logger.info(
                        f"Progress {elapsed_hours:.2f}h/{5.0}h | "
                        f"Episode: {self.episode_count} | "
                        f"Steps: {self.total_steps} | "
                        f"Recent Reward: {avg_recent_reward:.2f} | "
                        f"Recent Success: {recent_success_rate:.3f} | "
                        f"Loss: {loss:.4f}"
                    )
                    last_report_time = current_time

                # Brief pause to prevent overwhelming the system
                time.sleep(0.01)

            # Final operations
            self.logger.info("🎯 5-Hour Training Session Complete!")
            self.logger.info("Performing final operations...")

            # Final evaluation
            final_avg_reward, final_success_rate = self.evaluate_performance(num_episodes=50)
            self.logger.info(f"Final Evaluation: Avg Reward: {final_avg_reward:.2f}, Success Rate: {final_success_rate:.3f}")

            # Final checkpoint
            final_checkpoint_path = self.save_checkpoint("final")

            # Log hardware utilization summary
            if torch.cuda.is_available():
                gpu_memory_used = torch.cuda.max_memory_allocated() / (1024**3)
                self.logger.info(f"Peak GPU Memory Used: {gpu_memory_used:.2f} GB")

            cpu_count = os.cpu_count()
            self.logger.info(f"CPU Cores Utilized: {cpu_count}")

            # Generate comprehensive report
            final_report = self.generate_training_report()

            # Save training data
            self.save_training_data()

            # Create transfer package
            self.create_transfer_package()

            self.logger.info("✅ 5-Hour Training Session Successfully Completed!")
            self.logger.info(f"🖥️ Hardware: RTX 4050 + i5-13450HX + 16GB RAM optimized")
            self.logger.info(f"📁 Transfer folder ready: {self.output_dir}")
            self.logger.info(f"📊 Total Episodes: {self.episode_count}")
            self.logger.info(f"🎯 Final Success Rate: {final_success_rate:.3f}")
            self.logger.info(f"🏆 Final Average Reward: {final_avg_reward:.2f}")

            return True

        except Exception as e:
            self.logger.error(f"Training failed with error: {e}")
            self.logger.error(traceback.format_exc())

            # Save emergency checkpoint
            try:
                self.save_checkpoint("emergency")
                self.logger.info("Emergency checkpoint saved")
            except:
                pass

            return False

    def save_training_data(self):
        """Save all training data for transfer."""
        data_dir = os.path.join(self.output_dir, "training_data")
        os.makedirs(data_dir, exist_ok=True)

        # Save replay buffer (sample if too large)
        if len(self.replay_buffer) > 10000:
            sampled_buffer = np.random.choice(self.replay_buffer, 10000, replace=False).tolist()
        else:
            sampled_buffer = self.replay_buffer

        with open(os.path.join(data_dir, "replay_buffer.pkl"), 'wb') as f:
            pickle.dump(sampled_buffer, f)

        # Save training metrics
        training_data = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'success_rates': self.success_rates,
            'performance_history': self.performance_history,
            'system_metrics': self.system_metrics
        }

        with open(os.path.join(data_dir, "training_metrics.json"), 'w') as f:
            json.dump(training_data, f, indent=2)

        self.logger.info(f"Training data saved to {data_dir}")

    def create_transfer_package(self):
        """Create a complete transfer package."""
        # Create README for the transfer package
        readme_content = f"""# 5-HOUR TRAINING RESULTS TRANSFER PACKAGE
Generated: {datetime.now().isoformat()}
Training Duration: 5 hours
Device: {self.device}

## Contents:
- model_final.pt: Final trained model state dict
- checkpoint_final_*.pt: Complete training checkpoint
- training_report.json: Comprehensive training metrics
- training_log_*.log: Complete training logs
- training_data/: Raw training data and metrics
- plots/: Training visualization plots (if generated)

## Integration Instructions:
1. Copy this entire folder to your main development environment
2. Load the model using: torch.load('model_final.pt')
3. Review training_report.json for performance summary
4. Check logs for detailed training progression

## Training Summary:
- Total Episodes: {self.episode_count}
- Total Steps: {self.total_steps}
- Success Rate: {self.success_count / self.episode_count if self.episode_count > 0 else 0:.3f}
- Average Reward: {np.mean(self.episode_rewards) if self.episode_rewards else 0:.2f}

## Model Architecture:
- Input Dimension: 9 (relative position, velocity, distance, fuel, time)
- Output Dimension: 3 (thrust vector)
- Hidden Layers: [256, 256, 128]
- Total Parameters: {sum(p.numel() for p in self.model.parameters())}

Ready for seamless integration into main project!
"""

        with open(os.path.join(self.output_dir, "README.md"), 'w') as f:
            f.write(readme_content)

        self.logger.info("Transfer package created with README")

def main():
    """Main execution function."""
    print("🚀 AUTONOMOUS 5-HOUR TRAINING TEST")
    print("=" * 80)
    print("This script will run continuously for 5 hours training a spacecraft docking AI.")
    print("The training will create a complete transfer folder with all results.")
    print("=" * 80)

    # Confirmation
    response = input("Are you ready to start the 5-hour training? (yes/no): ").lower()
    if response != 'yes':
        print("Training cancelled.")
        return

    print("\n🚀 Initializing 5-Hour Training Session...")

    # Create training manager
    trainer = FiveHourTrainingManager()

    # Run training
    success = trainer.run_5hour_training()

    if success:
        print("\n" + "=" * 80)
        print("✅ 5-HOUR TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📁 Transfer Folder: {trainer.output_dir}")
        print(f"📊 Episodes Completed: {trainer.episode_count}")
        print(f"🎯 Final Success Rate: {trainer.success_count / trainer.episode_count if trainer.episode_count > 0 else 0:.3f}")
        print("🔄 Ready for seamless integration into main project!")
        print("=" * 80)
    else:
        print("\n❌ Training encountered issues. Check logs for details.")

    return success

if __name__ == "__main__":
    main()
