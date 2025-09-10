
import torch
from stable_baselines3 import PPO
from src.environments.spacecraft_docking_env import SpacecraftDockingEnv

class TransferLearningManager:
    """Advanced transfer learning for spacecraft AI."""

    def __init__(self):
        self.base_models = {}

    def create_base_model(self, scenario: str, timesteps: int = 100000):
        """Create base model for transfer learning."""
        env = SpacecraftDockingEnv()
        model = PPO("MlpPolicy", env, verbose=1)
        model.learn(total_timesteps=timesteps)

        self.base_models[scenario] = model
        return model

    def transfer_to_new_scenario(self, base_scenario: str, new_scenario: str,
                               fine_tune_steps: int = 10000):
        """Transfer learning to new scenario."""
        if base_scenario not in self.base_models:
            raise ValueError(f"Base model for {base_scenario} not found")

        base_model = self.base_models[base_scenario]

        # Create new environment for target scenario
        new_env = SpacecraftDockingEnv()

        # Create new model with same architecture
        new_model = PPO("MlpPolicy", new_env, verbose=1)

        # Transfer weights
        new_model.policy.load_state_dict(base_model.policy.state_dict())

        # Fine-tune on new scenario
        new_model.learn(total_timesteps=fine_tune_steps)

        return new_model

    def evaluate_transfer_effectiveness(self, base_model, transferred_model,
                                      new_env, n_episodes: int = 100):
        """Evaluate effectiveness of transfer learning."""

        def evaluate_model(model, env):
            total_reward = 0
            for _ in range(n_episodes):
                obs, _ = env.reset()
                done = False
                episode_reward = 0

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    episode_reward += reward

                total_reward += episode_reward
            return total_reward / n_episodes

        base_performance = evaluate_model(base_model, new_env)
        transfer_performance = evaluate_model(transferred_model, new_env)

        improvement = transfer_performance - base_performance

        return {
            'base_performance': base_performance,
            'transfer_performance': transfer_performance,
            'improvement': improvement,
            'transfer_effective': improvement > 0
        }
