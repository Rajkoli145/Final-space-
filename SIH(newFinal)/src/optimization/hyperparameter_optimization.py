
import optuna
from stable_baselines3 import PPO
from src.environments.spacecraft_docking_env import SpacecraftDockingEnv

def optimize_hyperparameters(n_trials=20):
    """Optimize PPO hyperparameters using Optuna."""

    def objective(trial):
        # Suggest hyperparameters
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        n_steps = trial.suggest_categorical('n_steps', [512, 1024, 2048])
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
        n_epochs = trial.suggest_int('n_epochs', 3, 30)
        gamma = trial.suggest_float('gamma', 0.9, 0.9999)

        # Create environment
        env = SpacecraftDockingEnv()

        # Create model with suggested hyperparameters
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            verbose=0
        )

        # Train for evaluation
        model.learn(total_timesteps=10000)

        # Evaluate performance
        total_reward = 0
        n_episodes = 10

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

    # Create study and optimize
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    return study.best_params

if __name__ == "__main__":
    best_params = optimize_hyperparameters()
    print(f"Best hyperparameters: {best_params}")
