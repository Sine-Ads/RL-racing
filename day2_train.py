import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os

# Create folders to save results
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Create the environment
def make_env():
    return gym.make("CarRacing-v3", render_mode="rgb_array")

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# Create the PPO agent
model = PPO(
    "CnnPolicy",
    env,
    learning_rate=1e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1,
    tensorboard_log="logs/",
    device="cuda"
)

# Save a checkpoint every 10000 steps
checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path="models/",
    name_prefix="ppo_carracing"
)

# Train
print("Starting training...")
model.learn(
    total_timesteps=100000,
    callback=checkpoint_callback,
    progress_bar=True
)

# Save the final model
model.save("models/ppo_carracing_final")
print("Training complete. Model saved.")
env.close()