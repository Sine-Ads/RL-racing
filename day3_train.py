import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.callbacks import CheckpointCallback
import os

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Custom wrapper that modifies the reward function
# We inherit from gym.Wrapper to intercept the step() call
class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.prev_reward = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # --- REWARD MODIFICATIONS ---

        # 1. Penalise going off track more heavily
        # Default penalty is -0.1 per step, we increase it when reward is negative
        if reward < 0:
            reward *= 3  # triple the penalty for off-track steps

        # 2. Penalise slow speed by checking the green bar at bottom of screen
        # The bottom 12 rows of the image contain the speed/sensor display
        # We use the raw observation to detect if the car is barely moving
        speed_proxy = obs[84:96, 48, 1]  # green channel of speed bar
        speed = np.mean(speed_proxy)
        if speed < 20:  # car is moving very slowly
            reward -= 0.5  # additional penalty for being too slow

        # 3. Small bonus for staying on track (reward already positive)
        if reward > 0:
            reward *= 1.2  # amplify positive rewards slightly

        return obs, reward, terminated, truncated, info

def make_env():
    env = gym.make("CarRacing-v3", render_mode="rgb_array")
    env = CustomRewardWrapper(env)  # wrap with custom reward
    return env

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# Load the previous model and continue training from it
# This is called fine-tuning — we don't start from scratch
model = PPO.load("models/ppo_carracing_final", env=env)

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path="models/",
    name_prefix="ppo_custom_reward"
)

print("Starting training with custom reward...")
model.learn(
    total_timesteps=100000,
    callback=checkpoint_callback,
    progress_bar=True,
    reset_num_timesteps=False  # continue timestep count from where we left off
)

model.save("models/ppo_custom_reward_final")
print("Done. Model saved.")
env.close()