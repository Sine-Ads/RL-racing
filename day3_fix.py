import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.callbacks import CheckpointCallback
import os

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

class FixedRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.prev_reward = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # --- GENTLE REWARD SHAPING ---

        # 1. Keep the original reward as is — don't touch the base signal
        # The -0.1 per step already discourages wasting time
        # The tile reward already encourages forward progress

        # 2. Add a small speed bonus when on track and moving
        # Read speed from the green bar at bottom of image (same as before)
        # But this time we REWARD speed rather than PENALISE slowness
        speed_proxy = obs[84:96, 48, 1]  # green channel of speed bar
        speed = np.mean(speed_proxy)

        if reward > 0 and speed > 30:
            # Small bonus only when already on track AND moving fast
            # Keeps reward scale narrow — never more than +0.3 extra
            reward += 0.3 * (speed / 255)

        # 3. No extra penalties at all — let the -0.1 time penalty do the work
        # Stopping is already punished by time bleeding away with no tile reward
        # Adding more penalties just creates new loopholes

        return obs, reward, terminated, truncated, info

def make_env():
    env = gym.make("CarRacing-v3", render_mode="rgb_array")
    env = FixedRewardWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# Fine-tune from the original 100k model, not the broken one
# The broken custom reward model learned bad behaviour
# so we go back to the last good checkpoint
model = PPO.load("models/ppo_carracing_final", env=env)

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path="models/",
    name_prefix="ppo_fixed_reward"
)

print("Starting training with fixed reward...")
model.learn(
    total_timesteps=100000,
    callback=checkpoint_callback,
    progress_bar=True,
    reset_num_timesteps=False
)

model.save("models/ppo_fixed_reward_final")
print("Done. Model saved.")
env.close()