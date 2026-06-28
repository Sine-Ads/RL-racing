import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.vec_env import VecVideoRecorder

# Must match the wrapper used during training exactly
# otherwise the model sees a different environment than it was trained on
class FixedRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        speed_proxy = obs[84:96, 48, 1]
        speed = np.mean(speed_proxy)

        # Same gentle speed bonus — reward fast on-track movement
        if reward > 0 and speed > 30:
            reward += 0.3 * (speed / 255)

        return obs, reward, terminated, truncated, info

def make_env():
    env = gym.make("CarRacing-v3", render_mode="rgb_array")
    env = FixedRewardWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

env = VecVideoRecorder(
    env,
    video_folder="videos/",
    record_video_trigger=lambda step: step == 0,
    video_length=500,
    name_prefix="fixed_reward_agent"
)

# Load the fixed reward model
model = PPO.load("models/ppo_fixed_reward_final", env=env)

obs = env.reset()
for _ in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

env.close()
print("Video saved to videos/")