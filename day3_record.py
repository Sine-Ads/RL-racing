import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.vec_env import VecVideoRecorder

# Same wrapper we used during training
# Must match exactly otherwise the model sees a different environment
import numpy as np

class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if reward < 0:
            reward *= 3
        speed_proxy = obs[84:96, 48, 1]
        speed = np.mean(speed_proxy)
        if speed < 20:
            reward -= 0.5
        if reward > 0:
            reward *= 1.2
        return obs, reward, terminated, truncated, info

def make_env():
    env = gym.make("CarRacing-v3", render_mode="rgb_array")
    env = CustomRewardWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# Record 500 steps
env = VecVideoRecorder(
    env,
    video_folder="videos/",
    record_video_trigger=lambda step: step == 0,
    video_length=500,
    name_prefix="custom_reward_agent"
)

# Load the custom reward trained model
model = PPO.load("models/ppo_custom_reward_final", env=env)

obs = env.reset()
for _ in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

env.close()
print("Video saved to videos/")