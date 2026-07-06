"""
Records a video of the trained PPO agent driving ObstacleCarRacing.
Saves an .mp4 you can drop straight into your README or repo.
"""

import numpy as np
import imageio
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from obstacle_env import ObstacleCarRacing

MODEL_PATH = "ppo_obstacle_racer.zip"
OUTPUT_PATH = "obstacle_racer_run.mp4"
FPS = 50  # CarRacing runs at 50 fps internally, matches real playback speed

env = ObstacleCarRacing(render_mode="rgb_array", continuous=True, num_obstacles=6, collision_penalty=-5.0)
env = TimeLimit(env, max_episode_steps=1000)
model = PPO.load(MODEL_PATH)

obs, info = env.reset(seed=3)  # change seed for a different track/obstacle layout
frames = [env.render()]

done = False
ep_reward = 0.0
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    ep_reward += reward
    frames.append(env.render())
    done = terminated or truncated

env.close()
print(f"episode reward: {ep_reward:.1f}  collisions: {info['total_collisions']}  frames: {len(frames)}")

imageio.mimsave(OUTPUT_PATH, frames, fps=FPS)
print(f"saved video to {OUTPUT_PATH}")
