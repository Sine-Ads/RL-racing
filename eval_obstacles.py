"""
Runs a trained agent for N episodes on ObstacleCarRacing and reports
reward + collision stats -- this is the evidence for your README:
did the agent learn to avoid obstacles, or just eat the penalty and
plow through?
"""

import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from obstacle_env import ObstacleCarRacing

MODEL_PATH = "ppo_obstacle_racer.zip"
N_EPISODES = 10

# same TimeLimit(max_episode_steps=1000) and collision_penalty=-5.0 used in
# train_obstacles.py -- must match training so these numbers are comparable
# to what's in tensorboard, not a different (truncated/differently-penalized) episode
env = ObstacleCarRacing(render_mode="rgb_array", continuous=True, num_obstacles=6, collision_penalty=-5.0)
env = TimeLimit(env, max_episode_steps=1000)
model = PPO.load(MODEL_PATH)

rewards, collisions = [], []
for ep in range(N_EPISODES):
    obs, info = env.reset(seed=ep)
    done = False
    ep_reward = 0.0
    steps = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        steps += 1
        done = terminated or truncated
    rewards.append(ep_reward)
    collisions.append(info["total_collisions"])
    print(f"episode {ep}: reward={ep_reward:.1f}  collisions={info['total_collisions']}  steps={steps}")

env.close()
print(f"\nmean reward: {np.mean(rewards):.1f}  mean collisions: {np.mean(collisions):.2f}")