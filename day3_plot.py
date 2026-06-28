import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import PPO
import gymnasium as gym
import os

# Load the training log from the monitor file
# Monitor wraps the env and saves episode rewards to a csv automatically
os.makedirs("plots", exist_ok=True)

# Re-run a quick evaluation to get reward data across episodes
def make_env():
    return Monitor(gym.make("CarRacing-v3", render_mode="rgb_array"))

env = make_env()
model = PPO.load("models/ppo_carracing_final")

episode_rewards = []

# Run 10 episodes and record total reward per episode
for ep in range(10):
    obs, _ = env.reset()
    total_reward = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    episode_rewards.append(total_reward)
    print(f"Episode {ep+1} reward: {total_reward:.2f}")

env.close()

# Plot
plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, marker="o", color="blue")
plt.title("Reward per episode (trained agent, 100k steps)")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.grid(True)
plt.savefig("plots/reward_curve.png")
plt.show()
print("Plot saved to plots/reward_curve.png")