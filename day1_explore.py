import gymnasium as gym

env = gym.make("CarRacing-v3", render_mode="human")
obs, _ = env.reset()

total_reward = 0
step = 0

for _ in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    step += 1
    
    if step % 50 == 0:
        print(f"Step {step} | Reward this step: {reward:.3f} | Total reward: {total_reward:.3f}")
    
    if terminated or truncated:
        print(f"\nEpisode ended at step {step}")
        print(f"Final total reward: {total_reward:.3f}")
        break

env.close()