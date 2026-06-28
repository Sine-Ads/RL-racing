import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.vec_env import VecVideoRecorder

# Wrap environment the same way we did during training
# VecTransposeImage is needed because CnnPolicy expects (channels, height, width)
def make_env():
    return gym.make("CarRacing-v3", render_mode="rgb_array")

env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# Record 500 steps starting from step 0
env = VecVideoRecorder(
    env,
    video_folder="videos/",
    record_video_trigger=lambda step: step == 0,
    video_length=500,
    name_prefix="trained_agent"
)

# Load the saved model from training
model = PPO.load("models/ppo_carracing_final", env=env)

# Run the trained agent
obs = env.reset()
for _ in range(500):
    # predict() uses the learned policy, not random actions
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

env.close()
print("Video saved to videos/")