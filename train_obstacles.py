"""
Trains PPO on ObstacleCarRacing. Same SB3/CnnPolicy setup as the original
project -- the only change is the env constructor, since ObstacleCarRacing
isn't registered as a gym id, we just instantiate it directly and wrap it
the same way SB3 wraps any custom env.
"""

from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from obstacle_env import ObstacleCarRacing


def make_env():
    env = ObstacleCarRacing(
        render_mode="rgb_array",
        continuous=True,
        num_obstacles=6,          # bump this up in later runs to raise difficulty
        obstacle_radius=3.0,
        collision_penalty=-5.0,   # was -15: first training run showed ep_rew_mean crashing
                                  # to a flat -1150 the moment ep_len_mean jumped past 10k
                                  # steps -- agent was avoiding the racing line entirely
                                  # rather than risk the penalty. Scaling this down so
                                  # avoiding one obstacle isn't worse than just finishing tiles.
    )
    # instantiating ObstacleCarRacing directly (not via gym.make) skips gymnasium's
    # registered TimeLimit for CarRacing-v3 (1000 steps) -- without this, episodes
    # ran 6000-12000 steps in the first training run, which is why reward looked
    # so much worse than expected: it's -0.1/frame over a much longer episode.
    env = TimeLimit(env, max_episode_steps=1000)
    return Monitor(env)  # Monitor wrapper logs episode reward/length/info to your existing tensorboard setup


if __name__ == "__main__":
    env = DummyVecEnv([make_env])

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        tensorboard_log="./tensorboard_obstacles/",
        # keep whatever hyperparameters you already tuned in the original
        # racing project (learning_rate, n_steps, batch_size, etc.) --
        # only the environment changed, so start from the same config
    )

    model.learn(total_timesteps=100_000)
    model.save("ppo_obstacle_racer")