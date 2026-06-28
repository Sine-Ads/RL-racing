# RL Racing Agent

## Overview

This is an RL racing agent which learns how to race and navigate a 2D track built using pre-existing libraries of stable-baselines3 and gymnasium. The learning takes place in a simulated environment CarRacing-v3 via gymnasium with reinforcement learning where the agent learns through trial and error, receiving rewards for staying on track and penalties for wasting time using a PPO algorithm and CnnPolicy due to observation being in raw pixels.

---

## Environment

- **Libraries:** The libraries used are gymnasium + stable-baselines3 due to gymnasium being the industry standard API of reinforcement learning and as an addition CarRacing-v3 is built in making it a great choice. stable-baselines3 was used rather than PPO from scratch to reduce complexity as the assignment was RL understanding not implementation.
- **Environment:** CarRacing-v3 is used as it provides great physics, track generation, rendering and a reward signal out of the box.
- **Why this environment over a custom one:** It is a natural choice as building reliable physics and rendering would take a long time which is not the point of the assignment.

---

## State Space

The agent observes 96x96 RGB images at each timestep (27,648 pixel values). It doesn't access variables like speed, position or heading and makes all inferences from the pixels. CnnPolicy is used to process the image and provide information about spatial data for the network to make decisions. We can improve it further by including speed, heading and track position.

---

## Action Space

The continuous action space uses a set of 3 values output: Steering (-1 to 1), gas (0 to 1) and brake (0 to 1) with outputs being exact float values. This was chosen over a discrete action space as DQN does not support continuous actions at all, which would lose precision over steering control.

---

## Reward Function

### Default Reward (Run 1)

The first run used a default reward of -0.1 per timestep (time penalty) + positive reward per new track tile visited. This was ineffective as a random agent never tried to visit any new tiles leading to a decrease in total reward from +5.49 to -11.5 over 500 steps.

### Modified Reward — Attempt 1 (Run 2)

To make the model more efficient, harsher penalties were added for going off track. This led to the explained variance collapsing at -0.584 leading the car agent to never move forward. This behaviour can be explained due to reward hacking — a phenomenon where the agent takes the safest action to increase the total reward even if it is not the required outcome, as seen with the car not even moving to maximise the total reward.

### Fixed Reward — Attempt 2 (Run 3)

To improve on the previous run, a gentler reward was implemented which caused a great improvement in the agent's behaviour. A small speed bonus was added only when the agent was on track and moving fast, replacing all extra penalties. We had an improved variance of 0.902 with the car moving perfectly for nearly 5 seconds but the car regressed into spinning circles at the end due to reward hacking behaviour.

---

## Training Process

### Run 1 — Baseline (100k Steps)

In the first run the agent ran for 26 mins on RTX 4050 and the progress was checked at three different timesteps.

| Timestep | FPS | Explained Variance | Loss | Value Loss |
|---|---|---|---|---|
| 22k | 55 | 0.365 | 0.554 | 1.78 |
| 50k | 61 | 0.967 | 0.166 | 1.03 |
| 100k | 63 | 0.721 | -0.0367 | 0.0516 |

At 22k steps there was a framerate of 55 fps on GPU with an explained variance of 0.365. The high entropy of the model suggested that the model was still exploring.

Near 50k steps there was an increase in variance from 0.365 to 0.967 with loss dropping from 0.554 to 0.166 with the policy converging.

At the end of the learning at 100k steps the framerate was at 63 fps with the explained variance settling at 0.721 with a peak of 0.967 where the value loss converged to 0.05 with a well trained critic.

### Run 2 — Aggressive Penalty (100k Fine-tune)

In the second run with the updated reward the model was fine-tuned using the previous run's training to help increase training efficiency. Run 1 was used as the base rather than starting from scratch so the agent did not have to relearn basic movement. The progress was checked at two different timestamps.

| Timestep | FPS | Explained Variance | Loss | Value Loss |
|---|---|---|---|---|
| 50k | 65 | 0.952 | 1.49 | 16.1 |
| 100k | 67 | -0.584 | 0.128 | 0.317 |

At 50k the explained variance was at 0.952 with a loss of 1.49 and a framerate of 65 fps.

At 100k the explained variance decreased to a low of -0.584 with a loss of 0.128 and an fps of 67. The low explained variance caused the model to be ineffective with the agent not even moving.

### Run 3 — Gentle Speed Bonus (100k Fine-tune)

In the third run there was a softer reward helping the model to improve. Run 1 was again used as the base rather than Run 2 as Run 2 had learned to stop — fine-tuning from it would require unlearning that bad behaviour before learning anything useful. There were improvements at the two timesteps which were checked.

| Timestep | FPS | Explained Variance | Loss | Value Loss |
|---|---|---|---|---|
| 50k | 65 | 0.747 | 0.766 | 3.83 |
| 100k | 65 | 0.902 | 0.159 | 2.65 |

At 50k the explained variance was stabilised at 0.747 with a loss of 0.766 with an fps of 65.

At 100k the explained variance reached 0.902 with a loss of 0.159 with fps of 65 showing a remarkable improvement from the second run.

---

## Exploration vs Exploitation

The difference between exploration and exploitation is that exploration mainly focuses on finding new paths rather than sticking with the same known route whereas exploitation focuses on maximising the total reward by sticking with the known route.

The balance is maintained by using PPO which uses entropy to manage this where high entropy means that the agent explores with the agent outputting a spread of different actions. At 22k steps entropy was -4.17 showing the agent was still largely exploring. By 100k steps entropy had dropped to -3.64 showing the agent was becoming more decisive and exploiting its learned policy.

`deterministic=True` during evaluation removes the randomness and always picks the highest probability action — pure exploitation with zero exploration, giving the cleanest view of what the policy actually learned.

---

## Failure Cases

### Failure 1 — Reward Hacking (Drifting)

The first failure was in Run 1 where the small penalty of -0.1 didn't discourage drifting which caused the model to go off track and drift in circles. This is a form of reward hacking where the model tried to maximise the total reward. A 10-episode evaluation showed reward ranging from -5.78 to 210 — high variance confirming the policy had not converged and the agent lacked a stable generalised policy.

### Failure 2 — Reward Hacking (Stopping)

In the second run there was a similar reward hacking behaviour where the harsh penalties made the model hesitant to even move forward in order not to decrease the total reward.

![Reward curve](plots/reward_curve.png)

---

## Improvements

The reward was changed to a moderate level which considerably improved the model in Run 3 where the model outputted the best result. Replacing penalties with a gentle speed bonus — only rewarding fast on-track movement rather than punishing off-track behaviour — removed the loophole that allowed the agent to game the reward by staying still.

---

## Videos

## Videos
- **untrained_agent** — The untrained agent produced near-zero action outputs due to randomly initialised weights, causing the car to inch forward slowly with no steering  
  [Watch](videos/untrained_agent-step-0-to-step-500.mp4)

- **trained_agent** — After 100k steps the agent learned to move forward and attempt turns but regressed into drifting in circles as a form of reward hacking  
  [Watch](videos/trained_agent-step-0-to-step-500.mp4)

- **custom_reward_agent** — With aggressive penalties the agent learned to stop immediately to avoid punishment entirely  
  [Watch](videos/custom_reward_agent-step-0-to-step-500.mp4)

- **fixed_reward_agent** — With the gentle speed bonus the agent drove confidently on track for approximately 5 seconds before losing control on a corner  
  [Watch](videos/fixed_reward_agent-step-0-to-step-500.mp4)

---

## Results Summary

| Run | Explained Variance | Behaviour |
|---|---|---|
| Untrained | — | Inches forward, no steering |
| Run 1 (100k) | 0.721 | Drives then drifts in circles |
| Run 2 (penalty) | -0.584 | Stops immediately |
| Run 3 (bonus) | 0.902 | Drives confidently for ~5 seconds |