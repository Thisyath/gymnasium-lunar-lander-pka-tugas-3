import gymnasium as gym
from enum import IntEnum

# Actions available in LunarLander
class Action(IntEnum):
    DO_NOTHING = 0
    LEFT = 1
    MAIN = 2
    RIGHT = 3

# Indices for observation vector
class Obs(IntEnum):
    X = 0
    Y = 1
    VX = 2
    VY = 3
    ANGLE = 4
    ANG_VEL = 5
    LEFT_LEG = 6
    RIGHT_LEG = 7

def better_reflex_agent(obs):
    """A simple reflex policy:
       - Fire main engine if falling fast
       - Use side thrusters to keep angle and horizontal speed small
    """
    vx = obs[Obs.VX]
    vy = obs[Obs.VY]
    angle = obs[Obs.ANGLE]

    # Main engine when descending quickly
    if vy < -0.3:
        return Action.MAIN

    # If tilted or moving right -> fire right thruster
    if angle > 0.1 or vx > 0.5:
        return Action.RIGHT

    # If tilted or moving left -> fire left thruster
    if angle < -0.1 or vx < -0.5:
        return Action.LEFT

    return Action.DO_NOTHING

def evaluate(agent, episodes=100, render=False):
    env = gym.make("LunarLander-v3", render_mode="human" if render else None)
    total_reward, success = 0, 0

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action = agent(obs)
            obs, r, term, trunc, _ = env.step(action)
            ep_reward += r
            done = term or trunc

        total_reward += ep_reward
        if ep_reward >= 200:
            success += 1
        print(f"Episode {ep+1:3d}: reward = {ep_reward:7.2f}")

    env.close()
    print("\n=== RESULTS ===")
    print(f"Average reward: {total_reward/episodes:.2f}")
    print(f"Successful landings: {success}/{episodes}")

if __name__ == "__main__":
    evaluate(better_reflex_agent, episodes=100, render=True)