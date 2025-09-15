import numpy as np
import gymnasium as gym
from enum import Enum

class Act(Enum):
    LEFT = 1
    RIGHT = 3
    MAIN = 2
    NO_OP = 0

class Obs(Enum):
    X = 0
    Y = 1
    VX = 2
    VY = 3
    ANGLE = 4
    ANGULAR_VELOCITY = 5
    LEFT_LEG_CONTACT = 6
    RIGHT_LEG_CONTACT = 7

# PID helper class
class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, error, dt=1.0):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        return self.kp*error + self.ki*self.integral + self.kd*derivative


angle_pid = PID(kp=1.2, ki=0.0, kd=0.4) 
vy_pid    = PID(kp=1.0, ki=0.0, kd=0.3)

def rocket_agent_function(observation):
    x      = observation[Obs.X.value]
    y      = observation[Obs.Y.value]
    vx     = observation[Obs.VX.value]
    vy     = observation[Obs.VY.value]
    angle  = observation[Obs.ANGLE.value]
    angvel = observation[Obs.ANGULAR_VELOCITY.value]
    left_contact  = observation[Obs.LEFT_LEG_CONTACT.value]
    right_contact = observation[Obs.RIGHT_LEG_CONTACT.value]

    # Kalau sudah mendarat → diam
    if left_contact or right_contact:
        return Act.NO_OP.value

    target_angle = 0.25 * x + 0.4 * vx 
    if y < 0.3:  
        target_angle *= 0.5 
    angle_error = target_angle - angle

    torque = angle_pid.compute(angle_error - 0.5 * angvel)

    if torque > 0.1:
        return Act.LEFT.value
    elif torque < -0.1:
        return Act.RIGHT.value

    if y < 0.2:
        target_vy = -0.01   
    elif abs(x) > 0.1 or abs(vx) > 0.1:
        target_vy = 0.05
    else:
        target_vy = -0.05 * (y + 0.1)
        target_vy = max(target_vy, -0.02)   

    vy_error = target_vy - vy
    thrust = vy_pid.compute(vy_error)

    if thrust > 0.1:
        return Act.MAIN.value

    return Act.NO_OP.value

def run_episode_test(agent_function):
    env = gym.make("LunarLander-v3", render_mode=None)

    observation, info = env.reset()

    for _ in range(1000):
        action = agent_function(observation)

        observation, reward, terminated, truncated, info = env.step(action)

        if terminated:
            break

    env.close()
    return reward

def run_episodes(agent_function, n=1000):
    return [run_episode_test(agent_function) for _ in range(n)]


rewards = run_episodes(rocket_agent_function)
print(rewards)

print(f"Average reward: {np.average(rewards)}")
print(f"Success rate: {np.sum(np.array(rewards) == 100)}/{len(rewards)}")