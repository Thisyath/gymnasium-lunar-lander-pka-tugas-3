import numpy as np
import gymnasium as gym
from enum import Enum

# =========================
# ENUM untuk Aksi dan Observasi
# =========================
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

# =========================
# Kelas PID Controller
# =========================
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
        return self.kp * error + self.ki * self.integral + self.kd * derivative

# =========================
# Inisialisasi PID
# =========================
angle_pid = PID(kp=0.8, ki=0.0, kd=0.2)
vy_pid    = PID(kp=1.0, ki=0.0, kd=0.3)

# =========================
# Fungsi Agen
# =========================
def rocket_agent_function(observation):
    x      = observation[Obs.X.value]
    vx     = observation[Obs.VX.value]
    vy     = observation[Obs.VY.value]
    angle  = observation[Obs.ANGLE.value]
    ang_v  = observation[Obs.ANGULAR_VELOCITY.value]
    left_contact  = observation[Obs.LEFT_LEG_CONTACT.value]
    right_contact = observation[Obs.RIGHT_LEG_CONTACT.value]

    if left_contact or right_contact:
        return Act.NO_OP.value

    # Kontrol sudut
    target_angle = 0.25 * x + 0.5 * vx
    angle_error = target_angle - angle
    torque = angle_pid.compute(angle_error)

    if torque > 0.1:
        return Act.LEFT.value
    elif torque < -0.1:
        return Act.RIGHT.value

    # Kontrol kecepatan vertikal
    target_vy = -0.1
    vy_error = target_vy - vy
    thrust = vy_pid.compute(vy_error)

    if thrust > 0.1:
        return Act.MAIN.value

    return Act.NO_OP.value

# =========================
# Jalankan 1 episode
# =========================
def run_episode(agent_function, render=False):
    env = gym.make("LunarLander-v3", render_mode="human" if render else None)
    observation, _ = env.reset()
    total_reward = 0.0

    for _ in range(1000):
        action = agent_function(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

        if terminated or truncated:
            break

    env.close()

    # Batasi reward maksimum 100
    return min(total_reward, 100)

# =========================
# Jalankan banyak episode
# =========================
def run_episodes(agent_function, n=100, render=False):
    rewards = []
    success = 0

    for i in range(n):
        reward = run_episode(agent_function, render=render)
        rewards.append(reward)

        if reward >= 100:   # sukses jika sudah mencapai reward maksimum
            success += 1

        print(f"Episode {i+1:3d}: Reward = {reward:.2f}")

    return rewards, success

# =========================
# Main Program
# =========================
if __name__ == "__main__":
    rewards, success = run_episodes(rocket_agent_function, n=100, render=True)

    print("\n=== HASIL AKHIR ===")
    print(f"Rata-rata reward : {np.mean(rewards):.2f}")
    print(f"Reward maksimum  : {np.max(rewards):.2f}")
    print(f"Reward minimum   : {np.min(rewards):.2f}")
    print(f"Sukses landing   : {success}/100")
