import numpy as np
import gymnasium as gym
from enum import Enum

# =========================
# ENUM untuk Aksi dan Observasi
# =========================
class Act(Enum):
    LEFT = 1       # Thruster kiri
    RIGHT = 3      # Thruster kanan
    MAIN = 2       # Mesin utama (bawah)
    NO_OP = 0      # Tidak melakukan apa-apa

class Obs(Enum):
    X = 0                  # Posisi horizontal
    Y = 1                  # Posisi vertikal
    VX = 2                 # Kecepatan horizontal
    VY = 3                 # Kecepatan vertikal
    ANGLE = 4              # Sudut rotasi lander
    ANGULAR_VELOCITY = 5   # Kecepatan rotasi
    LEFT_LEG_CONTACT = 6   # Apakah kaki kiri menyentuh tanah
    RIGHT_LEG_CONTACT = 7  # Apakah kaki kanan menyentuh tanah

# =========================
# Kelas PID Controller
# =========================
class PID:
    def __init__(self, kp, ki, kd):
        """Inisialisasi parameter PID."""
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, error, dt=1.0):
        """Hitung output PID berdasarkan error."""
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

# =========================
# Inisialisasi dua controller PID
# =========================
angle_pid = PID(kp=0.8, ki=0.0, kd=0.2)   # PID untuk kontrol sudut
vy_pid    = PID(kp=1.0, ki=0.0, kd=0.3)   # PID untuk kontrol kecepatan vertikal

# =========================
# Fungsi Agen (Policy)
# =========================
def rocket_agent_function(observation):
    """
    Agen pengendali roket berbasis PID.
    Menggunakan PID untuk menstabilkan sudut & mengontrol kecepatan vertikal.
    """
    # Ambil nilai dari observasi
    x      = observation[Obs.X.value]
    vx     = observation[Obs.VX.value]
    vy     = observation[Obs.VY.value]
    angle  = observation[Obs.ANGLE.value]
    ang_v  = observation[Obs.ANGULAR_VELOCITY.value]
    left_contact  = observation[Obs.LEFT_LEG_CONTACT.value]
    right_contact = observation[Obs.RIGHT_LEG_CONTACT.value]

    # Jika sudah menyentuh tanah → tidak melakukan apa-apa
    if left_contact or right_contact:
        return Act.NO_OP.value

    # --- Kontrol sudut dengan PID ---
    target_angle = 0.25 * x + 0.5 * vx   # target sudut: ingin lurus & ke tengah
    angle_error = target_angle - angle
    torque = angle_pid.compute(angle_error)

    if torque > 0.1:
        return Act.LEFT.value   # nyalakan thruster kiri
    elif torque < -0.1:
        return Act.RIGHT.value  # nyalakan thruster kanan

    # --- Kontrol kecepatan turun dengan PID ---
    target_vy = -0.1   # ingin turun pelan
    vy_error = target_vy - vy
    thrust = vy_pid.compute(vy_error)

    if thrust > 0.1:
        return Act.MAIN.value   # nyalakan mesin utama

    # Jika semua stabil → tidak melakukan apa-apa
    return Act.NO_OP.value

# =========================
# Jalankan 1 episode
# =========================
def run_episode(agent_function, render=False):
    """
    Jalankan satu episode di LunarLander.
    """
    # Buat environment, gunakan pygame renderer jika render=True
    env = gym.make("LunarLander-v3", render_mode="human" if render else None)

    observation, _ = env.reset()  # reset environment
    total_reward = 0.0

    # Maksimum 1000 langkah per episode
    for _ in range(1000):
        action = agent_function(observation)          # pilih aksi dari agen
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

        if terminated or truncated:  # episode selesai
            break

    env.close()
    return total_reward

# =========================
# Jalankan banyak episode
# =========================
def run_episodes(agent_function, n=100, render=False):
    """
    Jalankan n episode dengan agent dan simpan semua reward.
    """
    rewards = []
    for i in range(n):
        reward = run_episode(agent_function, render=render)
        rewards.append(reward)
        print(f"Episode {i+1:3d}: Reward = {reward:.2f}")
    return rewards

# =========================
# Main Program
# =========================
if __name__ == "__main__":
    rewards = run_episodes(rocket_agent_function, n=100, render=True)  # render aktif
    print("\n=== HASIL AKHIR ===")
    print(f"Rata-rata reward : {np.mean(rewards):.2f}")
    print(f"Reward maksimum  : {np.max(rewards):.2f}")
    print(f"Reward minimum   : {np.min(rewards):.2f}")
