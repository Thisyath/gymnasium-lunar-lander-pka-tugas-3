import gymnasium as gym
from enum import IntEnum

# =========================
# Definisi Aksi untuk LunarLander
# =========================
class Action(IntEnum):
    DO_NOTHING = 0  # Tidak menyalakan mesin
    LEFT = 1        # Menyalakan mesin samping kiri
    MAIN = 2        # Menyalakan mesin utama (bawah)
    RIGHT = 3       # Menyalakan mesin samping kanan

# =========================
# Indeks untuk vektor observasi (state) dari environment
# =========================
class Obs(IntEnum):
    X = 0          # Posisi horizontal
    Y = 1          # Posisi vertikal
    VX = 2         # Kecepatan horizontal
    VY = 3         # Kecepatan vertikal
    ANGLE = 4      # Sudut kemiringan lander
    ANG_VEL = 5    # Kecepatan rotasi
    LEFT_LEG = 6   # Status kaki kiri (menyentuh tanah atau tidak)
    RIGHT_LEG = 7  # Status kaki kanan (menyentuh tanah atau tidak)

# =========================
# Agen Reflex Sederhana
# =========================
def better_reflex_agent(obs):
    """
    Kebijakan (policy) sederhana berbasis reflex:
    - Nyalakan mesin utama jika jatuh terlalu cepat
    - Gunakan thruster samping untuk menjaga sudut & kecepatan horizontal tetap kecil
    """
    vx = obs[Obs.VX]      # Kecepatan horizontal
    vy = obs[Obs.VY]      # Kecepatan vertikal
    angle = obs[Obs.ANGLE]  # Sudut kemiringan lander

    # Jika jatuh terlalu cepat → nyalakan mesin utama
    if vy < -0.3:
        return Action.MAIN

    # Jika condong ke kanan atau bergerak terlalu cepat ke kanan → nyalakan thruster kanan
    if angle > 0.1 or vx > 0.5:
        return Action.RIGHT

    # Jika condong ke kiri atau bergerak terlalu cepat ke kiri → nyalakan thruster kiri
    if angle < -0.1 or vx < -0.5:
        return Action.LEFT

    # Jika stabil → tidak melakukan apa-apa
    return Action.DO_NOTHING

# =========================
# Fungsi Evaluasi Agen
# =========================
def evaluate(agent, episodes=100, render=False):
    """
    Menjalankan agen pada environment LunarLander
    - agent: fungsi agen yang menerima obs lalu mengembalikan aksi
    - episodes: jumlah episode yang dijalankan
    - render: apakah akan menampilkan animasi environment
    """
    env = gym.make("LunarLander-v3", render_mode="human" if render else None)

    total_reward, success = 0, 0  # Menyimpan total reward & jumlah sukses

    # Loop untuk setiap episode
    for ep in range(episodes):
        obs, _ = env.reset()  # Reset environment → mendapatkan state awal
        done = False
        ep_reward = 0  # Reward per episode

        # Loop untuk menjalankan 1 episode
        while not done:
            action = agent(obs)  # Tentukan aksi dari agent
            obs, r, term, trunc, _ = env.step(action)  # Jalankan aksi
            ep_reward += r      # Tambahkan reward
            done = term or trunc  # Episode selesai jika terminal atau truncated

        total_reward += ep_reward  # Tambahkan reward episode ke total
        if ep_reward >= 200:       # Jika reward tinggi → dianggap sukses
            success += 1

        print(f"Episode {ep+1:3d}: reward = {ep_reward:7.2f}")

    # Tutup environment
    env.close()

    # Tampilkan hasil akhir
    print("\n=== RESULTS ===")
    print(f"Average reward: {total_reward/episodes:.2f}")
    print(f"Successful landings: {success}/{episodes}")

# =========================
# Main Program
# =========================
if __name__ == "__main__":
    # Evaluasi agen reflex sederhana dengan 100 episode & menampilkan render
    evaluate(better_reflex_agent, episodes=100, render=True)
