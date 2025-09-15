# Simple Reflex-Based Lunar Lander Agent - Pengantar Kecerdasan Artifisial

Nama Anggota :
- Hadri Harazit (11231029)
- Muhammad Aqil Saputra (11231047)
- Muhammad Shadiq Al-Fatiy (11231065)
- Nurul Assyifah (11231075)
- Thisya Darmala (11241083)

Tugas ini menggunakan environment Gymnasium untuk mengimplementasikan agen berbasis reflex sederhana yang dapat mengontrol pesawat Lunar Lander. Lunar Lander merupakan masalah klasik optimasi trajectory roket yang membutuhkan pesawat untuk mendarat dengan aman. Secara objektif tujuan dari penggunaan environment Gymnasium dalam implementasi agen cerdas adalah sebagai berikut :
- Mengimplementasikan agent reflex-based untuk mengontrol Lunar Lander.
- Membandingkan performa agen random dengan agen yang lebih baik.
- Mengevaluasi performa agen menggunakan 100 episode pengujian.

Dokumentasi Gymnasium : https://www.google.com/url?q=https%3A%2F%2Fgymnasium.farama.org%2F  


# Import Library

**numpy (np)** → digunakan untuk operasi matematika seperti menghitung rata-rata (np.average) atau jumlah (np.sum).

**gymnasium** → pustaka yang menyediakan environment simulasi. Dalam hal ini kita menggunakan LunarLander-v3, yaitu simulasi roket kecil yang harus mendarat dengan stabil.

**Enum**→ digunakan untuk membuat konstanta yang lebih mudah dibaca. Jadi, kita tidak perlu mengingat angka aksi (misalnya 0,1,2,3), tapi bisa menulis Act.LEFT atau Act.MAIN agar lebih jelas.

import numpy as np
import gymnasium as gym
from enum import Enum

# Enumerasi Aksi dan Observasi
**Act (Actions)** → daftar aksi yang bisa dilakukan roket:

LEFT = 1 → menyalakan thruster kiri (badan roket terdorong ke kanan).

RIGHT = 3 → menyalakan thruster kanan (badan roket terdorong ke kiri).

MAIN = 2 → menyalakan mesin utama (mendorong roket ke atas).

NO_OP = 0 → tidak melakukan apa-apa.

**Obs (Observations)** → urutan variabel yang diberikan oleh environment:

X → posisi horizontal.

Y → posisi vertikal (ketinggian).

VX → kecepatan horizontal.

VY → kecepatan vertikal.

ANGLE → sudut kemiringan roket.

ANGULAR_VELOCITY → kecepatan perubahan sudut.

LEFT_LEG_CONTACT → apakah kaki kiri menyentuh tanah (boolean).

RIGHT_LEG_CONTACT → apakah kaki kanan menyentuh tanah (boolean).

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

# PID Controller
**PID** = Proportional – Integral – Derivative Controller.

**Rumus:**

kp * error → bagian proporsional (respon cepat).

ki * integral → bagian integral (menghilangkan error jangka panjang).

kd * derivative → bagian turunan (menstabilkan perubahan).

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

# Inisialisasi PID


angle_pid = PID(kp=1.2, ki=0.0, kd=0.4)
vy_pid    = PID(kp=1.0, ki=0.0, kd=0.3)

# Agent Function
- Ambil semua data dari observation (posisi,kecepatan, sudut, dsb).

- Jika kaki roket sudah menyentuh tanah → hentikan semua mesin (NO_OP).

- Hitung target sudut agar roket kembali ke tengah.

  note: Kalau terlalu rendah (y < 0.3), sudut dibuat lebih hati-hati.

- Gunakan PID (angle_pid) untuk menentukan apakah perlu belok kiri (LEFT) atau kanan (RIGHT).

- Tentukan target kecepatan vertikal (target_vy):
  note :
  - Jika dekat tanah → turun pelan.
  - Jika masih jauh atau posisinya menyamping → stabilkan dulu.

- Gunakan PID (vy_pid) untuk memutuskan apakah mesin utama (MAIN) harus dinyalakan.

def rocket_agent_function(observation):
    x      = observation[Obs.X.value]
    y      = observation[Obs.Y.value]
    vx     = observation[Obs.VX.value]
    vy     = observation[Obs.VY.value]
    angle  = observation[Obs.ANGLE.value]
    angvel = observation[Obs.ANGULAR_VELOCITY.value]
    left_contact  = observation[Obs.LEFT_LEG_CONTACT.value]
    right_contact = observation[Obs.RIGHT_LEG_CONTACT.value]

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

# Jalankan 1 Episode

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

# Jalankan Banyak Episode


def run_episodes(agent_function, n=1000):
    return [run_episode_test(agent_function) for _ in range(n)]

# Evaluasi Agen
**rewards** → semua hasil reward dari 1000 episode.

**np.average(rewards)** → rata-rata kinerja agen.

**np.sum(np.array(rewards) == 100)** → menghitung berapa kali reward tepat 100 poin (dihitung sebagai sukses penuh).

**len(rewards)** → jumlah total percobaan.

rewards = run_episodes(rocket_agent_function)
print(rewards)

print(f"Average reward: {np.average(rewards)}")
print(f"Success rate: {np.sum(np.array(rewards) == 100)}/{len(rewards)}")
