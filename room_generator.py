import pyroomacoustics as pra
import numpy as np
import matplotlib.pyplot as plt

# Room dimensions
room = pra.ShoeBox(
    [6, 5, 3],
    fs=16000,
    materials=pra.Material(0.3),
    max_order=10
)

# Sound source
room.add_source( [1.5, 1.0, 1.5])

# Microphone array
mic_positions = np.c_[
    [3, 2, 1.5],
    [3.1, 2, 1.5],
    [3.2, 2, 1.5],
    [3.3, 2, 1.5]
]
room.add_microphone_array(mic_positions)

room.compute_rir()

rir = room.rir[0][0]

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Room dimensions
ax.set_xlim(0,6)
ax.set_ylim(0,5)
ax.set_zlim(0,3)

# Source
source = room.sources[0].position
ax.scatter(*source, c='red', s=100, label='Source')

# Microphones
mics = room.mic_array.R
ax.scatter(mics[0], mics[1], mics[2], c='blue', s=60, label='Microphones')

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("3D Room Layout")

ax.legend()


# Plot room layout
fig, ax = room.plot()

plt.title("Room Layout")


plt.figure(figsize=(10, 8))


for i in range(4):
    plt.subplot(4, 1, i + 1)
    rir_loop = room.rir[i][0]
    time = np.arange(len(rir)) / room.fs
    plt.plot(time , rir)
    plt.title(f"Microphone {i+1}")
    plt.grid(True)

plt.tight_layout()
plt.show()