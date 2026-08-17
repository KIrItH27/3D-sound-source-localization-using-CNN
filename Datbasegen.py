import numpy as np
import pyroomacoustics as pra
from scipy.io import wavfile
import matplotlib.pyplot as plt
from skimage.restoration import unwrap_phase

# ---------------- Config ----------------
room_dim = [6, 6, 2.5]       # x, y, z in meters
fs = 16000
rt60_target = 0.4            # seconds
snr_db = 15                  # dB

source_pos =  [4.5, 1.0, 1.5]
mic1_pos = [2.7, 1.0, 1.5]
mic2_pos = [3.3, 1.0, 1.5]

audio_path = r"C:\Users\kirit\OneDrive\Documents\Semester 2\Software defined communication\archive\train\ahw\arctic_a0003.wav"   # any mono speech/noise clip

# ---------------- Room + RIR ----------------
e_absorption, max_order = pra.inverse_sabine(rt60_target, room_dim)
room = pra.ShoeBox(room_dim, fs=fs,
                    materials=pra.Material(e_absorption),
                    max_order=max_order)

room.add_source(source_pos)

mic_array = np.c_[mic1_pos, mic2_pos]
room.add_microphone_array(mic_array)

room.compute_rir()

# ---------------- Attach audio + simulate ----------------
src_fs, audio = wavfile.read(audio_path)
audio = audio.astype(np.float32)
if audio.ndim > 1:
    audio = audio.mean(axis=1)   # stereo -> mono
if src_fs != fs:
    raise ValueError(f"Resample audio to {fs} Hz first (found {src_fs} Hz)")

room.sources[0].add_signal(audio)
room.simulate(snr=snr_db)

sig_l = room.mic_array.signals[0]  # mic1
sig_r = room.mic_array.signals[1]  # mic2

# ---------------- STFT ----------------
def stft(sig, n_fft=2048, hop=512):
    window = np.hanning(n_fft)
    n_frames = 1 + (len(sig) - n_fft) // hop
    out = np.empty((n_fft // 2 + 1, n_frames), dtype=np.complex64)
    for i in range(n_frames):
        frame = sig[i*hop : i*hop + n_fft] * window
        out[:, i] = np.fft.rfft(frame)
    return out

Yl = stft(sig_l)
Yr = stft(sig_r)

         # wrapped phase, [-pi, pi]
ipd_deg = np.angle(Yl / Yr) * 180 / np.pi 

freq_res = fs / 2048         # Hz per bin, e.g. 16000/2048 ≈ 7.8 Hz/bin
max_valid_freq = 343 / (2 * 0.6)   # ≈ 286 Hz
max_valid_bin = int(max_valid_freq / freq_res)   # ≈ 37

# Use magnitude to ignore low-energy (noise-dominated) bins/frames
mag = np.abs(Yl[:max_valid_bin, :]) * np.abs(Yr[:max_valid_bin, :])
weights = mag / mag.sum()

wrapped_ipd = np.angle(Yl[:max_valid_bin, :] / Yr[:max_valid_bin, :])
mean_ipd_deg = np.sum(wrapped_ipd * weights) * 180 / np.pi

print(f"Magnitude-weighted mean IPD: {mean_ipd_deg:.2f}°")

corr = np.correlate(sig_l, sig_r, mode='full')
lag = np.argmax(corr) - (len(sig_r) - 1)
print("Sample lag:", lag, "-> time delay (s):", lag / fs)


# ---------------- Plot ----------------
plt.figure(figsize=(8, 5))

plt.imshow(ipd_deg[:max_valid_bin, :], aspect='auto', origin='lower',
           extent=[0, ipd_deg.shape[1], 0, max_valid_freq],
           cmap='coolwarm', vmin=-180, vmax=180)

plt.colorbar(label='IPD (deg)')
plt.xlabel('Time frame')
plt.ylabel('Frequency (kHz)')
plt.title(f'IPD map | RT60={rt60_target}s SNR={snr_db}dB')
plt.tight_layout()
plt.savefig('ipd_map.png', dpi=150)
print("RIR shape mic1:", room.rir[0][0].shape)
print("IPD map shape:", ipd_deg.shape)