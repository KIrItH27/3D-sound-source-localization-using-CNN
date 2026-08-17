import os
import csv
import numpy as np
import pyroomacoustics as pra
from scipy.io import wavfile

# ================= Fixed setup (validated earlier) =================
ROOM_DIM = [6, 6, 2.5]
FS = 16000
MIC1_POS = [2.7, 1.0, 1.5]
MIC2_POS = [3.3, 1.0, 1.5]
MIC_SPACING = 0.6
MIC_MID = [3.0, 1.0, 1.5]

N_FFT = 2048
HOP = 512
SOUND_SPEED = 343
MAX_VALID_FREQ = SOUND_SPEED / (2 * MIC_SPACING)   # ~286 Hz, aliasing limit
FREQ_RES = FS / N_FFT
MAX_VALID_BIN = int(MAX_VALID_FREQ / FREQ_RES)      # ~37 bins

# ================= Stage 1 config: single room, sweep RT60 + SNR =================
ANGLES = list(range(0, 181, 15))     # 13 angles: 0,15,...,180
DISTANCES = [1.0, 2.0]               # 2 distances -> 26 grid points total

RT60_LEVELS = [0.2, 0.4, 0.6]
SNR_LEVELS = [5, 15, 25]

AUDIO_DIR = r"C:\Users\kirit\OneDrive\Documents\Semester 2\Software defined communication\initialdiagnosis"   # folder of mono 16kHz .wav speech clips
OUTPUT_DIR = "dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_source_position(angle_deg, distance):
    """26-point grid, same convention used in manual testing."""
    theta = np.radians(angle_deg)
    x = MIC_MID[0] + distance * np.cos(theta)
    y = MIC_MID[1] + distance * np.sin(theta)
    return [x, y, MIC_MID[2]]


def stft(sig, n_fft=N_FFT, hop=HOP):
    window = np.hanning(n_fft)
    n_frames = 1 + (len(sig) - n_fft) // hop
    if n_frames < 1:
        return None
    out = np.empty((n_fft // 2 + 1, n_frames), dtype=np.complex64)
    for i in range(n_frames):
        frame = sig[i * hop: i * hop + n_fft] * window
        out[:, i] = np.fft.rfft(frame)
    return out


def generate_ipd(rt60, snr_db, source_pos, audio):
    """One full simulation -> cropped, wrapped IPD map (validated approach)."""
    e_absorption, max_order = pra.inverse_sabine(rt60, ROOM_DIM)
    room = pra.ShoeBox(ROOM_DIM, fs=FS,
                        materials=pra.Material(e_absorption),
                        max_order=max_order)
    room.add_source(source_pos)
    mic_array = np.c_[MIC1_POS, MIC2_POS]
    room.add_microphone_array(mic_array)
    room.compute_rir()

    room.sources[0].add_signal(audio)
    room.simulate(snr=snr_db)

    sig_l = room.mic_array.signals[0]
    sig_r = room.mic_array.signals[1]

    Yl = stft(sig_l)
    Yr = stft(sig_r)
    if Yl is None or Yr is None:
        return None

    ipd = np.angle(Yl / Yr) * 180 / np.pi        # wrapped phase, degrees, no unwrap
    return ipd[:MAX_VALID_BIN, :].astype(np.float32)   # crop to valid band


def load_audio_clips(audio_dir):
    clips = []
    for fname in os.listdir(audio_dir):
        if fname.lower().endswith(".wav"):
            src_fs, audio = wavfile.read(os.path.join(audio_dir, fname))
            audio = audio.astype(np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)         # stereo -> mono
            if src_fs != FS:
                print(f"Skipping {fname}: sample rate {src_fs} != {FS}")
                continue
            clips.append(audio)
    return clips


def main():
    audio_clips = load_audio_clips(AUDIO_DIR)
    if not audio_clips:
        raise RuntimeError("No valid 16kHz mono .wav clips found in AUDIO_DIR")

    labels_path = os.path.join(OUTPUT_DIR, "labels.csv")
    sample_idx = 0
    total = len(ANGLES) * len(DISTANCES) * len(RT60_LEVELS) * len(SNR_LEVELS) * len(audio_clips)
    print(f"Generating up to {total} samples...")

    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "angle", "distance", "rt60", "snr"])

        for angle in ANGLES:
            for distance in DISTANCES:
                source_pos = get_source_position(angle, distance)
                for rt60 in RT60_LEVELS:
                    for snr in SNR_LEVELS:
                        for audio in audio_clips:
                            ipd_map = generate_ipd(rt60, snr, source_pos, audio)
                            if ipd_map is None:
                                continue
                            fname = f"sample_{sample_idx:06d}.npy"
                            np.save(os.path.join(OUTPUT_DIR, fname), ipd_map)
                            writer.writerow([fname, angle, distance, rt60, snr])
                            sample_idx += 1
                            if sample_idx % 100 == 0:
                                print(f"  {sample_idx}/{total}")

    print(f"Done. {sample_idx} samples saved to '{OUTPUT_DIR}/' (labels in labels.csv)")


if __name__ == "__main__":
    main()