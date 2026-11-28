import json
import sys
import time
import librosa
import numpy as np
import sounddevice as sd
import torch
from scipy.io import loadmat
from sklearn.neighbors import KNeighborsClassifier

CNN_MODEL_PATH = "wake_word_data/models/base.pt"
KNN_MODEL_PATH = "wake_word_data/models/knn_model.mat"
STATS_PATH = "processed_features/stats_of_data.json"
Fs = 16000
N = 16000
WAKE_CLASS = 2 # 0: silence, 1: unknown, 2: marvin
THRESHOLD = 0.70
SILENCE_LEVEL = 0.01
MFCC_N_COEFFS = 20
NUM_FFT = 512

def get_mfcc(audio):
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    return librosa.feature.mfcc(
        y=audio, sr=Fs,
        n_mfcc=MFCC_N_COEFFS,
        n_fft=NUM_FFT,
        win_length=round(0.03 * Fs),
        hop_length=round(0.01 * Fs))


def get_log_mel(audio, mean, std):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=Fs, n_fft=NUM_FFT, hop_length=round(0.01 * Fs), n_mels=MFCC_N_COEFFS, fmax=Fs // 2
    )
    log_mel = np.log(mel + 1e-6).astype(np.float32)
    return (log_mel - mean) / std

def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "cnn"
    if mode not in ("cnn", "knn"):
        print("Usage: python realtime.py [cnn|knn]")
        return
    if mode == "knn":
        knn_data = loadmat(KNN_MODEL_PATH)
        k = int(knn_data["k"].ravel()[0])
        mdl = KNeighborsClassifier(n_neighbors=k)
        mdl.fit(knn_data["x_training_norm"], knn_data["y_training"].ravel())
        mu, sigma = knn_data["mu"].ravel(), knn_data["sigma"].ravel()
    else:
        with open(STATS_PATH) as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]
        model = torch.jit.load(CNN_MODEL_PATH, map_location="cpu")
        model.eval()

    buffer = np.zeros(N, dtype=np.float32)
    step = int(Fs * 0.25)
    last_hit = 0.0

    print(f"Detecting with mode: {mode}\nNow Listening... press Ctrl+C to stop.")
    try:
        with sd.InputStream(samplerate=Fs, channels=1, dtype="float32") as stream:
            while True:
                chunk, _ = stream.read(step)
                buffer = np.roll(buffer, -step)
                buffer[-step:] = chunk[:, 0]

                if np.max(np.abs(buffer)) < SILENCE_LEVEL:
                    continue
                if time.time() - last_hit < 1.0:
                    continue

                if mode == "knn":
                    coeffs = get_mfcc(buffer).T
                    summary = np.hstack([np.mean(coeffs, axis=0), np.std(coeffs, axis=0, ddof=1)])
                    scaled = ((summary - mu) / (sigma + 1e-8))[np.newaxis, :]
                    wake_prob = float(mdl.predict_proba(scaled)[0, 1])
                    status = f"other: {(1.0 - wake_prob) * 100:4.1f}% | marvin: {wake_prob * 100:4.1f}%"
                else:
                    feat = get_log_mel(buffer, mean, std)
                    x = torch.tensor(feat[np.newaxis, np.newaxis, :, :], dtype=torch.float32)
                    with torch.no_grad():
                        probs = torch.softmax(model(x), dim=1)[0].numpy()
                        wake_prob = probs[WAKE_CLASS]
                        status = f"silence: {probs[0] * 100:4.1f}% | other: {probs[1] * 100:4.1f}% | marvin: {wake_prob * 100:4.1f}%"

                if wake_prob >= THRESHOLD:
                    print(f"\nDetected 'marvin' ({wake_prob * 100:4.1f}%)")
                    last_hit = time.time()
                else:
                    print(status, end="\r")
    except KeyboardInterrupt:
        print("\nStopped.")

if __name__ == "__main__":
    main()
