"""Turn the WAV clips into log-mel spectrograms.

Everything here is written from scratch on numpy: the audio is read with the
standard-library `wave` module, and the mel filterbank, the STFT and the
spectrogram are computed by hand. No audio library is needed.

Feature: 64 mel bands, 25 ms window (400 samples), 10 ms hop (160 samples) at
16 kHz, so one 1-second clip becomes a 64 x 101 image. Each clip is normalised
to zero mean and unit variance over the whole spectrogram, which makes the
model care about the pattern of the sound and not about how loud the recording
was.
"""
import glob
import os
import wave

import numpy as np

SR = 16000
WIN = 400          # 25 ms
HOP = 160          # 10 ms
N_FFT = 512
N_MELS = 64
FMIN, FMAX = 20.0, 7600.0
CLIP_LEN = 16000   # every clip is padded or cut to exactly 1 s
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini_speech_commands")


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=FMIN, fmax=FMAX):
    """Triangular mel filters, the standard Slaney-style formula."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
        if mid == lo:
            mid = lo + 1
        if hi == mid:
            hi = mid + 1
        fb[i, lo:mid] = np.linspace(0.0, 1.0, mid - lo, endpoint=False)
        fb[i, mid:hi] = np.linspace(1.0, 0.0, hi - mid, endpoint=False)
    return fb


MEL_FB = mel_filterbank()
WINDOW = np.hanning(WIN).astype(np.float32)


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1, path
        assert w.getsampwidth() == 2, path
        assert w.getframerate() == SR, path
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < CLIP_LEN:
        x = np.pad(x, (0, CLIP_LEN - len(x)))
    return x[:CLIP_LEN]


def log_mel(x):
    """x: float32 [16000] -> [64, 101] log-mel spectrogram."""
    n_frames = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * WINDOW
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = spec @ MEL_FB.T
    logmel = np.log(mel + 1e-6)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-5)
    return logmel.T.astype(np.float32)


def build(data_dir=DATA_DIR):
    files = sorted(glob.glob(os.path.join(data_dir, "*", "*.wav")))
    labels = [os.path.basename(os.path.dirname(f)) for f in files]
    speakers = [os.path.basename(f).split("_")[0] for f in files]
    X = np.zeros((len(files), N_MELS, 1 + (CLIP_LEN - WIN) // HOP), dtype=np.float32)
    for i, f in enumerate(files):
        X[i] = log_mel(read_wav(f))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    return X, np.array(labels), np.array(speakers), np.array(files)


if __name__ == "__main__":
    X, y, speakers, files = build()
    out = os.path.dirname(os.path.abspath(__file__))
    np.save(os.path.join(out, "X.npy"), X)
    np.save(os.path.join(out, "y.npy"), y)
    np.save(os.path.join(out, "speakers.npy"), speakers)
    np.save(os.path.join(out, "files.npy"), files)
    print("features", X.shape, "classes", sorted(set(y)), "speakers", len(set(speakers)))
    print("per class", {c: int((y == c).sum()) for c in sorted(set(y))})
