from __future__ import annotations

import subprocess
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import wiener


def load_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio to mono float32 at sample_rate. Requires FFmpeg for WebM/OGG fallback."""
    path = Path(path)
    try:
        y, _ = librosa.load(path, sr=sample_rate, mono=True)
    except Exception:
        command = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1"]
        proc = subprocess.run(command, capture_output=True, check=True)
        y = np.frombuffer(proc.stdout, dtype="<f4").copy()
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError(f"Empty or invalid audio: {path}")
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak
    return y


def preprocess_audio(y: np.ndarray, sample_rate: int = 16000, duration_seconds: float = 4.0,
                     denoise: bool = False, top_db: float = 35.0) -> np.ndarray:
    """Conservative amplitude normalization, optional Wiener filtering, trim and pad/crop."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or np.max(np.abs(y)) < 1e-8:
        raise ValueError("Audio is silent or empty")
    y = y / max(float(np.max(np.abs(y))), 1e-8)
    if denoise and y.size > 5:
        y = np.nan_to_num(wiener(y)).astype(np.float32)
    y, _ = librosa.effects.trim(y, top_db=top_db)
    target = int(sample_rate * duration_seconds)
    if y.size > target:
        start = (y.size - target) // 2
        y = y[start:start + target]
    elif y.size < target:
        y = np.pad(y, (0, target - y.size))
    return y.astype(np.float32)


def log_mel_spectrogram(y: np.ndarray, sample_rate: int = 16000, n_fft: int = 1024,
                        hop_length: int = 256, n_mels: int = 128) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_fft=n_fft,
                                         hop_length=hop_length, n_mels=n_mels, power=2.0)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def audio_to_spectrogram(path: str | Path, sample_rate: int = 16000, duration_seconds: float = 4.0,
                         n_fft: int = 1024, hop_length: int = 256, n_mels: int = 128,
                         denoise: bool = False, top_db: float = 35.0) -> np.ndarray:
    y = load_audio(path, sample_rate)
    y = preprocess_audio(y, sample_rate, duration_seconds, denoise, top_db)
    return log_mel_spectrogram(y, sample_rate, n_fft, hop_length, n_mels)
