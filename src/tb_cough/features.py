"""Optional HOG + StandardScaler + PCA feature pipeline; fit only on training rows."""
from pathlib import Path
import joblib
import numpy as np
from skimage.feature import hog
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .audio import audio_to_spectrogram


def hog_from_spectrogram(spec: np.ndarray) -> np.ndarray:
    image = resize(spec, (128, 256), anti_aliasing=True, preserve_range=True)
    return hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def extract_hog(audio_paths, **audio_config) -> np.ndarray:
    return np.stack([hog_from_spectrogram(audio_to_spectrogram(p, **audio_config)) for p in audio_paths])


class HOGScalerPCA:
    def __init__(self, n_components: int = 20):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = None

    def fit(self, x_train: np.ndarray):
        scaled = self.scaler.fit_transform(x_train)
        n = min(self.n_components, scaled.shape[0], scaled.shape[1])
        self.pca = PCA(n_components=n, random_state=0).fit(scaled)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.pca is None: raise RuntimeError("Fit the scaler/PCA on training data first.")
        return self.pca.transform(self.scaler.transform(x)).astype(np.float32)

    def save(self, path: str | Path):
        if self.pca is None: raise RuntimeError("Cannot save before fit.")
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path): return joblib.load(path)
