from __future__ import annotations

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

from .audio import audio_to_spectrogram


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"audio_path", "label"} - set(df.columns)
    if missing: raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    df = df.dropna(subset=["audio_path", "label"]).copy()
    df["audio_path"] = df["audio_path"].map(str)
    df["label"] = df["label"].map(str)
    return df


class CoughDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, labels: dict[str, int], audio_cfg: dict):
        self.frame, self.labels, self.cfg = frame.reset_index(drop=True), labels, audio_cfg
        self.root = Path.cwd()
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(row.audio_path)
        if not path.is_absolute(): path = self.root / path
        spec = audio_to_spectrogram(path, **self.cfg)
        x = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)
        x = F.interpolate(x, size=(128, 256), mode="bilinear", align_corners=False).squeeze(0)
        x = (x + 40.0) / 40.0
        return x, torch.tensor(self.labels[str(row.label)], dtype=torch.long)
