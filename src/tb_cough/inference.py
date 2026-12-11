from __future__ import annotations

import json
from pathlib import Path
import torch

from .audio import audio_to_spectrogram
from .models import build_model
import torch.nn.functional as F


def predict_audio(audio_path: str | Path, model_dir: str | Path = "models/final", device: str | None = None) -> dict:
    """Return research-model probabilities for one audio file; interpretation follows the trained labels."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    audio_cfg = json.loads((model_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
    selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(config["architecture"], config["num_classes"]).to(selected)
    weights = torch.load(model_dir / "model_weights.pth", map_location=selected, weights_only=True)
    model.load_state_dict(weights); model.eval()
    spec = audio_to_spectrogram(audio_path, **audio_cfg)
    x = torch.from_numpy(spec).float()[None, None]
    x = F.interpolate(x, size=(128, 256), mode="bilinear", align_corners=False)
    x = (x + 40.0) / 40.0
    with torch.inference_mode():
        probabilities = model(x.to(selected)).softmax(dim=1).cpu()[0].tolist()
    inverse = {int(v): k for k, v in config["label_mapping"].items()}
    return {"prediction": inverse[max(range(len(probabilities)), key=probabilities.__getitem__)],
            "probabilities": {inverse[i]: p for i, p in enumerate(probabilities)},
            "model": config["architecture"], "research_only": True}
