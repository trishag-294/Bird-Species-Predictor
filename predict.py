"""Prediction service: validate an upload, return the top-3 species.

The model is loaded once (on first use) and reused for every prediction.

CLI:  python -m src.predict path/to/bird.jpg
"""
import argparse
from pathlib import Path

import numpy as np

from src.config import load_config
from src.metrics import top_k_indices
from src.validate import validate_image


def format_top_k(probs_row, class_names, k):
    """[{'species': str, 'confidence': float 0..1}, ...] best first."""
    idx = top_k_indices(np.asarray(probs_row)[None, :], k)[0]
    return [{"species": class_names[i], "confidence": round(float(probs_row[i]), 4)} for i in idx]


class BirdPredictor:
    def __init__(self, config_path="config.json", model_path=None):
        self.cfg = load_config(config_path)
        self.model_path = Path(model_path or Path(self.cfg["model_dir"]) / "resnet50_cub.pt")
        self._model = None  # loaded lazily, then cached

    def _load(self):
        if self._model is not None:
            return
        import torch  # imported here so validation/tests work without torch
        from src.cnn_model import build_model, eval_transform

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {self.model_path}. Run `python -m src.train_cnn` first."
            )
        ckpt = torch.load(self.model_path, map_location="cpu")
        self.class_names = ckpt["class_names"]
        model = build_model(len(self.class_names), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._torch = torch
        self._model = model
        self._transform = eval_transform(ckpt.get("image_size", self.cfg["image_size"]))

    def predict_images(self, images):
        """images: list of PIL RGB images -> list of top-k lists. Empty in, empty out."""
        if not images:
            return []
        self._load()
        batch = self._torch.stack([self._transform(img) for img in images])
        with self._torch.no_grad():
            probs = self._torch.softmax(self._model(batch), dim=1).numpy()
        return [format_top_k(p, self.class_names, self.cfg["top_k"]) for p in probs]

    def predict_upload(self, filename, data):
        """Validate raw upload bytes, then predict. Raises ValidationError on bad input."""
        img = validate_image(filename, data, self.cfg)
        return self.predict_images([img])[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    args = ap.parse_args()
    p = Path(args.image)
    for rank, r in enumerate(BirdPredictor().predict_upload(p.name, p.read_bytes()), 1):
        print(f"{rank}. {r['species']:<35} {r['confidence']:.1%}")
