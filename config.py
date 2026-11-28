"""Load and validate config.json. Every setting has a default and an allowed range."""
import json
from pathlib import Path

DEFAULTS = {
    "data_dir": "data/CUB_200_2011",
    "model_dir": "models",
    "report_dir": "reports",
    "seed": 42,
    "image_size": 224,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "fine_tune_learning_rate": 1e-4,
    "head_epochs": 3,
    "fine_tune_epochs": 7,
    "num_workers": 2,
    "rf_n_estimators": 300,
    "rf_max_depth": None,
    "top_k": 3,
    "max_upload_mb": 5,
    "min_image_side": 64,
    "allowed_types": ["jpg", "jpeg", "png"],
}

# (min, max) inclusive for numeric settings
RANGES = {
    "image_size": (64, 512),
    "batch_size": (1, 256),
    "learning_rate": (1e-6, 1.0),
    "fine_tune_learning_rate": (1e-7, 1.0),
    "head_epochs": (0, 100),
    "fine_tune_epochs": (0, 200),
    "rf_n_estimators": (10, 2000),
    "top_k": (1, 10),
    "max_upload_mb": (1, 50),
    "min_image_side": (16, 1024),
}


class ConfigError(ValueError):
    pass


def load_config(path="config.json"):
    cfg = dict(DEFAULTS)
    p = Path(path)
    if p.exists():
        with open(p) as f:
            cfg.update(json.load(f))
    for key, (lo, hi) in RANGES.items():
        val = cfg[key]
        if not isinstance(val, (int, float)) or not lo <= val <= hi:
            raise ConfigError(f"{key}={val!r} is outside the allowed range {lo}..{hi}")
    cfg["allowed_types"] = [t.lower().lstrip(".") for t in cfg["allowed_types"]]
    return cfg
