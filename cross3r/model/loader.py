"""Reading the released weights: a folder with cross3r.safetensors and config.json (or the .safetensors file)."""
import json
from pathlib import Path

from safetensors.torch import load_file

WEIGHTS_FILE = "cross3r.safetensors"
CONFIG_FILE = "config.json"
MODEL_TYPE = "cross3r"


def resolve(path):
    """(weights file, config dict or None) of a weights folder or a .safetensors file."""
    path = Path(path)
    weights = path / WEIGHTS_FILE if path.is_dir() else path
    if not weights.is_file():
        raise FileNotFoundError(f"no Cross3R weights at {weights}")
    if weights.suffix != ".safetensors":
        raise ValueError(f"{weights}: expected a .safetensors file")
    config_path = weights.parent / CONFIG_FILE
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else None
    if config is not None and config.get("model_type") != MODEL_TYPE:
        raise ValueError(f"{config_path}: model_type {config.get('model_type')!r} is not {MODEL_TYPE!r}")
    return weights, config


def load_weights(path):
    """The state dict (float32 CPU tensors) of a weights folder or .safetensors file."""
    weights, _ = resolve(path)
    return load_file(str(weights), device="cpu")
