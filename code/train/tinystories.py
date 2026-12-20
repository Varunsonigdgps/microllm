from __future__ import annotations

import os
from pathlib import Path

REPO_ID = "roneneldan/TinyStories"
SPLITS = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "valid": "TinyStoriesV2-GPT4-valid.txt",
    "val": "TinyStoriesV2-GPT4-valid.txt",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def hub_cache() -> Path:
    """Download folder: the user's HF_* settings if present, else data/hf_cache/hub."""
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(var):
            return Path(os.environ[var])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return repo_root() / "data" / "hf_cache" / "hub"


def download_tinystories(split: str = "train") -> Path:
    from huggingface_hub import hf_hub_download

    if split not in SPLITS:
        raise ValueError(split)
    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=SPLITS[split],
            repo_type="dataset",
            cache_dir=str(hub_cache()),
        )
    )
