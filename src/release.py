"""Pack the final generated videos into one file for the Colab notebook.

Run `python -m src.release`. No dataset clip and no trained judge is included.
"""
import numpy as np

import config
from src.synth import load_pairs, pair_folder

VIDEO_FILE = config.ROOT / "release" / "final_pairs.npz"


def pack_videos():
    """Save every final pair as uint8, one array (30, 2, 5, 112, 112) per kind."""
    VIDEO_FILE.parent.mkdir(exist_ok=True)
    videos = {}
    for kind in config.KINDS:
        pairs = load_pairs(kind, config.FINAL_SEEDS, pair_folder("final"))
        videos[kind] = np.round(pairs * 255).astype(np.uint8)
    np.savez_compressed(VIDEO_FILE, **videos)
    print(f"{VIDEO_FILE.name}: {VIDEO_FILE.stat().st_size / 1e6:.1f} MB")


def load_videos():
    """Load the packed pairs as 0-1 values: {kind: (30, 2, 5, 112, 112)}."""
    with np.load(VIDEO_FILE) as videos:
        return {kind: videos[kind].astype(np.float32) / 255 for kind in videos.files}


if __name__ == "__main__":
    pack_videos()
