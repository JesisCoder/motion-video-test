"""Load the STSBench clips and neural responses.

Run `python -m src.data` once to build the cache, check it and save previews.

The clip preparation is adapted from STSBench (MIT, Copyright (c) 2025 Ethan Trepka).
See THIRD_PARTY_NOTICES.md.
"""
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import cv2
import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image

import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_dataset_file():
    """Return the dataset dictionary: clip names, responses and reliability."""
    with open(config.DATASET_FILE, "rb") as file:
        return pickle.load(file)


def load_responses(split):
    """Return responses for 'train' or 'test' as float32, shape (clips, neurons)."""
    return load_dataset_file()[f"{split}_activity"].astype(np.float32)


def prepare_frame(frame_bgr):
    """Turn one video frame (360, 640, 3) BGR into (112, 112, 3) RGB uint8."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    crop = rgb[config.CROP_TOP:config.CROP_BOTTOM, config.CROP_LEFT:config.CROP_RIGHT]
    size = (config.CLIP_SIZE, config.CLIP_SIZE)
    # Pillow's bilinear resize blurs before shrinking, as the authors' code does.
    small = Image.fromarray(crop).resize(size, Image.Resampling.BILINEAR)
    return np.asarray(small)


def read_clip(name):
    """Read one clip from disk. Returns uint8, shape (5, 112, 112, 3)."""
    path = config.CLIP_DIR / f"{name}.mp4"
    capture = cv2.VideoCapture(str(path))
    frames = []
    for _ in range(config.N_FRAMES):
        worked, frame = capture.read()
        if not worked:
            raise IOError(f"Could not read {config.N_FRAMES} frames from {path}")
        frames.append(prepare_frame(frame))
    capture.release()
    return np.stack(frames)


def cache_path(split):
    """Return where the cached clips of one split are stored."""
    return config.CACHE_DIR / f"{split}_clips_{config.CLIP_SIZE}.npy"


def build_cache(split, names):
    """Read every clip of a split and save one uint8 array (clips, 5, 112, 112, 3)."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    final_path = cache_path(split)
    partial_path = final_path.with_suffix(".partial")
    shape = (len(names), config.N_FRAMES, config.CLIP_SIZE, config.CLIP_SIZE, 3)
    clips = np.lib.format.open_memmap(partial_path, mode="w+", dtype=np.uint8, shape=shape)

    def fill_row(row):
        clips[row] = read_clip(names[row])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fill_row, range(len(names))))  # list() raises any reading error
    clips.flush()
    del clips
    partial_path.replace(final_path)  # the final name only ever holds a complete file


def load_clips(split):
    """Return cached clips, shape (clips, 5, 112, 112, 3), read from disk on demand."""
    return np.load(cache_path(split), mmap_mode="r")


def check_data():
    """Compare the loaded data with what the brief expects, and save the facts."""
    train_clips, test_clips = load_clips("train"), load_clips("test")
    train_responses, test_responses = load_responses("train"), load_responses("test")
    facts = {
        "train_clips": len(train_clips),
        "test_clips": len(test_clips),
        "neurons": train_responses.shape[1],
        "missing_train_fraction": float(np.isnan(train_responses).mean()),
        "missing_test_fraction": float(np.isnan(test_responses).mean()),
        "blank_clips": count_blank_clips(train_clips) + count_blank_clips(test_clips),
    }
    assert train_responses.shape == (config.N_TRAIN_CLIPS, config.N_NEURONS)
    assert test_responses.shape == (config.N_TEST_CLIPS, config.N_NEURONS)
    assert len(train_clips) == config.N_TRAIN_CLIPS
    assert len(test_clips) == config.N_TEST_CLIPS
    assert round(facts["missing_train_fraction"], 2) == 0.44
    assert facts["missing_test_fraction"] == 0.0
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "data_check.json").write_text(json.dumps(facts, indent=2))
    return facts


def count_blank_clips(clips):
    """Count clips in which every pixel has the same value."""
    blank = 0
    for clip in clips:
        if clip.min() == clip.max():
            blank += 1
    return blank


def save_previews():
    """Save GIFs of 6 clips and a plot of one neuron's responses across clips."""
    config.PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    clips = load_clips("train")
    rng = np.random.default_rng(config.SEED)
    for number, row in enumerate(rng.choice(len(clips), 6, replace=False)):
        path = config.PREVIEW_DIR / f"clip_{number}.gif"
        imageio.mimsave(path, list(clips[row]), duration=150, loop=0)

    neuron = int(np.argmax(load_dataset_file()["reliability"]))
    responses = load_responses("train")[:, neuron]  # (4493,)
    responses = responses[~np.isnan(responses)]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(np.sort(responses))
    axes[0].set(xlabel="Clips, sorted by response", ylabel="Response (z-score)")
    axes[1].hist(responses, bins=50)
    axes[1].set(xlabel="Response (z-score)", ylabel="Number of clips")
    figure.suptitle(f"Neuron {neuron}: {len(responses)} training clips")
    figure.tight_layout()
    figure.savefig(config.PREVIEW_DIR / "one_neuron.png", dpi=120)
    plt.close(figure)


def main():
    """Build any missing cache, then check the data and save previews."""
    dataset = load_dataset_file()
    for split in ("test", "train"):
        if not cache_path(split).exists():
            print(f"Caching {split} clips", flush=True)
            build_cache(split, list(dataset[f"{split}_stimuli"]))
    print(json.dumps(check_data(), indent=2))
    save_previews()
    print("Data check passed")


if __name__ == "__main__":
    main()
