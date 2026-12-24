"""Control videos: moving dots (easy to tell apart) and unrelated noise (the baseline)."""
import numpy as np
import torch

import config
from src.synth import force_brightness_and_contrast

CONTROLS = ("opposite_dots", "noise")


def dots_video(rows, columns, shades, step):
    """Draw square dots that move `step` pixels sideways per frame. Returns (5, 112, 112)."""
    size = config.CLIP_SIZE
    video = np.full((config.N_FRAMES, size, size), config.BRIGHTNESS, dtype=np.float32)
    for frame in range(config.N_FRAMES):
        for row, column, shade in zip(rows, columns, shades):
            for down in range(config.DOT_SIZE):
                for across in range(config.DOT_SIZE):
                    x = (column + across + step * frame) % size  # dots wrap around
                    video[frame, row + down, x] = shade
    return video


def opposite_dots_pair(seed):
    """Same black and white dots, moving left in one video and right in the other."""
    rng = np.random.default_rng([seed, 1])
    cell = config.DOT_SIZE + 1  # one dot per grid cell, so dots never overlap
    per_side = config.CLIP_SIZE // cell
    chosen = rng.choice(per_side ** 2, config.N_DOTS, replace=False)
    rows, columns = (chosen // per_side) * cell, (chosen % per_side) * cell
    shades = rng.permutation(np.arange(config.N_DOTS) % 2)  # half black, half white
    return np.stack([dots_video(rows, columns, shades, -config.DOT_STEP),
                     dots_video(rows, columns, shades, config.DOT_STEP)])


def noise_pair(seed):
    """Two unrelated noise videos."""
    rng = np.random.default_rng([seed, 2])
    shape = (2, config.N_FRAMES, config.CLIP_SIZE, config.CLIP_SIZE)
    return rng.standard_normal(shape).astype(np.float32)


def make_controls(kind, seeds):
    """Make control pairs with the designed pairs' brightness and contrast.

    Returns (pairs, 2, 5, 112, 112), values 0-1, rounded to 8-bit steps like the others.
    """
    make = {"opposite_dots": opposite_dots_pair, "noise": noise_pair}[kind]
    pairs = torch.from_numpy(np.stack([make(seed) for seed in seeds]))
    videos = force_brightness_and_contrast(pairs.flatten(0, 1))
    videos = videos.unflatten(0, (len(seeds), 2)).numpy()
    return np.round(videos * 255).astype(np.uint8).astype(np.float32) / 255
