"""Make pairs of videos that differ inside one DorsalNet layer (PLAN.md, section 4).

Debug pairs: `python -m src.synth --debug`. Final pairs: `python -m src.synth`.
Two recipes: 'centre' uses the layer's central position, 'whole' averages all positions.
"""
import argparse
import json

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

import config
from src.data import load_clips
from src.judge import DEVICE
from src.layers import layer_outputs, load_dorsalnet

TARGETS = ("res0", "res2")
GROUP_SIZE = 5
CROP = slice(24, 88)   # the central position only sees pixels inside this square
CROP_CENTRE = 8        # position 14 of 28 in the full layer is 8 of 16 in the crop


def load_grey_dorsalnet():
    """Load DorsalNet so that it takes one grey channel instead of three equal ones.

    Adding the first layer's weights over colour gives the same output with less work.
    """
    net = load_dorsalnet()
    weight = net.s1.conv1.weight                            # (64, 3, 5, 7, 7)
    net.s1.conv1.weight = torch.nn.Parameter(
        weight.sum(dim=1, keepdim=True), requires_grad=False)
    net.s1.conv1.in_channels = 1
    return net


def layer_numbers(net, grey, recipe, last_layer="res2"):
    """Summarise each layer for grey videos (B, 5, 112, 112), values 0-1.

    centre: central position, every channel and frame -> {layer: (B, 160)}
    whole: every channel averaged over space and time -> {layer: (B, 32)}
    """
    if recipe == "centre":
        outputs = layer_outputs(net, grey[:, None, :, CROP, CROP], last_layer)
        return {layer: output[..., CROP_CENTRE, CROP_CENTRE].flatten(1)
                for layer, output in outputs.items()}
    outputs = layer_outputs(net, grey[:, None], last_layer)
    return {layer: output.mean(dim=(2, 3, 4)) for layer, output in outputs.items()}


def natural_grey_clips():
    """Pick 300 training clips and return them in grey, 0-1, shape (300, 5, 112, 112)."""
    clips = load_clips("train")
    rows = np.random.default_rng(config.SEED).choice(len(clips), config.N_NATURAL, replace=False)
    grey = clips[np.sort(rows)] @ np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255
    return torch.from_numpy(grey.astype(np.float32)).to(DEVICE)


def second_component(values):
    """Return the second principal component of values (clips, D), with a fixed sign."""
    _, _, components = np.linalg.svd(values - values.mean(axis=0), full_matrices=False)
    direction = components[1]
    return direction * np.sign(direction[np.abs(direction).argmax()])


def measure_natural_clips(net, recipe):
    """For each target layer: spread of every number, and the design direction."""
    grey = natural_grey_clips()
    parts = []
    with torch.no_grad():
        for start in range(0, len(grey), config.BATCH_SIZE):
            parts.append(layer_numbers(net, grey[start:start + config.BATCH_SIZE], recipe))
    space = {}
    for layer in TARGETS:
        values = torch.cat([part[layer] for part in parts]).cpu().numpy()  # (300, D)
        std = values.std(axis=0)
        scaled = (values - values.mean(axis=0)) / std
        direction = second_component(scaled)
        space[layer] = {"std": std, "direction": direction,
                        "component_std": (scaled @ direction).std()}
    return space


def force_brightness_and_contrast(videos):
    """Give each video (B, 5, H, W) the same mean and contrast, with pixels in 0-1."""
    for _ in range(20):  # clipping shifts the mean slightly, so repeat until it settles
        mean = videos.mean(dim=(1, 2, 3), keepdim=True)
        std = videos.std(dim=(1, 2, 3), keepdim=True)
        videos = (videos - mean) / std * config.CONTRAST + config.BRIGHTNESS
        videos = videos.clamp(0, 1)
        mean_error = (videos.mean(dim=(1, 2, 3)) - config.BRIGHTNESS).abs().max()
        contrast_error = (videos.std(dim=(1, 2, 3)) - config.CONTRAST).abs().max()
        if max(mean_error, contrast_error) < 1e-5:
            break
    return videos


def smooth(videos):
    """Blur each frame of (B, 5, H, W) with a Gaussian of sigma 1.7 pixels."""
    offsets = torch.arange(-6, 7, dtype=torch.float32, device=videos.device)
    kernel = torch.exp(-offsets ** 2 / (2 * config.SMOOTH_SIGMA ** 2))
    kernel = kernel / kernel.sum()
    images = videos.flatten(0, 1).unsqueeze(1)              # (B*5, 1, H, W)
    images = F.pad(images, (6, 6, 6, 6), mode="reflect")
    images = F.conv2d(images, kernel.view(1, 1, 1, -1))
    images = F.conv2d(images, kernel.view(1, 1, -1, 1))
    return images.view_as(videos)


def circular_mask(size=config.CLIP_SIZE):
    """Return a (H, W) mask: 1 inside, fading to 0 at a radius of 54 pixels."""
    offsets = torch.arange(size, device=DEVICE) - (size - 1) / 2
    radius = torch.sqrt(offsets[:, None] ** 2 + offsets[None, :] ** 2)
    fade = ((config.MASK_RADIUS - radius) / config.MASK_EDGE).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(torch.pi * fade)


def render(raw, recipe):
    """Turn the raw pixels being optimised into finished videos (B, 5, 112, 112)."""
    if recipe == "centre":
        blurred = smooth(raw)
        raw = (blurred - blurred.mean(dim=(1, 2, 3), keepdim=True)) * circular_mask()
    return force_brightness_and_contrast(raw)


def starting_pair(seed):
    """Return two almost identical noise videos, shape (2, 5, 112, 112)."""
    rng = np.random.default_rng(seed)
    shape = (config.N_FRAMES, config.CLIP_SIZE, config.CLIP_SIZE)
    first = config.BRIGHTNESS + config.CONTRAST * rng.standard_normal(shape)
    second = first + config.START_DIFFERENCE * rng.standard_normal(shape)
    return np.stack([first, second]).astype(np.float32)


def split_kind(kind):
    """Split a name such as 'centre_res0_random' into (recipe, layer, is_random)."""
    parts = kind.split("_")
    return parts[0], parts[1], len(parts) == 3


def pair_direction(kind, seed, space):
    """Return the unit direction that one pair is pushed along."""
    _, layer, is_random = split_kind(kind)
    if not is_random:
        return space[layer]["direction"]
    rng = np.random.default_rng([seed, TARGETS.index(layer), 999])
    direction = rng.standard_normal(len(space[layer]["direction"]))
    return direction / np.linalg.norm(direction)


def make_pairs(net, kind, seeds, space, updates):
    """Optimise the pixels of several pairs. Returns (pairs, 2, 5, 112, 112), 0-1."""
    recipe, layer, _ = split_kind(kind)
    std = torch.tensor(space[layer]["std"], device=DEVICE)
    directions = np.stack([pair_direction(kind, seed, space) for seed in seeds])
    directions = torch.tensor(directions, dtype=torch.float32, device=DEVICE)  # (P, D)
    raw = torch.from_numpy(np.concatenate([starting_pair(seed) for seed in seeds]))
    raw = raw.to(DEVICE).requires_grad_()                    # (2P, 5, 112, 112)
    optimizer = torch.optim.Adam([raw], lr=config.PIXEL_LEARNING_RATE[recipe])
    shifts = np.random.default_rng(config.SEED).integers(
        -config.MAX_SHIFT, config.MAX_SHIFT + 1, size=(updates, 2))
    for update in range(updates):
        videos = render(raw, recipe)
        if recipe == "centre":  # both videos of a pair always get the same shift
            videos = torch.roll(videos, tuple(shifts[update].tolist()), dims=(2, 3))
        numbers = layer_numbers(net, videos, recipe, layer)[layer] / std  # (2P, D)
        gap = numbers[0::2] - numbers[1::2]                  # (P, D)
        loss = -(gap * directions).sum()  # pairs do not affect each other's gradients
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if recipe == "whole":
            with torch.no_grad():
                raw.copy_(force_brightness_and_contrast(raw))
    with torch.no_grad():
        return render(raw, recipe).unflatten(0, (len(seeds), 2)).cpu().numpy()


def separation(net, pairs, recipe, space):
    """Measure how far apart the pairs are in each layer, in natural-clip stds.

    'all_numbers' is the root mean square gap over all the layer's numbers.
    'component' is the gap along the design direction of that layer.
    Returns {measure: {layer: (pairs,)}}.
    """
    videos = torch.from_numpy(pairs).flatten(0, 1).to(DEVICE)
    with torch.no_grad():
        numbers = layer_numbers(net, videos, recipe)
    result = {"all_numbers": {}, "component": {}}
    for layer in TARGETS:
        values = numbers[layer].cpu().numpy() / space[layer]["std"]
        gap = values[0::2] - values[1::2]                    # (pairs, D)
        along = gap @ space[layer]["direction"] / space[layer]["component_std"]
        result["all_numbers"][layer] = np.sqrt((gap ** 2).mean(axis=1))
        result["component"][layer] = np.abs(along)
    return result


def targeting_problems(separations):
    """List where a centre-recipe designed kind is not larger in its own layer."""
    problems = []
    for target, other in (("res0", "res2"), ("res2", "res0")):
        for measure, by_layer in separations[f"centre_{target}"].items():
            own, elsewhere = np.mean(by_layer[target]), np.mean(by_layer[other])
            if own <= elsewhere:
                problems.append(f"{target}, {measure}: {own:.2f} vs {elsewhere:.2f}")
    return problems


def pair_folder(label):
    """Return the folder that holds the 'debug' or 'final' pairs."""
    return config.DATA_DIR / f"pairs_{label}"


def make_kind(net, kind, seeds, space, updates, folder):
    """Make every pair of one kind. Finished groups are kept, so runs can continue."""
    for start in range(0, len(seeds), GROUP_SIZE):
        group = seeds[start:start + GROUP_SIZE]
        path = folder / f"{kind}_{group[0]}.npy"
        if not path.exists():
            pairs = make_pairs(net, kind, group, space, updates)
            np.save(path, np.round(pairs * 255).astype(np.uint8))
            print("made", path.name, flush=True)


def load_pairs(kind, seeds, folder):
    """Load the pairs of one kind as 0-1 values, shape (pairs, 2, 5, 112, 112)."""
    starts = range(0, len(seeds), GROUP_SIZE)
    parts = [np.load(folder / f"{kind}_{seeds[start]}.npy") for start in starts]
    return np.concatenate(parts).astype(np.float32) / 255


def save_gif(path, pair):
    """Save one pair (2, 5, 112, 112), values 0-1, side by side as an enlarged GIF."""
    frames = np.round(pair * 255).astype(np.uint8)
    gap = np.full((config.N_FRAMES, config.CLIP_SIZE, 6), 255, dtype=np.uint8)
    strip = np.concatenate([frames[0], gap, frames[1]], axis=2)
    imageio.mimsave(path, list(strip.repeat(2, axis=1).repeat(2, axis=2)), duration=150, loop=0)


def main():
    """Make the chosen kinds, then measure them inside DorsalNet and run the check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--only", nargs="+", choices=config.KINDS,
                        help="just make these kinds, so that kinds can run side by side")
    parser.add_argument("--updates", type=int, default=config.UPDATES)
    args = parser.parse_args()
    seeds = config.DEBUG_SEEDS if args.debug else config.FINAL_SEEDS
    label = "debug" if args.debug else "final"
    folder = pair_folder(label)
    folder.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)

    net = load_grey_dorsalnet()
    spaces = {recipe: measure_natural_clips(net, recipe) for recipe in ("centre", "whole")}
    for kind in args.only or config.KINDS:
        make_kind(net, kind, seeds, spaces[split_kind(kind)[0]], args.updates, folder)
    if args.only:
        return

    report = {"seeds": seeds, "updates": args.updates, "separation": {}, "video_checks": {}}
    for kind in config.KINDS:
        recipe = split_kind(kind)[0]
        pairs = load_pairs(kind, seeds, folder)
        scores = separation(net, pairs, recipe, spaces[recipe])
        report["separation"][kind] = {
            measure: {layer: values.tolist() for layer, values in by_layer.items()}
            for measure, by_layer in scores.items()}
        brightness, contrast = pairs.mean((2, 3, 4)), pairs.std((2, 3, 4))
        report["video_checks"][kind] = {
            "brightness_range": [float(brightness.min()), float(brightness.max())],
            "contrast_range": [float(contrast.min()), float(contrast.max())]}
        for measure, by_layer in scores.items():
            print(kind, measure, {k: round(float(v.mean()), 2) for k, v in by_layer.items()})
        if not args.debug:
            save_gif(config.FIGURES_DIR / f"pair_{kind}.gif", pairs[0])
    problems = targeting_problems(report["separation"])
    report["targeting_passed"] = not problems
    report["targeting_problems"] = problems
    (config.RESULTS_DIR / f"synth_{label}.json").write_text(json.dumps(report, indent=2))
    if problems:
        raise SystemExit(f"Targeting check FAILED: {problems}")
    print("Targeting check passed")


if __name__ == "__main__":
    main()
