"""How well does each DorsalNet layer predict the neurons? (a replication)

Run `python -m src.layers`.

`load_dorsalnet` is adapted from STSBench (MIT, Copyright (c) 2025 Ethan Trepka).
See THIRD_PARTY_NOTICES.md.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

import config
from src.data import load_clips, load_responses
from src.judge import DEVICE, chance_level, correlations, split_rows


def load_dorsalnet():
    """Load the trained DorsalNet, frozen and in eval mode."""
    if str(config.STSBENCH_CODE) not in sys.path:
        sys.path.append(str(config.STSBENCH_CODE))
    from baselines.dorsalnet.dorsal_net import DorsalNet, extract_subnet_dict
    net = DorsalNet(False, 32)
    weights = torch.load(config.DORSALNET_WEIGHTS, map_location="cpu")
    net.load_state_dict(extract_subnet_dict(weights))
    for parameter in net.parameters():
        parameter.requires_grad = False
    return net.eval().to(DEVICE)


def layer_outputs(net, video, last_layer="res2"):
    """Run video (B, 3, 5, 112, 112), values 0-1. Returns {layer: (B, C, 5, 28, 28)}."""
    x = (video - config.DORSALNET_MEAN) / config.DORSALNET_STD
    outputs = {}
    for layer in config.LAYERS:
        x = getattr(net, layer)(x)
        outputs[layer] = x
        if layer == last_layer:
            break
    return outputs


def extract_features(net, clips):
    """Time-average each layer and pool to 7 x 7. Returns {layer: (clips, C*49)}."""
    collected = {layer: [] for layer in config.LAYERS}
    with torch.no_grad():
        for start in range(0, len(clips), config.BATCH_SIZE):
            batch = np.asarray(clips[start:start + config.BATCH_SIZE])
            video = torch.from_numpy(batch).to(DEVICE).permute(0, 4, 1, 2, 3) / 255
            for layer, output in layer_outputs(net, video).items():
                pooled = F.adaptive_avg_pool2d(output.mean(dim=2), config.POOL_SIZE)
                collected[layer].append(pooled.flatten(1).cpu().numpy())
    return {layer: np.concatenate(parts) for layer, parts in collected.items()}


def session_groups(responses):
    """Group neurons that share the same missing clips. Returns lists of columns."""
    _, group = np.unique(np.isnan(responses), axis=1, return_inverse=True)
    group = group.ravel()
    return [np.flatnonzero(group == number) for number in range(group.max() + 1)]


def fit_group(x_train, y_train, x_val, y_val, x_test):
    """Ridge regression for one session. Each neuron gets its best validation penalty.

    x: (clips, features), y: (clips, neurons). Returns (test clips, neurons).
    """
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    x_train, x_val, x_test = [(x - mean) / std for x in (x_train, x_val, x_test)]
    y_mean = y_train.mean(axis=0)
    # One eigendecomposition lets us try every penalty cheaply.
    values, vectors = np.linalg.eigh(x_train.T @ x_train)
    rotated = vectors.T @ (x_train.T @ (y_train - y_mean))
    val_rotated, test_rotated = x_val @ vectors, x_test @ vectors
    best_error = np.full(y_train.shape[1], np.inf)
    best_prediction = np.zeros((len(x_test), y_train.shape[1]))
    for penalty in config.RIDGE_PENALTIES:
        weights = rotated / (values[:, None] + penalty)
        error = ((val_rotated @ weights + y_mean - y_val) ** 2).mean(axis=0)
        better = error < best_error
        best_error[better] = error[better]
        best_prediction[:, better] = (test_rotated @ weights + y_mean)[:, better]
    return best_prediction


def predict_test(train_features, test_features, responses):
    """Fit every session and return predicted test responses (40, neurons)."""
    train_rows, val_rows = split_rows(len(responses))
    x, x_test = train_features.astype(np.float64), test_features.astype(np.float64)
    predicted = np.zeros((len(x_test), responses.shape[1]))
    for neurons in session_groups(responses):
        shown = ~np.isnan(responses[:, neurons[0]])
        train_here = train_rows[shown[train_rows]]
        val_here = val_rows[shown[val_rows]]
        predicted[:, neurons] = fit_group(
            x[train_here], responses[np.ix_(train_here, neurons)],
            x[val_here], responses[np.ix_(val_here, neurons)], x_test)
    return predicted


def main():
    """Score all four layers and check them against the brief."""
    net = load_dorsalnet()
    responses, actual = load_responses("train"), load_responses("test")
    train_features = extract_features(net, load_clips("train"))
    test_features = extract_features(net, load_clips("test"))
    report = {"parameters": sum(p.numel() for p in net.parameters()),
              "penalties": config.RIDGE_PENALTIES, "test_mean_r2": {}, "chance_mean_r2": {}}
    for layer in config.LAYERS:
        predicted = predict_test(train_features[layer], test_features[layer], responses)
        r = correlations(predicted, actual)
        report["test_mean_r2"][layer] = float(np.nanmean(r ** 2))
        report["chance_mean_r2"][layer] = chance_level(predicted, actual, repeats=20)
        print(layer, report["test_mean_r2"][layer], flush=True)
    (config.RESULTS_DIR / "layers.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    scores = report["test_mean_r2"]
    assert report["parameters"] == 55296, "unexpected DorsalNet size"
    assert max(scores, key=scores.get) == "res0", "res0 is not the best layer"


if __name__ == "__main__":
    main()
