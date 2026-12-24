"""The judge: a network trained to predict each neuron's response to a clip.

Train and evaluate with `python -m src.judge --core Simple3DConvNet5 --seed 42`.
A stopped run continues from its last finished epoch.

The readout, loss, smoothness penalty and training recipe are adapted from STSBench
(MIT, Copyright (c) 2025 Ethan Trepka), which adapted them from code released with the
THINGS ventral stream dataset (CC BY 4.0). See THIRD_PARTY_NOTICES.md.
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import config
from src.data import load_clips, load_responses

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_core(name):
    """Build one of the STSBench 3D convolutional networks by class name."""
    if str(config.STSBENCH_CODE) not in sys.path:
        sys.path.append(str(config.STSBENCH_CODE))
    from baselines import simple3d
    return getattr(simple3d, name)()


class Judge(nn.Module):
    """A 3D network plus a readout with 'where' and 'what' weights per neuron."""

    def __init__(self, core_name, n_neurons):
        super().__init__()
        self.core = make_core(core_name)
        example = torch.zeros(2, 3, config.N_FRAMES, config.JUDGE_SIZE, config.JUDGE_SIZE)
        with torch.no_grad():
            _, channels, frames, height, width = self.core.eval()(example).shape
        self.core.train()
        n_features, n_places = channels * frames, height * width
        self.norm = nn.BatchNorm2d(n_features, affine=False)
        # Shapes match the authors' code so that the starting values do too.
        self.feature_weights = nn.Parameter(torch.empty(1, n_neurons, 1, n_features))
        self.space_weights = nn.Parameter(torch.empty(n_neurons, 1, n_places, 1))
        nn.init.xavier_normal_(self.feature_weights)
        nn.init.xavier_normal_(self.space_weights)

    def forward(self, video):
        """Map video (B, 3, 5, 64, 64) to predicted responses (B, neurons)."""
        features = self.core(video)                         # (B, 32, 5, 8, 8)
        features = self.norm(features.flatten(1, 2))        # (B, 160, 8, 8)
        features = features.flatten(2)                      # (B, 160, 64)
        where = self.space_weights[:, 0, :, 0].abs()        # (N, 64)
        what = self.feature_weights[0, :, 0, :]             # (N, 160)
        pooled = torch.einsum("bfs,ns->bnf", features, where)  # (B, N, 160)
        return (pooled * what).sum(dim=2)                   # (B, N)


def prepare_video(clips):
    """Turn clips (B, 5, H, W, 3) with values 0-255 into judge input (B, 3, 5, 64, 64)."""
    video = torch.as_tensor(np.array(clips), dtype=torch.float32, device=DEVICE) / 255
    batch, frames = video.shape[:2]
    images = video.flatten(0, 1).permute(0, 3, 1, 2)        # (B*5, 3, H, W)
    size = (config.JUDGE_SIZE, config.JUDGE_SIZE)
    images = F.interpolate(images, size=size, mode="bilinear", antialias=True)
    mean = torch.tensor(config.JUDGE_MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(config.JUDGE_STD, device=DEVICE).view(1, 3, 1, 1)
    images = (images - mean) / std
    return images.unflatten(0, (batch, frames)).transpose(1, 2)


def recorded_error(predicted, actual):
    """Mean squared error in which missing responses add nothing.

    As in the authors' code, the sum is divided by all entries, missing included.
    """
    recorded = ~torch.isnan(actual)
    squared = (predicted[recorded] - actual[recorded]) ** 2
    return squared.sum() / actual.numel()


def smoothness_penalty(space_weights):
    """Penalise spatial maps (N, 1, 64, 1) whose neighbouring values differ a lot."""
    side = int(space_weights.shape[2] ** 0.5)
    maps = space_weights.reshape(-1, 1, side, side)         # (N, 1, 8, 8)
    kernel = -torch.ones(1, 1, 3, 3, device=maps.device)
    kernel[0, 0, 1, 1] = 8
    roughness = F.conv2d(maps, kernel, padding=1) ** 2
    return roughness.sum(dim=(1, 2, 3)).sqrt().sum()


def split_rows(n_clips):
    """Split training clips into sorted (train rows, validation rows)."""
    order = np.random.default_rng(config.SEED).permutation(n_clips)
    n_val = round(n_clips * config.VAL_FRACTION)
    return np.sort(order[n_val:]), np.sort(order[:n_val])


def predict(model, clips):
    """Predict responses to clips (n, 5, H, W, 3). Returns an array (n, neurons)."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(clips), config.BATCH_SIZE):
            batch = clips[start:start + config.BATCH_SIZE]
            outputs.append(model(prepare_video(batch)).cpu().numpy())
    return np.concatenate(outputs)


def correlations(predicted, actual):
    """Correlate prediction and response for each neuron, using recorded clips only."""
    values = np.full(actual.shape[1], np.nan)
    for neuron in range(actual.shape[1]):
        recorded = ~np.isnan(actual[:, neuron])
        x, y = predicted[recorded, neuron], actual[recorded, neuron]
        if x.std() > 0 and y.std() > 0:
            values[neuron] = np.corrcoef(x, y)[0, 1]
    return values


def train_epoch(model, optimizer, clips, responses, rows, seed):
    """Train on every row once, in an order fixed by the seed. Returns the mean loss."""
    model.train()
    order = np.random.default_rng(seed).permutation(rows)
    losses = []
    for start in range(0, len(order), config.BATCH_SIZE):
        batch = np.sort(order[start:start + config.BATCH_SIZE])
        actual = torch.from_numpy(responses[batch]).to(DEVICE)
        loss = recorded_error(model(prepare_video(clips[batch])), actual)
        loss = loss + config.SMOOTH_WEIGHT * smoothness_penalty(model.space_weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def train(core_name, seed, name, epochs, limit=None):
    """Train a judge, saving a checkpoint after every epoch. Returns the model."""
    torch.manual_seed(seed)
    clips, responses = load_clips("train"), load_responses("train")
    train_rows, val_rows = split_rows(len(clips))
    if limit is not None:
        train_rows, val_rows = train_rows[:limit], val_rows[:limit]
    model = Judge(core_name, responses.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.StepLR(
        optimizer, config.LR_DROP_EPOCH, config.LR_DROP_FACTOR)

    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    path = config.CHECKPOINT_DIR / f"{name}.pt"
    history = []
    if path.exists():
        saved = torch.load(path, map_location=DEVICE)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history = saved["history"]

    for epoch in range(len(history), epochs):
        loss = train_epoch(model, optimizer, clips, responses, train_rows, [seed, epoch])
        schedule.step()
        val_r = correlations(predict(model, clips[val_rows]), responses[val_rows])
        history.append({"epoch": epoch + 1, "train_loss": loss,
                        "val_r2": float(np.nanmean(val_r ** 2))})
        print(history[-1], flush=True)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "schedule": schedule.state_dict(), "history": history}
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(path)
    return model, history


def chance_level(predicted, actual, repeats=100):
    """Mean squared correlation when the test clips are shuffled."""
    rng = np.random.default_rng(config.SEED)
    scores = []
    for _ in range(repeats):
        shuffled = predicted[rng.permutation(len(predicted))]
        scores.append(np.nanmean(correlations(shuffled, actual) ** 2))
    return float(np.mean(scores))


def evaluate(model, history, core_name, seed, name):
    """Save per-neuron errors and the accuracy report to results/."""
    clips, responses = load_clips("train"), load_responses("train")
    _, val_rows = split_rows(len(clips))
    val_predicted = predict(model, clips[val_rows])
    val_error = val_predicted - responses[val_rows]
    val_r = correlations(val_predicted, responses[val_rows])
    typical_error = np.sqrt(np.nanmean(val_error ** 2, axis=0))  # (neurons,)

    predicted, actual = predict(model, load_clips("test")), load_responses("test")
    test_r = correlations(predicted, actual)
    report = {
        "core": core_name, "seed": seed, "epochs": len(history),
        "batch_size": config.BATCH_SIZE, "learning_rate": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY, "smooth_weight": config.SMOOTH_WEIGHT,
        "test_mean_r2": float(np.nanmean(test_r ** 2)),
        "test_mean_r": float(np.nanmean(test_r)),
        "chance_mean_r2": chance_level(predicted, actual),
        "neurons_without_correlation": int(np.isnan(test_r).sum()),
        "history": history,
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table = np.column_stack([np.arange(len(test_r)), typical_error, val_r, test_r])
    np.savetxt(config.RESULTS_DIR / f"{name}_neurons.csv", table, delimiter=",",
               header="neuron,typical_error,val_r,test_r", comments="",
               fmt=["%d", "%.6f", "%.6f", "%.6f"])
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    """Train and evaluate one judge from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", default="Simple3DConvNet5")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--try-small", action="store_true",
                        help="one epoch on 160 clips, to test the code; saves no results")
    args = parser.parse_args()
    if args.try_small:
        train(args.core, args.seed, "try_small", epochs=1, limit=160)
        return
    name = f"judge_{args.core}_seed{args.seed}"
    model, history = train(args.core, args.seed, name, config.EPOCHS)
    report = evaluate(model, history, args.core, args.seed, name)
    print({key: value for key, value in report.items() if key != "history"})


if __name__ == "__main__":
    main()
