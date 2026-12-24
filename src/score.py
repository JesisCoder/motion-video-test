"""Score every pair with the judges and run the planned tests (PLAN.md, sections 5 to 8).

Run `python -m src.score`. The video pair is the unit in every test, never the neuron.
"""
import json
import pickle
import subprocess

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import config
from src.controls import CONTROLS, make_controls
from src.data import load_clips
from src.judge import DEVICE, Judge, predict, prepare_video, split_rows
from src.synth import load_pairs, pair_folder

ALL_KINDS = config.KINDS + CONTROLS
MAIN = ("centre_res2", "centre_res0")  # the main test is the first minus the second


# ---------- scores ----------

def grey_to_clips(videos):
    """Turn grey videos (B, 5, H, W), 0-1, into three equal channels, 0-255."""
    return np.repeat(videos[..., None], 3, axis=-1) * 255


def scaled_gaps(model, typical_error, pairs):
    """Predicted response gap over typical error. Returns (pairs, neurons)."""
    first = predict(model, grey_to_clips(pairs[:, 0]))
    second = predict(model, grey_to_clips(pairs[:, 1]))
    return (first - second) / typical_error


def separation_score(gaps):
    """Root mean square over neurons: (pairs, neurons) -> (pairs,)."""
    return np.sqrt((gaps ** 2).mean(axis=1))


def pixel_difference(pairs):
    """Root mean square pixel gap of each pair."""
    return np.sqrt(((pairs[:, 0] - pairs[:, 1]) ** 2).mean(axis=(1, 2, 3)))


def motion_difference(pairs):
    """Root mean square gap in frame-to-frame change of each pair."""
    return pixel_difference(np.diff(pairs, axis=2))


# ---------- statistics ----------

def sign_flip_test(differences, flips=100_000):
    """Two-sided paired sign-flip test on the mean difference. Returns the p-value."""
    rng = np.random.default_rng(config.SEED)
    signs = rng.choice([-1.0, 1.0], size=(flips, len(differences)))
    flipped = np.abs(signs @ differences) / len(differences)
    as_large = flipped >= abs(differences.mean()) - 1e-12
    return float((as_large.sum() + 1) / (flips + 1))


def bootstrap_interval(differences, level, repeats=10_000):
    """Bootstrap interval for the mean difference, resampling pairs."""
    rng = np.random.default_rng(config.SEED)
    rows = rng.integers(0, len(differences), size=(repeats, len(differences)))
    means = differences[rows].mean(axis=1)
    tail = (1 - level) / 2
    return [float(value) for value in np.quantile(means, [tail, 1 - tail])]


def compare(first, second):
    """Paired comparison of two sets of scores: first minus second."""
    differences = np.asarray(first) - np.asarray(second)
    return {"mean_difference": float(differences.mean()), "second_mean": float(np.mean(second)),
            "interval_95": bootstrap_interval(differences, 0.95),
            "interval_90": bootstrap_interval(differences, 0.90),
            "p_value": sign_flip_test(differences), "pairs": len(differences)}


def holm(p_values):
    """Holm's correction. Takes and returns {name: p}."""
    corrected, largest = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        largest = max(largest, min(1.0, p_values[name] * (len(p_values) - rank)))
        corrected[name] = largest
    return corrected


# ---------- judges ----------

def load_judge(name):
    """Load a trained judge. Returns (model, neuron table, accuracy report)."""
    report = json.loads((config.RESULTS_DIR / f"{name}.json").read_text())
    neurons = pd.read_csv(config.RESULTS_DIR / f"{name}_neurons.csv")
    model = Judge(report["core"], len(neurons)).to(DEVICE)
    saved = torch.load(config.CHECKPOINT_DIR / f"{name}.pt", map_location=DEVICE)
    model.load_state_dict(saved["model"])
    return model.eval(), neurons, report


def check_gates(name, report, scores):
    """Apply both acceptance gates of the plan to one judge."""
    dots, noise = scores["opposite_dots"].mean(), scores["noise"].mean()
    minimum = config.JUDGE_GATES[name]
    return {"test_mean_r2": report["test_mean_r2"], "minimum_r2": minimum,
            "dots_mean": float(dots), "noise_mean": float(noise),
            "dots_over_noise": float(dots / noise),
            "accepted": bool(report["test_mean_r2"] > minimum and dots >= 3 * noise)}


def score_judge(name, pairs):
    """Score all kinds with one judge. Returns (gates, {kind: (pairs, neurons)}, neurons)."""
    model, neurons, report = load_judge(name)
    error = neurons["typical_error"].to_numpy()
    gaps = {kind: scaled_gaps(model, error, pairs[kind]) for kind in ALL_KINDS}
    scores = {kind: separation_score(values) for kind, values in gaps.items()}
    return check_gates(name, report, scores), gaps, neurons


def monkey_of_each_neuron():
    """Return 'A' or 'T' for each response column."""
    with open(config.NEURON_TABLE_FILE, "rb") as file:
        return pickle.load(file)["monkey_id"].to_numpy()


# ---------- unfamiliarity (check G) ----------

def judge_features(model, clips):
    """The judge's normalised features for clips: (n, 160 * 8 * 8)."""
    parts = []
    with torch.no_grad():
        for start in range(0, len(clips), config.BATCH_SIZE):
            video = prepare_video(clips[start:start + config.BATCH_SIZE])
            features = model.norm(model.core(video).flatten(1, 2))
            parts.append(features.flatten(1).cpu())
    return torch.cat(parts)


def nearest_distance(features, library):
    """Root mean square distance from each row to its nearest row in the library."""
    distances = torch.cdist(features, library).min(dim=1).values
    return (distances / library.shape[1] ** 0.5).numpy()


def unfamiliarity(model, pairs, scores):
    """Distance from every video to its nearest training clip, by kind."""
    train_rows, _ = split_rows(config.N_TRAIN_CLIPS)
    library = judge_features(model, load_clips("train")[train_rows])
    test_clips = nearest_distance(judge_features(model, load_clips("test")), library)
    result = {"natural_test_clips_mean": float(test_clips.mean()),
              "natural_test_clips_max": float(test_clips.max()), "kinds": {}}
    for kind in ALL_KINDS:
        videos = grey_to_clips(pairs[kind].reshape(-1, *pairs[kind].shape[2:]))
        distance = nearest_distance(judge_features(model, videos), library)
        distance = distance.reshape(-1, 2).mean(axis=1)      # one value per pair
        rank = spearmanr(distance, scores[kind])
        result["kinds"][kind] = {"mean": float(distance.mean()), "per_pair": distance.tolist(),
                                 "rank_correlation_with_score": float(rank.statistic)}
    return result


# ---------- the planned analysis ----------

def main_tests(scores, gates):
    """The main test, the 'practically equal' limit and the four secondary tests."""
    main = compare(scores[MAIN[0]], scores[MAIN[1]])
    limit = 0.1 * (gates["dots_mean"] - gates["noise_mean"])
    low, high = main["interval_90"]
    main["equality_limit"] = limit
    main["practically_equal"] = bool(-limit < low and high < limit)
    whole_difference = scores["whole_res2"] - scores["whole_res0"]
    secondary = {
        "whole_recipe_res2_minus_res0": compare(scores["whole_res2"], scores["whole_res0"]),
        "recipe_effect": compare(scores[MAIN[0]] - scores[MAIN[1]], whole_difference),
        "centre_res0_minus_random": compare(scores["centre_res0"], scores["centre_res0_random"]),
        "centre_res2_minus_random": compare(scores["centre_res2"], scores["centre_res2_random"]),
    }
    corrected = holm({name: test["p_value"] for name, test in secondary.items()})
    for name, value in corrected.items():
        secondary[name]["p_holm"] = value
    return main, secondary


def supports(check, main):
    """True if a check has the main test's sign and a 95% interval that excludes zero."""
    low, high = check["interval_95"]
    same_sign = check["mean_difference"] * main["mean_difference"] > 0
    return bool(same_sign and (low > 0 or high < 0))


def require_committed_plan():
    """Refuse to score unless PLAN.md is committed and unchanged since."""
    log = subprocess.run(["git", "log", "--format=%h %cI", "--", "PLAN.md"],
                         capture_output=True, text=True, cwd=config.ROOT, check=True).stdout
    changed = subprocess.run(["git", "status", "--porcelain", "PLAN.md"],
                             capture_output=True, text=True, cwd=config.ROOT, check=True).stdout
    assert log and not changed, "Commit PLAN.md before scoring"
    return log.strip().splitlines()[-1]


def main():
    """Score all pairs with all judges, then run the tests and checks."""
    plan = require_committed_plan()
    targeting = json.loads((config.RESULTS_DIR / "synth_final.json").read_text())
    assert targeting["targeting_passed"], "The targeting check failed, so the plan says stop"
    seeds = config.FINAL_SEEDS
    pairs = {kind: load_pairs(kind, seeds, pair_folder("final")) for kind in config.KINDS}
    pairs.update({kind: make_controls(kind, seeds) for kind in CONTROLS})

    report = {"plan_commit": plan, "seeds": seeds, "sign_flips": 100_000, "judges": {}, "checks": {}}
    rows, scores_by_judge = [], {}
    for name in config.JUDGE_GATES:
        gates, gaps, neurons = score_judge(name, pairs)
        report["judges"][name] = gates
        print(name, gates, flush=True)
        scores = {kind: separation_score(values) for kind, values in gaps.items()}
        scores_by_judge[name] = scores
        for kind in ALL_KINDS:
            pixel, motion = pixel_difference(pairs[kind]), motion_difference(pairs[kind])
            for i, seed in enumerate(seeds):
                rows.append({"judge": name, "kind": kind, "seed": seed, "score": scores[kind][i],
                             "pixel_difference": pixel[i], "motion_difference": motion[i]})
        if name == config.MAIN_JUDGE:
            if not gates["accepted"]:
                (config.RESULTS_DIR / "gates_failed.json").write_text(json.dumps(gates, indent=2))
                raise SystemExit("The main judge failed a gate, so the plan says stop")
            main_gaps, main_neurons = gaps, neurons
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "scores.csv", index=False, float_format="%.6f")

    scores = scores_by_judge[config.MAIN_JUDGE]
    main_result, report["secondary"] = main_tests(scores, report["judges"][config.MAIN_JUDGE])
    report["main"] = main_result
    late, early = MAIN

    checks = {}
    for label, measure in (("A_pixel", pixel_difference), ("B_motion", motion_difference)):
        checks[label] = compare(scores[late] / measure(pairs[late]),
                                scores[early] / measure(pairs[early]))
    for label, name in config.CHECK_JUDGES.items():
        checks[label] = compare(scores_by_judge[name][late], scores_by_judge[name][early])
        checks[label]["judge_accepted"] = report["judges"][name]["accepted"]
    monkey = monkey_of_each_neuron()
    val_r = main_neurons["val_r"].to_numpy()
    groups = {"E_monkey_A": monkey == "A", "E_monkey_T": monkey == "T",
              "F_better_half": val_r > np.median(val_r)}
    for label, chosen in groups.items():
        checks[label] = compare(separation_score(main_gaps[late][:, chosen]),
                                separation_score(main_gaps[early][:, chosen]))
        checks[label]["neurons"] = int(chosen.sum())
    for check in checks.values():
        check["supports_main"] = supports(check, main_result)
    report["checks"] = checks
    model, _, _ = load_judge(config.MAIN_JUDGE)
    report["G_unfamiliarity"] = unfamiliarity(model, pairs, scores)
    report["mean_scores"] = {
        name: {kind: {"mean": float(values.mean()),
                      "interval_95": bootstrap_interval(values, 0.95)}
               for kind, values in by_kind.items()}
        for name, by_kind in scores_by_judge.items()}
    (config.RESULTS_DIR / "tests.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ("main", "secondary", "checks")}, indent=1))


if __name__ == "__main__":
    main()
