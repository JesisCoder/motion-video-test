"""Draw every figure from the files in results/. Run `python -m src.figures`."""
import json

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageSequence

import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"   # early layer, late layer, neither
INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"
KIND_LABELS = {
    "centre_res0": "res0\ndesigned", "centre_res0_random": "res0\nrandom",
    "centre_res2": "res2\ndesigned", "centre_res2_random": "res2\nrandom",
    "whole_res0": "res0\ndesigned", "whole_res2": "res2\ndesigned",
    "opposite_dots": "opposite\ndots", "noise": "noise"}
CHECK_LABELS = {
    "A_pixel": "A. Divided by pixel difference", "B_motion": "B. Divided by motion difference",
    "C_second_seed": "C. Same judge, second seed", "D_other_design": "D. Different judge design",
    "E_monkey_A": "E. Monkey A only", "E_monkey_T": "E. Monkey T only",
    "F_better_half": "F. Better-predicted half"}


def read_json(name):
    """Read one results file."""
    return json.loads((config.RESULTS_DIR / name).read_text())


def kind_colour(kind):
    """Blue for the early layer, orange for the late layer, grey for controls."""
    if "res0" in kind:
        return BLUE
    return ORANGE if "res2" in kind else GREY


def tidy(axis):
    """Remove clutter from one plot."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#c2c2c2")
    axis.tick_params(colors=SOFT_INK, length=0)
    axis.set_axisbelow(True)


def save(figure, name):
    """Save a figure as PNG and close it."""
    config.FIGURES_DIR.mkdir(exist_ok=True)
    figure.savefig(config.FIGURES_DIR / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def figure_accuracy():
    """Figure 1: accuracy of the judges and DorsalNet layers, with chance level."""
    layers = read_json("layers.json")
    names = {"judge_Simple3DConvNet5_seed42": "Main judge",
             "judge_Simple3DConvNet5_seed43": "Judge, second seed",
             "judge_Simple3DConvNet3_seed42": "Judge, other design"}
    labels, values, chances = [], [], []
    for name, label in names.items():
        report = read_json(f"{name}.json")
        labels.append(label)
        values.append(report["test_mean_r2"])
        chances.append(report["chance_mean_r2"])
    for layer in config.LAYERS:
        labels.append(f"DorsalNet {layer}")
        values.append(layers["test_mean_r2"][layer])
        chances.append(layers["chance_mean_r2"][layer])
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    places = np.arange(len(labels))
    axis.barh(places, values, height=0.55, color=[BLUE] * len(names) + [GREY] * len(config.LAYERS))
    axis.scatter(chances, places, marker="|", s=260, color=INK, linewidths=2, zorder=3,
                 label="Chance (test clips shuffled)")
    for place, value in zip(places, values):
        axis.text(value + 0.005, place, f"{value:.3f}", va="center", color=INK, fontsize=9)
    axis.set_yticks(places, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, max(values) * 1.15)
    axis.set_xlabel("Squared correlation on 40 test clips, mean over neurons", color=SOFT_INK)
    axis.set_title("How well each model predicts the recorded neurons", loc="left", color=INK)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.36), fontsize=9)
    tidy(axis)
    save(figure, "figure1_accuracy.png")


def figure_scores():
    """Figure 2: separation score by kind, one dot per pair, mean and 95% interval."""
    table = pd.read_csv(config.RESULTS_DIR / "scores.csv")
    table = table[table["judge"] == config.MAIN_JUDGE]
    means = read_json("tests.json")["mean_scores"][config.MAIN_JUDGE]
    panels = [("Centre recipe (main)", ["centre_res0", "centre_res0_random",
                                        "centre_res2", "centre_res2_random"]),
              ("Whole-layer recipe", ["whole_res0", "whole_res2"]),
              ("Controls", ["noise", "opposite_dots"])]
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True,
                                gridspec_kw={"width_ratios": [4, 2, 2]})
    rng = np.random.default_rng(config.SEED)
    for axis, (title, kinds) in zip(axes, panels):
        for place, kind in enumerate(kinds):
            scores = table.loc[table["kind"] == kind, "score"].to_numpy()
            spread = rng.uniform(-0.22, 0.22, len(scores))
            axis.scatter(place + spread, scores, s=26, color=kind_colour(kind), alpha=0.55,
                         edgecolors="white", linewidths=0.6)
            mean, (low, high) = means[kind]["mean"], means[kind]["interval_95"]
            axis.plot([place, place], [low, high], color=INK, linewidth=2)
            axis.scatter(place, mean, s=60, color=INK, marker="D", edgecolors="white", zorder=3)
            axis.text(place + 0.3, mean, f"{mean:.2f}", va="center", color=INK, fontsize=9)
        axis.set_xticks(range(len(kinds)), [KIND_LABELS[kind] for kind in kinds])
        axis.set_xlim(-0.5, len(kinds) - 0.3)
        axis.set_title(title, loc="left", color=INK, fontsize=11)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        tidy(axis)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Predicted separation score", color=SOFT_INK)
    figure.suptitle("Predicted MT/MST response separation (dots: video pairs; "
                    "diamonds: mean with 95% interval)", x=0.01, ha="left", color=INK)
    figure.tight_layout()
    save(figure, "figure2_scores.png")


def figure_checks():
    """Figure 3: main difference under each check, as a share of the mean res0 score."""
    tests = read_json("tests.json")
    rows = [("Main result", tests["main"], tests["main"]["second_mean"])]
    for name, label in CHECK_LABELS.items():
        rows.append((label, tests["checks"][name], tests["checks"][name]["second_mean"]))
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    for place, (label, check, base) in enumerate(rows):
        low, high = [100 * value / base for value in check["interval_95"]]
        middle = 100 * check["mean_difference"] / base
        colour = ORANGE if middle > 0 else BLUE
        axis.plot([low, high], [place, place], color=colour, linewidth=2)
        axis.scatter(middle, place, s=70, color=colour, edgecolors="white", zorder=3,
                     marker="D" if place == 0 else "o")
    axis.axvline(0, color=INK, linewidth=1)
    labels = [label if check.get("judge_accepted", True) else label + " (rejected judge)"
              for label, check, _ in rows]
    axis.set_yticks(range(len(rows)), labels)
    axis.invert_yaxis()
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_xlabel("res2 minus res0, as % of the mean res0 score (95% interval)\n"
                    "left of 0: early layer separates more | right of 0: late layer separates more",
                    color=SOFT_INK)
    axis.set_title("The main difference under each check", loc="left", color=INK)
    tidy(axis)
    save(figure, "figure3_checks.png")


def gif_both_layers():
    """Join the res0 and res2 example GIFs into one labelled GIF."""
    parts = []
    for kind, title in (("centre_res0", "Designed for early layer (res0)"),
                        ("centre_res2", "Designed for late layer (res2)")):
        with Image.open(config.FIGURES_DIR / f"pair_{kind}.gif") as gif:
            frames = [frame.convert("L") for frame in ImageSequence.Iterator(gif)]
        parts.append((title, frames))
    width, height = parts[0][1][0].size
    joined = []
    for number in range(len(parts[0][1])):
        canvas = Image.new("L", (width, 2 * (height + 24)), 255)
        for row, (title, frames) in enumerate(parts):
            top = row * (height + 24)
            ImageDraw.Draw(canvas).text((6, top + 6), title, fill=0)
            canvas.paste(frames[number], (0, top + 24))
        joined.append(canvas)
    joined[0].save(config.FIGURES_DIR / "example_pairs.gif", save_all=True,
                   append_images=joined[1:], duration=150, loop=0)


def main():
    """Draw all figures."""
    figure_accuracy()
    figure_scores()
    figure_checks()
    gif_both_layers()
    print("Figures saved to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
