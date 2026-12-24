"""Apply the conclusion rules of PLAN.md (section 8) and DEVIATIONS.md to the results.

Run `python -m src.conclude`. It reads results/tests.json and writes results/conclusion.json.
"""
import json

import config

ALPHA = 0.05
ROBUST = ("In models fitted to MT/MST neurons, {kind} pairs separate predicted responses more, "
          "and this held across judges and after allowing for pixel difference.")
SMALL = ("{kind} pairs separate predicted responses more. The difference is consistent, "
         "but too small to matter by my limit.")
FOUND = "With the main judge, {kind} pairs separate predicted responses more."
EQUAL = "The two kinds are practically equal for this judge."
UNSETTLED = "The data do not settle the question."
PIXELS = "The difference may come from how physically different the videos are."
ONE_JUDGE = "The difference was found with one judge and was not confirmed by another."
RECIPE = "The answer depends on how the videos are made."
DIRECTION = "The chosen direction was not shown to matter in this layer ({layer})."


def is_clear(check):
    """True if the 95% interval excludes zero."""
    low, high = check["interval_95"]
    return low > 0 or high < 0


def judge_disagrees(check, main):
    """True if an accepted judge gives a clear result in the opposite direction."""
    opposite = check["mean_difference"] * main["mean_difference"] < 0
    return check["judge_accepted"] and is_clear(check) and opposite


def confirmed(check):
    """True if a check supports the main result and its judge, if it has one, is accepted."""
    return check["supports_main"] and check.get("judge_accepted", True)


def find_cautions(main, checks):
    """List every caution that applies to a significant main test."""
    cautions = []
    if main["p_value"] < ALPHA:
        if not confirmed(checks["A_pixel"]):
            cautions.append(PIXELS)
        if not all(confirmed(checks[name]) for name in config.CHECK_JUDGES):
            cautions.append(ONE_JUDGE)
    return cautions


def find_additions(secondary):
    """List the sentences that the secondary tests add."""
    additions = []
    if secondary["recipe_effect"]["p_holm"] < ALPHA:
        additions.append(RECIPE)
    for layer in ("res0", "res2"):
        test = secondary[f"centre_{layer}_minus_random"]
        if not (test["mean_difference"] > 0 and test["p_holm"] < ALPHA):
            additions.append(DIRECTION.format(layer=layer))
    return additions


def conclude(tests):
    """Return the conclusion, every caution and every added sentence."""
    main, checks = tests["main"], tests["checks"]
    kind = "res2" if main["mean_difference"] > 0 else "res0"
    cautions = find_cautions(main, checks)
    significant = main["p_value"] < ALPHA
    if any(judge_disagrees(checks[name], main) for name in config.CHECK_JUDGES):
        conclusion = "Inconclusive."
    elif significant and main["practically_equal"]:
        conclusion = SMALL.format(kind=kind)
    elif significant:
        conclusion = (FOUND if cautions else ROBUST).format(kind=kind)
    elif main["practically_equal"]:
        conclusion = EQUAL
    else:
        conclusion = UNSETTLED
    return {"conclusion": conclusion, "cautions": cautions,
            "additions": find_additions(tests["secondary"])}


def main():
    """Read the test results and save the conclusion."""
    tests = json.loads((config.RESULTS_DIR / "tests.json").read_text())
    result = conclude(tests)
    (config.RESULTS_DIR / "conclusion.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
