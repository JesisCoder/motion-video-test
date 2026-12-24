"""Tests of the statistics on made-up data, and of the control videos."""
import numpy as np

import config
from src.controls import make_controls
from src.score import compare, holm, separation_score, sign_flip_test


def test_no_difference_gives_few_false_alarms():
    rng = np.random.default_rng(0)
    alarms = [sign_flip_test(rng.normal(0, 1, 30), flips=2000) < 0.05 for _ in range(400)]
    assert 0.02 < np.mean(alarms) < 0.09


def test_known_difference_is_found():
    rng = np.random.default_rng(0)
    baseline = rng.normal(1.0, 0.1, 30)
    result = compare(baseline + rng.normal(0.2, 0.1, 30), baseline)
    assert result["p_value"] < 0.001
    assert result["interval_95"][0] < 0.2 < result["interval_95"][1]


def test_p_value_is_two_sided():
    differences = np.random.default_rng(0).normal(0.3, 1, 30)
    assert sign_flip_test(differences) == sign_flip_test(-differences)


def test_holm_matches_a_worked_example():
    corrected = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([corrected["a"], corrected["b"], corrected["c"]], [0.03, 0.06, 0.06])


def test_score_is_root_mean_square():
    assert np.isclose(separation_score(np.array([[3.0, 4.0]]))[0], np.sqrt(12.5))


def test_controls_have_the_planned_brightness_and_contrast():
    for kind in ("opposite_dots", "noise"):
        videos = make_controls(kind, [0, 1])
        assert np.allclose(videos.mean(axis=(2, 3, 4)), config.BRIGHTNESS, atol=0.003)
        assert np.allclose(videos.std(axis=(2, 3, 4)), config.CONTRAST, atol=0.003)


def test_dots_move_in_opposite_directions():
    left, right = make_controls("opposite_dots", [0])[0]
    assert np.allclose(np.roll(left[0], -config.DOT_STEP, axis=1), left[1])
    assert np.allclose(np.roll(right[0], config.DOT_STEP, axis=1), right[1])


def test_comparison_reports_the_size_of_the_second_group():
    assert compare([3.0, 4.0], [1.0, 2.0])["second_mean"] == 1.5
