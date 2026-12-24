"""Test every rule for the conclusion on made-up results."""
from src.conclude import DIRECTION, EQUAL, ONE_JUDGE, PIXELS, RECIPE, UNSETTLED, conclude


def made_up(p=0.001, equal=False):
    """Results in which res2 is higher and every check agrees."""
    def check(**extra):
        return {"mean_difference": 0.2, "interval_95": [0.1, 0.3], "supports_main": True, **extra}
    above = {"mean_difference": 0.2, "p_holm": 0.001}
    return {"main": {"mean_difference": 0.2, "p_value": p, "practically_equal": equal},
            "checks": {"A_pixel": check(), "C_second_seed": check(judge_accepted=True),
                       "D_other_design": check(judge_accepted=True)},
            "secondary": {"recipe_effect": {"mean_difference": 0.0, "p_holm": 0.9},
                          "centre_res0_minus_random": dict(above),
                          "centre_res2_minus_random": dict(above)}}


def reverse(check):
    check.update(mean_difference=-0.2, interval_95=[-0.3, -0.1], supports_main=False)


def test_everything_agrees():
    result = conclude(made_up())
    assert "res2 pairs" in result["conclusion"] and "held across judges" in result["conclusion"]
    assert result["cautions"] == [] and result["additions"] == []


def test_opposite_accepted_judge_overrides_every_other_row():
    for tests in (made_up(), made_up(equal=True), made_up(p=0.5, equal=True), made_up(p=0.5)):
        reverse(tests["checks"]["C_second_seed"])
        assert conclude(tests)["conclusion"] == "Inconclusive."


def test_opposite_rejected_judge_is_only_a_caution():
    tests = made_up()
    reverse(tests["checks"]["D_other_design"])
    tests["checks"]["D_other_design"]["judge_accepted"] = False
    result = conclude(tests)
    assert result["conclusion"] != "Inconclusive." and result["cautions"] == [ONE_JUDGE]


def test_significant_but_inside_the_limit_is_called_too_small():
    assert "too small to matter" in conclude(made_up(equal=True))["conclusion"]


def test_all_cautions_are_reported():
    tests = made_up()
    tests["checks"]["A_pixel"]["supports_main"] = False
    tests["checks"]["C_second_seed"]["supports_main"] = False
    result = conclude(tests)
    assert result["cautions"] == [PIXELS, ONE_JUDGE]
    assert "held across judges" not in result["conclusion"]


def test_not_significant():
    assert conclude(made_up(p=0.5, equal=True))["conclusion"] == EQUAL
    assert conclude(made_up(p=0.5))["conclusion"] == UNSETTLED


def test_added_sentences():
    tests = made_up()
    tests["secondary"]["recipe_effect"]["p_holm"] = 0.01
    tests["secondary"]["centre_res0_minus_random"]["mean_difference"] = -0.2
    assert conclude(tests)["additions"] == [RECIPE, DIRECTION.format(layer="res0")]
