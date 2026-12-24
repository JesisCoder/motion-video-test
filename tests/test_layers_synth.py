"""Fast tests of the ridge regression and the video constraints."""
import numpy as np
import pytest
import torch

import config
from src.layers import fit_group, layer_outputs, load_dorsalnet, session_groups
from src.synth import (force_brightness_and_contrast, layer_numbers, load_grey_dorsalnet, render,
                       second_component, starting_pair)


def test_ridge_recovers_a_linear_rule():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 5))
    y = x @ rng.standard_normal((5, 3))
    predicted = fit_group(x[:200], y[:200], x[200:250], y[200:250], x[250:])
    assert np.abs(predicted - y[250:]).max() < 0.1


def test_neurons_with_the_same_missing_clips_are_grouped():
    responses = np.zeros((4, 3))
    responses[0, [0, 2]] = np.nan
    groups = sorted(tuple(group) for group in session_groups(responses))
    assert groups == [(0, 2), (1,)]


def test_brightness_and_contrast_are_fixed():
    videos = force_brightness_and_contrast(torch.rand(3, 5, 32, 32) ** 4)
    assert torch.allclose(videos.mean(dim=(1, 2, 3)), torch.tensor(config.BRIGHTNESS), atol=0.002)
    assert torch.allclose(videos.std(dim=(1, 2, 3)), torch.tensor(config.CONTRAST), atol=0.002)
    assert videos.min() >= 0 and videos.max() <= 1


def test_second_component_finds_the_second_widest_direction():
    values = np.random.default_rng(0).standard_normal((2000, 3)) * [1, 10, 4]
    assert abs(second_component(values)[2]) > 0.95


def test_a_pair_starts_from_the_same_noise():
    assert np.array_equal(starting_pair(3), starting_pair(3))
    first, second = starting_pair(3)
    assert np.abs(first - second).std() < 0.02


@pytest.mark.parametrize("recipe", ["whole", "centre"])
def test_faster_network_matches_the_original(recipe):
    if not config.DORSALNET_WEIGHTS.exists():
        pytest.skip("STSBench code is not downloaded")
    grey = torch.rand(2, 5, 112, 112)
    original = layer_outputs(load_dorsalnet(), grey.unsqueeze(1).expand(-1, 3, -1, -1, -1))
    faster = layer_numbers(load_grey_dorsalnet(), grey, recipe)
    for layer, numbers in faster.items():
        if recipe == "whole":
            expected = original[layer].mean(dim=(2, 3, 4))
        else:
            expected = original[layer][..., 14, 14].flatten(1)
        assert torch.allclose(numbers, expected, atol=1e-5)


def test_centre_videos_are_grey_outside_the_mask():
    videos = render(torch.from_numpy(starting_pair(1)), "centre")
    assert torch.allclose(videos[:, :, 0, 0], videos[:, :, -1, -1], atol=1e-6)
