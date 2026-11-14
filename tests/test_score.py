"""Tests for Task 4: score_from_noise.

The notebook runs these for you. Each test reaches the function through the
module, so that the version the notebook attached is the one tested. The first
test computes the score of the two clusters in two independent ways and asks
them to agree.
"""

import pytest
import torch

from cs687 import score
from cs687.schedule import Schedule
from cs687.toy import ExactNoisePredictor, exact_score, sample_clusters

SCHEDULE = Schedule()


def convert(eps_hat, t):
    return score.score_from_noise(eps_hat, t, SCHEDULE)


def test_two_routes_to_the_score_agree():
    predictor = ExactNoisePredictor(SCHEDULE)
    for level in (10, 250, 900):
        x = sample_clusters(500, torch.Generator().manual_seed(level)) * 0.8
        t = torch.full((500,), level)
        converted = convert(predictor(x, t), t)
        direct = exact_score(x, t, SCHEDULE)
        error = ((converted - direct).norm(dim=1) / direct.norm(dim=1).clamp_min(1e-6)).max().item()
        assert error < 1e-3, (
            f"At level {level} the converted noise prediction should equal the score computed from the "
            f"density; the largest relative difference is {error:.3g}."
        )


def test_the_score_points_against_the_noise():
    out = convert(torch.ones(3, 2), torch.tensor([10, 500, 1000]))
    assert torch.all(out < 0), (
        "A positive predicted noise must give a negative score: the score points back towards the data, "
        "against the noise that was added."
    )


def test_the_scale_at_three_levels():
    out = convert(torch.ones(3, 2), torch.tensor([10, 500, 1000]))
    expected = torch.tensor([-22.973202, -1.041772, -1.000020])
    assert torch.allclose(out[:, 0], expected, rtol=1e-4), (
        f"The predicted noise 1 at the levels 10, 500 and 1000 should give the scores {expected.tolist()}, "
        f"not {[round(v, 6) for v in out[:, 0].tolist()]}. Each row takes the scale of its own level."
    )


def test_images_keep_their_shape():
    out = convert(torch.ones(2, 1, 28, 28), torch.tensor([10, 500]))
    assert out.shape == (2, 1, 28, 28), f"A batch of images must keep its shape, not become {tuple(out.shape)}."
    assert out[0].mean().item() == pytest.approx(-22.973202, rel=1e-4) and out[1].mean().item() == pytest.approx(-1.041772, rel=1e-4), (
        "Every number of an image takes the scale of that image's level."
    )
