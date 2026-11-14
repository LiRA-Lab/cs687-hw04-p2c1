"""Tests for Task 5: annealed_langevin.

The notebook runs these for you. Each test reaches the function through the
module, so that the version the notebook attached is the one tested. Several
tests use one Gaussian with variance s^2 = 0.25, whose score is -x / s^2 and
whose balance the notes derive: s^2 / (1 - h / 4 s^2).
"""

import pytest
import torch

from cs687 import score
from cs687.schedule import Schedule

SCHEDULE = Schedule()
ONE_MINUS_ALPHA_BAR_1000 = 1 - SCHEDULE.alpha_bar[1000].item()


def gaussian_score(x, levels):
    return -x / 0.25


def run(score_fn, x, levels, steps, base_step, seed=0, noise=True):
    with torch.no_grad():
        return score.annealed_langevin(
            score_fn, x, levels, steps, base_step, SCHEDULE, torch.Generator().manual_seed(seed), noise=noise
        )


def test_plain_ascent_collapses_the_spread():
    x = torch.randn(2000, 1, generator=torch.Generator().manual_seed(0))
    out = run(gaussian_score, x, [1000], 2000, 0.02 / ONE_MINUS_ALPHA_BAR_1000, noise=False)
    assert out.std().item() < 1e-3, (
        "With noise=False the points should climb to the peak and stop, leaving no spread; "
        f"their standard deviation is {out.std().item():.3g}."
    )


def test_plain_ascent_draws_no_noise():
    generator = torch.Generator().manual_seed(5)
    before = generator.get_state().clone()
    with torch.no_grad():
        score.annealed_langevin(
            gaussian_score, torch.randn(50, 2), [1000], 3, 0.1, SCHEDULE, generator, noise=False
        )
    assert torch.equal(generator.get_state(), before), (
        "With noise=False the function should draw nothing from the generator, so that a later run on the same "
        "generator gives the course's numbers; the generator's state changed."
    )


def test_the_balance_of_the_notes():
    x = torch.randn(20000, 1, generator=torch.Generator().manual_seed(1))
    out = run(gaussian_score, x, [1000], 300, 0.2 / ONE_MINUS_ALPHA_BAR_1000, seed=2)
    assert out.var().item() == pytest.approx(0.3125, abs=0.012), (
        "At the step size 0.2 the cloud should settle at the notes' balance variance s^2 / (1 - h / 4 s^2) for s^2 = 0.25; "
        f"its variance is {out.var().item():.4f}."
    )


def test_the_step_size_follows_the_level():
    out = run(lambda x, levels: torch.zeros_like(x), torch.zeros(20000, 2), [100], 10, 1.0, seed=3)
    assert out.var().item() == pytest.approx(10 * 0.1029819, rel=0.04), (
        "With a score of zero, ten steps at level 100 with the base step size 1 should give the variance "
        f"10 h = 10 (1 - alpha_bar_100) = 1.030; the result has {out.var().item():.3f}."
    )


def test_the_levels_run_in_the_given_order():
    seen = []

    def recording(x, levels):
        seen.append(levels)
        return torch.zeros_like(x)

    run(recording, torch.zeros(4, 2), [800, 300, 50], 3, 0.1)
    order = [levels[0].item() for levels in seen]
    assert order == [800] * 3 + [300] * 3 + [50] * 3, (
        f"Three steps at each of the levels 800, 300 and 50, in that order, should call the score with the "
        f"levels {[800] * 3 + [300] * 3 + [50] * 3}, not {order}."
    )
    assert all(levels.dtype == torch.long and levels.shape == (4,) for levels in seen), (
        "The score should receive a long tensor with one level per row."
    )


def test_the_starting_points_are_left_unchanged():
    x = torch.ones(5, 2)
    run(gaussian_score, x, [500], 3, 0.1)
    assert torch.equal(x, torch.ones(5, 2)), "The function must not change the tensor of starting points."


def test_one_step_matches_the_course_numbers():
    out = run(lambda x, levels: -x, torch.tensor([[1.0, -0.5]]), [1000], 1, 0.1, seed=0)
    expected = torch.tensor([[1.437298, -0.567789]])
    assert torch.allclose(out, expected, atol=1e-4), (
        f"With the seed of this test one step should give {expected.tolist()}, not "
        f"{[round(v, 6) for v in out[0].tolist()]}. Check that the score is evaluated at the current points "
        "before the noise is added, and the sizes of the move and of the noise."
    )
