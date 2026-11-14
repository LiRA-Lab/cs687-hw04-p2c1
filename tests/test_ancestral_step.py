"""Tests for Task 3: ancestral_step.

The notebook runs these for you. Each test reaches the function through the
module, so that the version the notebook attached is the one tested. The last
test runs the supplied sampler with the best possible noise prediction of the
two clusters, which cannot be wrong, so a failure there is a failure of the
step.
"""

import pytest
import torch

from cs687 import diffusion
from cs687.schedule import Schedule
from cs687.toy import ExactNoisePredictor, cluster_statistics

SCHEDULE = Schedule()


def step(model, x_t, t, seed=0):
    return diffusion.ancestral_step(model, x_t, t, SCHEDULE, torch.Generator().manual_seed(seed))


def test_the_model_is_called_once_with_the_level():
    calls = []

    def recording(x, levels):
        calls.append(levels)
        return torch.zeros_like(x)

    out = step(recording, torch.zeros(3, 2), 500)
    assert out.shape == (3, 2), f"The result must have the shape of x_t, (3, 2), not {tuple(out.shape)}."
    assert len(calls) == 1, f"The model should be called once per step, not {len(calls)} times."
    levels = calls[0]
    assert torch.is_tensor(levels) and levels.dtype == torch.long and levels.shape == (3,), (
        "The model should receive a long tensor with one level per row."
    )
    assert torch.all(levels == 500), f"Every row is at level 500, but the model received {levels.tolist()}."


def test_the_last_step_adds_no_noise():
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    out = diffusion.ancestral_step(lambda x, t: torch.ones_like(x), torch.ones(1, 2), 1, SCHEDULE, generator)
    assert torch.equal(generator.get_state(), before), (
        "At t = 1 the step must draw nothing from the generator, because the last step adds no noise."
    )
    assert torch.allclose(out, torch.full((1, 2), 0.990050), atol=1e-5), (
        f"From the value 1 with the predicted noise 1 at t = 1 the step should give 0.990050, "
        f"not {out[0, 0].item():.6f}."
    )


def test_a_middle_step_matches_the_course_numbers():
    out = step(lambda x, t: torch.full_like(x, 0.3), torch.full((2, 2), 0.5), 500, seed=0)
    expected = torch.tensor([[0.653716, 0.469987], [0.281155, 0.556308]])
    assert torch.allclose(out, expected, atol=1e-4), (
        f"With the seed of this test the step at level 500 should give {expected.tolist()}, not "
        f"{[[round(v, 6) for v in row] for row in out.tolist()]}. Check the removal of the predicted noise, "
        "the division, the variance of the fresh noise, and that the noise is one draw of the shape of x_t."
    )


def test_the_fresh_noise_near_the_end():
    """At level 2 the variance of the step back, beta_tilde_2, is about half of beta_2."""
    out = step(lambda x, t: torch.zeros_like(x), torch.zeros(1, 3), 2, seed=0)
    expected = torch.tensor([[0.011381, -0.002167, -0.016092]])
    assert torch.allclose(out, expected, atol=2e-6), (
        f"From zeros with the predicted noise 0 at level 2 the step should give {expected.tolist()}, not "
        f"{[round(v, 6) for v in out[0].tolist()]}. With the predicted noise 0 only the fresh noise moves the points, and its variance is beta_tilde_2."
    )


def test_images_keep_their_shape():
    out = step(lambda x, t: torch.zeros_like(x), torch.zeros(2, 1, 28, 28), 10)
    assert out.shape == (2, 1, 28, 28), f"A batch of images must keep its shape, not become {tuple(out.shape)}."


def test_the_exact_prediction_reproduces_the_two_clusters():
    x, _, calls = diffusion.sample(ExactNoisePredictor(SCHEDULE), SCHEDULE, 2000, (2,), torch.Generator().manual_seed(3))
    stats = cluster_statistics(x)
    assert calls == SCHEDULE.T, f"A sample should cost {SCHEDULE.T} calls of the network, not {calls}."
    assert 0.45 <= stats["share_right"] <= 0.55, (
        f"Half of the samples should land in each cluster; {stats['share_right']:.3f} landed on the right."
    )
    assert stats["mean_distance"] == pytest.approx(2.0, abs=0.06), (
        f"The samples should sit around the centres at -2 and 2; their mean distance from zero is {stats['mean_distance']:.3f}."
    )
    assert stats["spread_within"] == pytest.approx(0.5, abs=0.04), (
        f"Each cluster should have the spread 0.5; the samples have {stats['spread_within']:.3f}."
    )
