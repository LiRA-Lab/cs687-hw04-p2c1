"""Tests for Task 1: noisy_at_level.

The notebook runs these for you. Each test reaches the function through the
module, so that the version the notebook attached is the one tested. The
numbers come from the schedule of the notes: at level 250 a clean value is
scaled to about 72% of its size, at level 500 to 28%, and at level 1000 to
less than one percent.
"""

import pytest
import torch

from cs687 import diffusion
from cs687.schedule import Schedule

SCHEDULE = Schedule()


def noisy(x0, t, eps):
    return diffusion.noisy_at_level(x0, t, eps, SCHEDULE)


def test_level_zero_returns_the_clean_data():
    x0 = torch.randn(5, 2, generator=torch.Generator().manual_seed(0))
    eps = torch.randn(5, 2, generator=torch.Generator().manual_seed(1))
    out = noisy(x0, torch.zeros(5, dtype=torch.long), eps)
    assert out.shape == x0.shape, f"The result must have the shape of x0, {tuple(x0.shape)}, not {tuple(out.shape)}."
    assert torch.allclose(out, x0, atol=1e-6), (
        "At level 0 the schedule holds alpha_bar_0 = 1, so the clean data must come back unchanged, "
        "with none of the noise added."
    )


def test_the_centre_of_a_cluster_at_level_250():
    """The notes: at level 250 the centres of the two clusters sit at about plus and minus 1.45."""
    out = noisy(torch.tensor([[2.0, 0.0]]), torch.tensor([250]), torch.zeros(1, 2))
    assert out[0, 0].item() == pytest.approx(1.447874, abs=1e-4), (
        f"With no noise, the clean value 2 at level 250 should be scaled to 1.4479, not {out[0, 0].item():.4f}."
    )
    out = noisy(torch.zeros(1, 2), torch.tensor([250]), torch.ones(1, 2))
    assert out[0, 0].item() == pytest.approx(0.689866, abs=1e-4), (
        f"With the clean value 0 and the noise 1, level 250 should give 0.6899, not {out[0, 0].item():.4f}."
    )


def test_each_row_is_at_its_own_level():
    out = noisy(torch.ones(3, 2), torch.tensor([0, 500, 1000]), torch.zeros(3, 2))
    expected = torch.tensor([1.0, 0.280334, 0.006353])
    assert torch.allclose(out[:, 0], expected, atol=1e-4), (
        f"Rows at the levels 0, 500 and 1000 should be scaled to {expected.tolist()}, not "
        f"{[round(v, 6) for v in out[:, 0].tolist()]}. Each row takes the numbers of its own level."
    )


def test_images_keep_their_shape():
    x0 = torch.ones(2, 1, 4, 4)
    out = noisy(x0, torch.tensor([100, 750]), torch.ones(2, 1, 4, 4))
    assert out.shape == (2, 1, 4, 4), f"A batch of images must keep its shape, (2, 1, 4, 4), not {tuple(out.shape)}."
    assert torch.allclose(out[0], torch.full((1, 4, 4), 0.94711 + 0.320908), atol=1e-4), (
        "Every number of the first image, at level 100, should be 1.2680 when the clean value and the noise are both 1."
    )
    assert torch.allclose(out[1], torch.full((1, 4, 4), 0.057884 + 0.998323), atol=1e-4), (
        "Every number of the second image, at level 750, should be 1.0562 when the clean value and the noise are both 1."
    )


def test_the_variance_stays_at_one():
    generator = torch.Generator().manual_seed(2)
    x0 = torch.randn(20000, 2, generator=generator)
    eps = torch.randn(20000, 2, generator=generator)
    out = noisy(x0, torch.full((20000,), 500), eps)
    assert out.var().item() == pytest.approx(1.0, abs=0.03), (
        "Data with variance one should keep variance one at every level, because the scaling and the noise "
        f"share the variance between them; the result has variance {out.var().item():.3f}."
    )
