"""Tests for Task 2: noise_prediction_loss.

The notebook runs these for you, after Task 1, because the loss forms the
noisy batch with the module's noisy_at_level. Each test reaches the function
through the module, so that the version the notebook attached is the one
tested.
"""

import pytest
import torch
import torch.nn as nn

from cs687 import diffusion
from cs687.schedule import Schedule
from cs687.toy import ExactNoisePredictor, sample_clusters

SCHEDULE = Schedule()


def loss_of(model, x0, seed):
    return diffusion.noise_prediction_loss(model, x0, SCHEDULE, torch.Generator().manual_seed(seed))


def test_a_prediction_of_zeros_scores_about_one():
    x0 = sample_clusters(8192, torch.Generator().manual_seed(0))
    loss = loss_of(lambda x, t: torch.zeros_like(x), x0, seed=1)
    assert torch.is_tensor(loss) and loss.numel() == 1, "The loss must be a tensor with one value."
    assert loss.item() == pytest.approx(1.0, abs=0.04), (
        "The noise is standard Gaussian, so predicting zeros should give a mean squared error of about 1 "
        f"over every number of the batch; the loss is {loss.item():.3f}."
    )


def test_the_exact_prediction_scores_the_floor():
    x0 = sample_clusters(20000, torch.Generator().manual_seed(2))
    loss = loss_of(ExactNoisePredictor(SCHEDULE), x0, seed=3)
    assert loss.item() == pytest.approx(0.24, abs=0.02), (
        "The best possible noise prediction of the two clusters should score about 0.24, the floor; "
        f"the loss is {loss.item():.3f}. The target is the same noise that made the input."
    )


def test_levels_are_drawn_from_one_to_T():
    seen = []

    def recording(x, t):
        seen.append(t)
        return torch.zeros_like(x)

    loss_of(recording, sample_clusters(20000, torch.Generator().manual_seed(4)), seed=5)
    assert len(seen) == 1, f"The model should be called once per batch, not {len(seen)} times."
    levels = seen[0]
    assert levels.dtype == torch.long and levels.shape == (20000,), (
        "The model should receive one long integer level per row."
    )
    assert levels.min().item() == 1 and levels.max().item() == SCHEDULE.T, (
        f"Levels should run from 1 to T = {SCHEDULE.T} with both ends included; the smallest drawn was "
        f"{levels.min().item()} and the largest {levels.max().item()}."
    )


def test_the_numbers_of_a_seeded_batch():
    """The draw order of the docstring, levels first and then the noise, fixes this number."""
    torch.manual_seed(0)
    linear = nn.Linear(2, 2)
    x0 = sample_clusters(8, torch.Generator().manual_seed(1))
    loss = loss_of(lambda x, t: linear(x), x0, seed=2)
    assert loss.item() == pytest.approx(1.858323, abs=1e-4), (
        f"With the seeds of this test the loss should be 1.8583, not {loss.item():.4f}. Check the order of "
        "the two draws, the range of the levels, the target and the mean over every number."
    )


def test_the_loss_keeps_its_gradient():
    linear = nn.Linear(2, 2)
    loss = loss_of(lambda x, t: linear(x), sample_clusters(16, torch.Generator().manual_seed(6)), seed=7)
    loss.backward()
    assert linear.weight.grad is not None, (
        "The loss must keep its gradient, so that the training loop can call backward on it."
    )


def test_images():
    x0 = torch.rand(64, 1, 28, 28, generator=torch.Generator().manual_seed(8)) * 2 - 1
    loss = loss_of(lambda x, t: torch.zeros_like(x), x0, seed=9)
    assert loss.item() == pytest.approx(1.0, abs=0.02), (
        f"On a batch of images, predicting zeros should also score about 1; the loss is {loss.item():.3f}."
    )
