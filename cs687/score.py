"""
The score of the noisy data, and sampling with the score alone.

This module follows two parts of the Lecture 4 notes, "The score of the noisy
data" and "Sampling with the score alone". Two functions
are left for you to write: the conversion of a predicted noise into the score,
and annealed Langevin dynamics. The notebook attaches your versions to this
module in place of the stubs.
"""

from __future__ import annotations

from typing import Callable

import torch

from cs687.schedule import Schedule


# ----------------------------------------------------------------------
# Task 4: from the predicted noise to the score
# ----------------------------------------------------------------------
def score_from_noise(eps_hat: torch.Tensor, t: torch.Tensor, schedule: Schedule) -> torch.Tensor:
    """The network's estimate of the score, from its predicted noise.

    The notes' "Noise around many clean images": the trained network estimates
    the conditional mean of the noise given the noisy point, and the score is
    that mean with its sign reversed and divided by the square root of
    1 - alpha_bar_t.

    Args:
        eps_hat: shape (B, ...), the predicted noise of B noisy points.
        t: shape (B,), a long tensor of their levels, from 1 to T.
        schedule: the schedule, on the device of eps_hat.

    Returns:
        The score of each row at its own level, of the shape of eps_hat.

    As in Task 1, give the schedule's numbers for the batch one trailing axis
    of size one for every axis of eps_hat after the first.
    """
    raise NotImplementedError("Task 4: implement score_from_noise")


# ----------------------------------------------------------------------
# Task 5: annealed Langevin dynamics
# ----------------------------------------------------------------------
def annealed_langevin(
    score: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    levels: list[int],
    steps: int,
    base_step: float,
    schedule: Schedule,
    generator: torch.Generator,
    noise: bool = True,
) -> torch.Tensor:
    """The notes' algorithm "annealed Langevin dynamics", from given starting points.

    The order is fixed, so that a seeded run gives the same points as the
    course's:

    1. Run the levels in the order of the list.
    2. At each level t, set the step size h to base_step times 1 - alpha_bar_t.
    3. Take `steps` steps at that level. Each step evaluates the score at the
       current points, as score(x, levels) with levels a long tensor of B
       copies of t on the device of x, moves the points by half the step size
       times the score, and then, if noise is true, adds the square root of h
       times one standard Gaussian draw of the shape of x, with torch.randn,
       generator=generator and device=x.device. If noise is false, nothing is
       drawn from the generator and nothing is added, which is plain ascent of
       the log-density.

    The notes' algorithm draws the starting points from the standard Gaussian.
    This function starts from the points it is given, so that a demonstration
    can start every point in one cluster. Langevin dynamics at one level is a
    list of one level. The cells that call it run under torch.no_grad().

    Args:
        score: a function called as score(x, levels), returning a tensor of x's shape.
        x: shape (B, ...), the starting points. Leave this tensor unchanged.
        levels: the levels, in the order to run them.
        steps: the number of steps at each level.
        base_step: the base step size.
        schedule: the schedule, on the device of x.
        generator: the random generator, on the device of x.
        noise: whether each step adds fresh noise.

    Returns:
        The points after the last step, of the shape of x.
    """
    raise NotImplementedError("Task 5: implement annealed_langevin")
