"""
Denoising diffusion: the noisy image at any level, the loss, and the step back.

This module follows the Lecture 3 notes. Three functions are left for you to
write: the noisy image at any level, the loss of DDPM, and one step of
ancestral sampling. The notebook attaches your versions to this module in
place of the stubs, so the supplied training loop and sampling loop below call
your code. Each function is graded on its own: the loop calls the module's
version of each function, which the grader can set to the course's version.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

import torch

from cs687.schedule import Schedule


# ----------------------------------------------------------------------
# Task 1: the noisy image at any level
# ----------------------------------------------------------------------
def noisy_at_level(
    x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor, schedule: Schedule
) -> torch.Tensor:
    """The noisy version of each clean row at its own level, in one draw.

    The notes' formula for the noisy image at any level: the clean image scaled
    down by the square root of alpha_bar_t, plus the noise scaled by the square
    root of 1 - alpha_bar_t.

    Args:
        x0: shape (B, ...), a batch of clean data, the batch on the first axis:
            (B, 2) for the two clusters, (B, 1, 28, 28) for digits.
        t: shape (B,), a long tensor of levels from 0 to T, one per row.
        eps: the shape of x0, standard Gaussian numbers.
        schedule: the schedule, on the device of x0.

    Returns:
        A tensor of the shape of x0, whose row i is at level t[i].

    The schedule's numbers for the batch, schedule.alpha_bar[t], have shape
    (B,). Give them one trailing axis of size one for every axis of x0 after
    the first, for example with reshape, so that each multiplies its own row.
    """
    raise NotImplementedError("Task 1: implement noisy_at_level")


# ----------------------------------------------------------------------
# Task 2: the loss of DDPM
# ----------------------------------------------------------------------
def noise_prediction_loss(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    schedule: Schedule,
    generator: torch.Generator,
) -> torch.Tensor:
    """The squared error between the added noise and the noise the model finds, on one batch.

    The notes' algorithm "train a diffusion model", steps 2 to 5. The draws
    are made in this order, so that a seeded run gives the same numbers as the
    course's:

    1. One level per row, uniformly from 1 to T with both ends included, with
       torch.randint, generator=generator and device=x0.device. The upper
       bound of torch.randint is excluded.
    2. Then one standard Gaussian vector of the shape of x0, with torch.randn,
       the same generator and device=x0.device.

    Form the noisy batch with diffusion.noisy_at_level, the module's version
    (import the module with `from cs687 import diffusion`), call the model as
    model(x_t, t), and compare its prediction with the same noise that made
    x_t.

    Args:
        model: a network called as model(x_t, t), returning a tensor of x_t's shape.
        x0: shape (B, ...), a batch of clean data.
        schedule: the schedule, on the device of x0.
        generator: the random generator, on the device of x0.

    Returns:
        The mean of the squared differences over every number of the batch, a
        tensor with one value that keeps its gradient. A model that predicts
        zeros scores about 1.
    """
    raise NotImplementedError("Task 2: implement noise_prediction_loss")


# ----------------------------------------------------------------------
# Task 3: one step of ancestral sampling
# ----------------------------------------------------------------------
def ancestral_step(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_t: torch.Tensor,
    t: int,
    schedule: Schedule,
    generator: torch.Generator,
) -> torch.Tensor:
    """One step back, from level t to level t - 1, with the predicted noise.

    The notes' step of ancestral sampling: remove a small part of the
    predicted noise from the current image, divide by the square root of
    alpha_t to undo the scaling down of the noising step, and add a little fresh
    noise of variance beta_tilde_t, which is not stored in the schedule and is
    computed from the notes' formula. At the last step, t = 1, no noise is
    added, and the result is the estimate of the clean image.

    Two details are fixed, so that a seeded run gives the same samples as the
    course's:

    1. Call the model once, as model(x_t, levels), with levels a long tensor
       of B copies of t on the device of x_t.
    2. If t > 1, draw one standard Gaussian vector of the shape of x_t with
       torch.randn, generator=generator and device=x_t.device. If t = 1, draw
       nothing.

    Args:
        model: a network called as model(x_t, levels).
        x_t: shape (B, ...), a batch at level t, every row at the same level.
        t: a Python integer from 1 to T.
        schedule: the schedule, on the device of x_t.
        generator: the random generator, on the device of x_t.

    Returns:
        The batch at level t - 1, of the shape of x_t.

    The supplied loop `sample` runs under torch.no_grad(), so the step needs
    none of its own.
    """
    raise NotImplementedError("Task 3: implement ancestral_step")


# ----------------------------------------------------------------------
# Supplied: the training loop
# ----------------------------------------------------------------------
def train_run(
    model: torch.nn.Module,
    draw_batch: Callable[[int, torch.Generator], torch.Tensor],
    schedule: Schedule,
    steps: int,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
    checkpoint_path: str | Path | None = None,
    print_every: int = 500,
    shortened_by_grader: bool = False,
) -> list[float]:
    """The notes' algorithm "train a diffusion model", with Adam.

    Each step draws a batch with draw_batch(batch_size, generator), computes
    the module's noise_prediction_loss, and takes one step of the optimizer.
    It returns the loss of every step.

    With a checkpoint path, the trained parameters and the curve are saved at
    the end, and a later call with the same number of steps restores them in
    place of training again, so that a rerun of the notebook does not repeat a
    long run. When shortened_by_grader is true, the environment variable
    CS687_TRAINING_STEPS, which the grader sets, replaces the number of steps.
    """
    if shortened_by_grader and "CS687_TRAINING_STEPS" in os.environ:
        steps = int(os.environ["CS687_TRAINING_STEPS"])
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.is_file():
            saved = torch.load(checkpoint_path, map_location=schedule.device)
            if saved["steps"] == steps:
                model.load_state_dict(saved["model"])
                print(f"restored the finished run of {steps} steps from {checkpoint_path}, "
                      f"which took {saved['seconds']:.0f} s")
                return saved["curve"]

    from cs687 import diffusion

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    curve = []
    started = time.time()
    for step in range(1, steps + 1):
        x0 = draw_batch(batch_size, generator)
        loss = diffusion.noise_prediction_loss(model, x0, schedule, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        curve.append(loss.item())
        if step % print_every == 0 or step == steps:
            recent = sum(curve[-print_every:]) / len(curve[-print_every:])
            print(f"step {step:6d}   mean loss of the last {min(print_every, step)} steps {recent:.4f}   "
                  f"{time.time() - started:6.0f} s")
    model.eval()
    seconds = time.time() - started
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "curve": curve, "steps": steps, "seconds": seconds},
                   checkpoint_path)
    return curve


# ----------------------------------------------------------------------
# Supplied: the sampling loop
# ----------------------------------------------------------------------
class CountedCalls:
    """A network wrapped so that its calls are counted."""

    def __init__(self, model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
        self.model = model
        self.calls = 0

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.model(x, t)


@torch.no_grad()
def sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    schedule: Schedule,
    n: int,
    shape: tuple[int, ...],
    generator: torch.Generator,
    keep_levels: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[int, torch.Tensor], int]:
    """The notes' algorithm "sample from a trained diffusion model".

    It draws x_T as n standard Gaussian vectors of the given shape from the
    generator, then calls the module's ancestral_step from level T down to 1.

    Returns:
        The n samples at level 0; the batch at each level of keep_levels, from
        T down to 0; and the number of calls of the network.
    """
    from cs687 import diffusion

    counted = CountedCalls(model)
    x = torch.randn((n, *shape), generator=generator, device=generator.device)
    kept = {schedule.T: x.clone()} if schedule.T in keep_levels else {}
    for t in range(schedule.T, 0, -1):
        x = diffusion.ancestral_step(counted, x, t, schedule, generator)
        if t - 1 in keep_levels:
            kept[t - 1] = x.clone()
    return x, kept, counted.calls
