"""
The two clusters: the running example of the diffusion lectures.

Points in two dimensions, half from each of two Gaussians with a standard
deviation of 0.5 in both coordinates, centred at (-2, 0) and (2, 0). Their
density can be written down at every noise level, so two things a trained
network only estimates can be computed exactly here: the best possible noise
prediction, which is the conditional mean of the noise given the noisy point,
and the score of the noisy data. This module is supplied complete.

The three statistics at the end are the measure of quality of Project 2. Both
checkpoints compute them with this function, unchanged.
"""

from __future__ import annotations

import torch

from cs687.schedule import Schedule

CENTRES = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
SD = 0.5


def sample_clusters(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """n points of the two clusters, shape (n, 2), each cluster chosen with probability one half."""
    which = torch.randint(0, 2, (n,), generator=generator)
    return CENTRES[which] + SD * torch.randn(n, 2, generator=generator)


def start_in_right_cluster(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """n clean points of the right-hand cluster alone, shape (n, 2)."""
    return CENTRES[1] + SD * torch.randn(n, 2, generator=generator)


def _levels(t: torch.Tensor | int, n: int) -> torch.Tensor:
    if isinstance(t, int):
        return torch.full((n,), t, dtype=torch.long)
    return t.to("cpu").long()


def _noisy_cluster(t: torch.Tensor, schedule: Schedule):
    """The scale of the centres and the variance of each noisy cluster, per row, in double precision."""
    alpha_bar = schedule.alpha_bar.to("cpu").double()[t][:, None]
    return alpha_bar, alpha_bar * SD ** 2 + 1 - alpha_bar


class ExactNoisePredictor:
    """The best possible noise prediction for the two clusters, used as a network.

    Called as model(x, t) like a trained network, it returns the conditional
    mean of the noise given the noisy point, E[eps | x_t], computed from the
    density of the noisy clusters. A regression on the noise can at best learn
    this function, so its expected loss is the floor of every network's
    expected loss.
    """

    def __init__(self, schedule: Schedule):
        self.schedule = schedule

    def __call__(self, x: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        device, dtype = x.device, x.dtype
        x = x.detach().to("cpu").double()
        t = _levels(t, len(x))
        alpha_bar, variance = _noisy_cluster(t, self.schedule)
        centres = CENTRES.double()
        # The probability that each cluster produced the point, from the two noisy densities.
        logits = torch.stack(
            [-((x - alpha_bar.sqrt() * c) ** 2).sum(1) / (2 * variance[:, 0]) for c in centres], dim=1
        )
        weights = torch.softmax(logits, dim=1)
        # The conditional mean of the clean point, within each cluster and then averaged.
        gain = alpha_bar.sqrt() * SD ** 2 / variance
        clean = sum(
            weights[:, k:k + 1] * (centres[k] + gain * (x - alpha_bar.sqrt() * centres[k]))
            for k in range(2)
        )
        noise = (x - alpha_bar.sqrt() * clean) / (1 - alpha_bar).sqrt()
        return noise.to(device=device, dtype=dtype)


def log_density(x: torch.Tensor, t: torch.Tensor, schedule: Schedule) -> torch.Tensor:
    """The logarithm of the density of the noisy clusters at level t, one value per row."""
    alpha_bar, variance = _noisy_cluster(t, schedule)
    parts = torch.stack(
        [-((x - alpha_bar.sqrt() * c) ** 2).sum(1) / (2 * variance[:, 0]) for c in CENTRES.double()], dim=1
    )
    return torch.logsumexp(parts, dim=1) - torch.log(2 * torch.pi * variance[:, 0]) - torch.log(torch.tensor(2.0))


def exact_score(x: torch.Tensor, t: torch.Tensor | int, schedule: Schedule) -> torch.Tensor:
    """The score of the noisy clusters, the gradient of the log-density with respect to the point.

    It is computed from the density alone, by automatic differentiation, and
    never uses a noise prediction.
    """
    device, dtype = x.device, x.dtype
    point = x.detach().to("cpu").double().requires_grad_(True)
    t = _levels(t, len(point))
    with torch.enable_grad():
        (gradient,) = torch.autograd.grad(log_density(point, t, schedule).sum(), point)
    return gradient.to(device=device, dtype=dtype)


def cluster_statistics(x: torch.Tensor) -> dict[str, float]:
    """The three statistics of a set of samples of the two clusters.

    share_right: the share of the samples whose first coordinate is positive, 0.5 for the data.
    mean_distance: the average distance of the first coordinate from zero, about 2 for the data.
    spread_within: the standard deviation of the first coordinate around the mean of its own
        half, pooled over the two halves, about 0.5 for the data.
    """
    first = x[:, 0].detach().to("cpu").double()
    right = first > 0
    deviations = torch.cat([first[right] - first[right].mean(), first[~right] - first[~right].mean()])
    return {
        "share_right": right.double().mean().item(),
        "mean_distance": first.abs().mean().item(),
        "spread_within": deviations.pow(2).mean().sqrt().item(),
    }
