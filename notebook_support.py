"""Operational helpers used by the Homework 4 student notebook.

The notebook keeps the assessed code and the demonstrations visible. This
module holds only the setup, the checks of the guided calculations, the
plots, and the running of the public tests, none of which students are asked
to write.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable


def prepare_notebook(repo_root: Path) -> Path:
    """Enter the repository, install its requirements, and make it importable."""
    repo_root = repo_root.resolve()
    required = (repo_root / "cs687", repo_root / "tests", repo_root / "requirements.txt")
    if not required[0].is_dir() or not required[1].is_dir() or not required[2].is_file():
        raise RuntimeError(
            "The notebook setup did not locate a Homework 4 repository containing "
            "cs687/, tests/, and requirements.txt."
        )

    os.chdir(repo_root)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        check=True,
    )
    root_text = str(repo_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    print("ready")
    return repo_root


def pick_device() -> "torch.device":
    """A CUDA device when the runtime has one, then a Mac's GPU, otherwise the processor."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _is_incomplete(function: Callable[..., object]) -> bool:
    """Return whether an answer still contains its supplied placeholder."""
    return "NotImplementedError" in function.__code__.co_names


def _close(value: object, expected: float, tolerance: float) -> bool:
    try:
        return abs(float(value) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def _triple(value: object) -> tuple[float, float, float] | None:
    try:
        a, b, c = value  # type: ignore[misc]
        return float(a), float(b), float(c)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------
# Checks of the four guided calculations
# ----------------------------------------------------------------------

def check_level_300(schedule, alpha_bar_300: object, scale_300: object, centre_300: object, sd_300: object) -> None:
    """Check the schedule and the two clusters at level 300."""
    alpha_bar = schedule.alpha_bar[300].item()
    if not _close(alpha_bar_300, alpha_bar, 1e-4):
        raise AssertionError("alpha_bar_300 is the entry of schedule.alpha_bar at index 300.")
    if not _close(scale_300, math.sqrt(alpha_bar), 1e-4):
        raise AssertionError(
            "The noisy image at level t is the clean image times the square root of alpha_bar_t plus noise, "
            "so the clean data is scaled by that square root."
        )
    if not _close(centre_300, 2 * math.sqrt(alpha_bar), 1e-3):
        raise AssertionError(
            "The centre of the right-hand cluster is the clean centre, at 2 on the first axis, scaled like "
            "every clean point."
        )
    if not _close(sd_300, math.sqrt(alpha_bar * 0.25 + 1 - alpha_bar), 1e-3):
        raise AssertionError(
            "A noisy point is the scaled clean point plus scaled noise, two independent parts whose "
            "variances add. A cluster has variance 0.25 in each coordinate before it is scaled; the "
            "standard deviation is the square root of the sum."
        )
    print("The schedule and the two clusters at level 300 match.")


def check_line(
    mean_half: object, spread_half: object, floor_half: object,
    mean_hundredth: object, spread_hundredth: object, floor_hundredth: object,
) -> None:
    """Check the conditional mean, the spread and the floor in noise units on the line."""
    for name, mean, spread, floor, alpha_bar in [
        ("half", mean_half, spread_half, floor_half, 0.5),
        ("hundredth", mean_hundredth, spread_hundredth, floor_hundredth, 0.01),
    ]:
        exact = math.tanh(math.sqrt(alpha_bar) * 1.0 / (1 - alpha_bar))
        if not _close(mean, exact, 1e-3):
            raise AssertionError(
                f"mean_{name}: the conditional mean of the clean value is the hyperbolic tangent of the notes, "
                f"at the noisy value 1.0 and alpha_bar_t = {alpha_bar}."
            )
        if not _close(spread, 1 - exact ** 2, 1e-3):
            raise AssertionError(
                f"spread_{name}: the clean value is +1 or -1, with the probabilities (1 + m) / 2 and "
                "(1 - m) / 2 for the mean m; the spread is the average squared distance of the two values "
                "from m, each weighted by its probability."
            )
        if not _close(floor, alpha_bar / (1 - alpha_bar) * (1 - exact ** 2), 1e-3):
            raise AssertionError(
                f"floor_{name}: the floor in the units of the noise loss is the spread of the added noise "
                f"given the noisy value 1.0, at alpha_bar_t = {alpha_bar}."
            )
    print("The means, the spreads and the floors on the line match.")


def check_weights(schedule, weights_1: object, weights_2: object, weights_1000: object) -> None:
    """Check gamma_t, delta_t and beta_tilde_t at the levels 1, 2 and 1000, in double precision."""
    schedule = schedule.double()

    def exact(t: int) -> tuple[float, float, float]:
        beta = schedule.beta[t].item()
        alpha = schedule.alpha[t].item()
        alpha_bar = schedule.alpha_bar[t].item()
        previous = schedule.alpha_bar[t - 1].item()
        return (
            math.sqrt(previous) * beta / (1 - alpha_bar),
            math.sqrt(alpha) * (1 - previous) / (1 - alpha_bar),
            (1 - previous) / (1 - alpha_bar) * beta,
        )

    for t, given in [(1, weights_1), (2, weights_2), (1000, weights_1000)]:
        values = _triple(given)
        if values is None:
            raise AssertionError(f"weights_{t} must be three numbers, (gamma, delta, beta_tilde).")
        expected = exact(t)
        for name, value, target, tolerance in zip(
            ("gamma", "delta", "beta_tilde"), values, expected, (1e-4, 1e-4, 1e-7)
        ):
            if abs(value - target) > tolerance:
                raise AssertionError(
                    f"{name} at t = {t} does not match the notes' formula, with the numbers of exact_schedule, "
                    "the copy of the schedule in double precision."
                )
    print("The weights of the step back at the levels 1, 2 and 1000 match.")


def check_langevin_balance(
    factor_small_step: object, balance_small_step: object,
    factor_large_step: object, balance_large_step: object,
) -> None:
    """Check the factor of one Langevin step and the balance variance on one Gaussian."""
    s2 = 0.25
    for name, factor, balance, h in [
        ("small_step", factor_small_step, balance_small_step, 0.02),
        ("large_step", factor_large_step, balance_large_step, 0.2),
    ]:
        if not _close(factor, 1 - h / (2 * s2), 1e-6):
            raise AssertionError(
                f"factor_{name}: putting the score -x / s^2 into the update gives the factor in front of x, "
                f"at h = {h} and s^2 = 0.25."
            )
        if not _close(balance, s2 / (1 - h / (4 * s2)), 1e-5):
            raise AssertionError(
                f"balance_{name}: the variance at which the cloud stops changing is the notes' "
                f"s^2 / (1 - h / 4 s^2), at h = {h}."
            )
    print("The factors and the balance variances match.")


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

LEFT_COLOUR = "#2a6f97"
RIGHT_COLOUR = "#c8553d"


def plot_points(panels: list[tuple], limit: float = 4.0) -> None:
    """Draw sets of points of the two clusters side by side.

    Each panel is (title, points) or (title, points, right), where right is a
    boolean tensor that colours each point by the cluster it began in.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.2), squeeze=False)
    for axis, panel in zip(axes[0], panels):
        title, points = panel[0], panel[1].detach().cpu()
        if len(panel) > 2:
            right = panel[2].cpu()
            axis.scatter(points[~right, 0], points[~right, 1], s=3, alpha=0.5, color=LEFT_COLOUR)
            axis.scatter(points[right, 0], points[right, 1], s=3, alpha=0.5, color=RIGHT_COLOUR)
        else:
            axis.scatter(points[:, 0], points[:, 1], s=3, alpha=0.5, color="#333333")
        axis.set_title(title, fontsize=10)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    plt.show()


def plot_loss_against_floor(curve: list[float], floor: float, window: int = 100) -> None:
    """Draw the loss of every step, its running mean, and the floor."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(range(1, len(curve) + 1), curve, color="#9db4c0", linewidth=0.6, label="loss of each step")
    if len(curve) >= window:
        running = [sum(curve[i - window:i]) / window for i in range(window, len(curve) + 1)]
        axis.plot(range(window, len(curve) + 1), running, color="#1f3b73", label=f"mean of the last {window} steps")
    axis.axhline(floor, color=RIGHT_COLOUR, linestyle="--", linewidth=1.2, label=f"floor, the exact prediction: {floor:.3f}")
    axis.set_xlabel("step")
    axis.set_ylabel("loss")
    axis.set_ylim(0, max(1.2, floor * 1.5))
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    plt.show()


def plot_digits(kept: dict, levels: list[int], count: int) -> None:
    """Draw the first `count` digits at each of the given levels, one row per digit."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(count, len(levels), figsize=(1.1 * len(levels), 1.1 * count), squeeze=False)
    for column, level in enumerate(levels):
        images = kept[level][:count, 0].detach().float().cpu().clamp(-1, 1)
        for row in range(count):
            axis = axes[row][column]
            axis.imshow(images[row], cmap="gray", vmin=-1, vmax=1)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(f"level {level}", fontsize=8)
    figure.tight_layout()
    plt.show()


def plot_digit_row(images, title: str) -> None:
    """Draw a row of digits."""
    import matplotlib.pyplot as plt

    images = images[:, 0].detach().float().cpu()
    figure, axes = plt.subplots(1, len(images), figsize=(1.1 * len(images), 1.4))
    for axis, image in zip(axes, images):
        axis.imshow(image, cmap="gray", vmin=-1, vmax=1)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    plt.show()


def plot_score_fields(levels: list[int], exact: Callable, network: Callable) -> None:
    """Draw the exact score and the network's score of the two clusters on a grid, at each level.

    exact(x, t) and network(x, t) take points of shape (N, 2) and a level, and
    return scores of shape (N, 2). An arrow's length grows with the square root
    of the size of the score, up to a cap. The network's arrows are red where
    they differ from the exact score by more than a quarter of its length.
    """
    import matplotlib.pyplot as plt
    import torch

    side = torch.linspace(-3.6, 3.6, 19)
    grid = torch.stack(torch.meshgrid(side, side, indexing="xy"), dim=-1).reshape(-1, 2)
    figure, axes = plt.subplots(2, len(levels), figsize=(3.0 * len(levels), 6.0), squeeze=False)
    for column, level in enumerate(levels):
        true = exact(grid, level).detach().cpu()
        learned = network(grid, level).detach().cpu()
        wrong = ((learned - true).norm(dim=1) > 0.25 * true.norm(dim=1))
        for row, (field, name) in enumerate([(true, "exact"), (learned, "your network")]):
            size = field.norm(dim=1, keepdim=True).clamp_min(1e-9)
            shown = field / size * size.sqrt().clamp(max=3.0) * 0.12
            colours = [RIGHT_COLOUR if (row == 1 and w) else "#1f3b73" for w in wrong.tolist()]
            axis = axes[row][column]
            axis.quiver(grid[:, 0], grid[:, 1], shown[:, 0], shown[:, 1], color=colours,
                        angles="xy", scale_units="xy", scale=1, width=0.006)
            axis.set_title(f"{name}, level {level}", fontsize=9)
            axis.set_xlim(-4, 4)
            axis.set_ylim(-4, 4)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Attaching the answers and running the public tests
# ----------------------------------------------------------------------

def _run_pytest(path: str, failure_message: str) -> None:
    """Run one public-test target in the current notebook kernel."""
    import pytest

    # A test module imported by an earlier run would keep the earlier answer,
    # so the test modules are reloaded on every run.
    for name in list(sys.modules):
        if name.startswith("test_"):
            del sys.modules[name]

    result = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", path])
    if result != pytest.ExitCode.OK:
        raise AssertionError(failure_message)


def _attach(module_name: str, function: Callable[..., object]) -> None:
    """Make the notebook's function the one the package and its loops use."""
    import importlib
    import cs687

    module = importlib.import_module(f"cs687.{module_name}")
    setattr(module, function.__name__, function)
    setattr(cs687, function.__name__, function)


def _require_complete(pairs: list[tuple[str, Callable[..., object]]]) -> None:
    incomplete = [name for name, function in pairs if _is_incomplete(function)]
    if incomplete:
        raise AssertionError(
            "Complete and rerun these answer cells first: " + ", ".join(incomplete)
        )


_TASKS = {
    1: ("diffusion", "tests/test_noisy_at_level.py"),
    2: ("diffusion", "tests/test_loss.py"),
    3: ("diffusion", "tests/test_ancestral_step.py"),
    4: ("score", "tests/test_score.py"),
    5: ("score", "tests/test_langevin.py"),
}


def _run_task_tests(number: int, function: Callable[..., object], needs: dict[int, Callable[..., object]] | None = None) -> None:
    if _is_incomplete(function):
        raise AssertionError(
            f"Task {number} is still incomplete. Replace the NotImplementedError in the "
            f"answer-task-{number} cell, run that cell again, and rerun this check."
        )
    needs = needs or {}
    _require_complete([(f"Task {n}", f) for n, f in needs.items()])
    for n, f in needs.items():
        _attach(_TASKS[n][0], f)
    module_name, path = _TASKS[number]
    _attach(module_name, function)
    _run_pytest(path, f"Task {number} has not passed all public tests. Review the failures above.")
    print(f"Task {number} passed all public tests.")


def run_task1_tests(noisy_at_level: Callable[..., object]) -> None:
    """Attach the Task 1 answer and run its public tests."""
    _run_task_tests(1, noisy_at_level)


def run_task2_tests(noise_prediction_loss: Callable[..., object], noisy_at_level: Callable[..., object]) -> None:
    """Attach the Task 2 answer and run its public tests. Needs Task 1."""
    _run_task_tests(2, noise_prediction_loss, needs={1: noisy_at_level})


def run_task3_tests(ancestral_step: Callable[..., object]) -> None:
    """Attach the Task 3 answer and run its public tests."""
    _run_task_tests(3, ancestral_step)


def run_task4_tests(score_from_noise: Callable[..., object]) -> None:
    """Attach the Task 4 answer and run its public tests."""
    _run_task_tests(4, score_from_noise)


def run_task5_tests(annealed_langevin: Callable[..., object]) -> None:
    """Attach the Task 5 answer and run its public tests."""
    _run_task_tests(5, annealed_langevin)


def run_all_public_tests(
    noisy_at_level: Callable[..., object],
    noise_prediction_loss: Callable[..., object],
    ancestral_step: Callable[..., object],
    score_from_noise: Callable[..., object],
    annealed_langevin: Callable[..., object],
) -> None:
    """Attach all five answers and run the complete public test suite."""
    pairs = [
        ("Task 1", noisy_at_level),
        ("Task 2", noise_prediction_loss),
        ("Task 3", ancestral_step),
        ("Task 4", score_from_noise),
        ("Task 5", annealed_langevin),
    ]
    _require_complete(pairs)
    for number, (_, function) in enumerate(pairs, start=1):
        _attach(_TASKS[number][0], function)
    _run_pytest("tests", "One or more public tests failed. Review the failures above.")
    print("All 28 public tests passed.")
