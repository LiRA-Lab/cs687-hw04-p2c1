"""CS 687 Homework 4: denoising diffusion, the score and Langevin dynamics."""

# Check the documented minimum before importing the course modules.
import sys as _sys

if _sys.version_info < (3, 10):
    raise RuntimeError(
        "This repository requires Python 3.10 or later. "
        "The current interpreter is "
        + ".".join(str(_part) for _part in _sys.version_info[:3])
        + f" at {_sys.executable}."
    )

from cs687.schedule import Schedule
from cs687.networks import level_vector, ToyNoisePredictor, SmallUNet
from cs687.toy import (
    CENTRES,
    SD,
    sample_clusters,
    start_in_right_cluster,
    ExactNoisePredictor,
    exact_score,
    cluster_statistics,
)
from cs687.digits import load_training_digits
from cs687.diffusion import (
    noisy_at_level,
    noise_prediction_loss,
    ancestral_step,
    train_run,
    sample,
)
from cs687.score import score_from_noise, annealed_langevin

__all__ = [
    "Schedule",
    "level_vector",
    "ToyNoisePredictor",
    "SmallUNet",
    "CENTRES",
    "SD",
    "sample_clusters",
    "start_in_right_cluster",
    "ExactNoisePredictor",
    "exact_score",
    "cluster_statistics",
    "load_training_digits",
    "noisy_at_level",
    "noise_prediction_loss",
    "ancestral_step",
    "train_run",
    "sample",
    "score_from_noise",
    "annealed_langevin",
]
