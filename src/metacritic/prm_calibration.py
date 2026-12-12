"""Temperature-scaled PRM calibration and ensemble disagreement filtering."""

from typing import Sequence, Tuple
import math


def temperature_scale(logit: float, temperature: float = 1.35) -> float:
    scaled = logit / max(temperature, 1e-4)
    return 1.0 / (1.0 + math.exp(-scaled))


def ensemble_accept(probs: Sequence[float], max_std: float = 0.12) -> Tuple[bool, float]:
    """Reject PRM step labels when ensemble heads exhibit high epistemic disagreement."""
    if not probs:
        return False, 0.0
    mean_p = sum(probs) / len(probs)
    std_p = math.sqrt(sum((p - mean_p) ** 2 for p in probs) / len(probs))
    return std_p <= max_std, mean_p
