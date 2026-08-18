from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def binary_entropy(probability: float) -> float:
    value = min(max(float(probability), 0.0), 1.0)
    if value in (0.0, 1.0):
        return 0.0
    return -value * math.log(value, 2) - (1.0 - value) * math.log(1.0 - value, 2)


def fano_lower_bound(world_count: int, decoding_error: float) -> float:
    entropy = math.log(world_count, 2)
    bound = entropy - binary_entropy(decoding_error) - decoding_error * math.log(world_count - 1, 2)
    return max(0.0, float(bound))


def truth_table_rate_distortion(size: int, distortion: float) -> float:
    return float(size) * (1.0 - binary_entropy(distortion))


def simultaneous_bit_information_lower_bound(
    losses: Iterable[float], registered_points: int, alpha: float = 0.05,
) -> float:
    values = np.asarray(list(losses), dtype=np.float64)
    radius = math.sqrt(math.log(registered_points / alpha) / (2.0 * len(values)))
    upper = min(1.0, float(values.mean()) + radius)
    return 1.0 - binary_entropy(upper) if upper < 0.5 else 0.0
