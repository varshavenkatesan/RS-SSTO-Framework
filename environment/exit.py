"""
Exit Module
===========
Represents the evacuation exit point.
"""

import numpy as np
from sim_config import EXIT_POSITIONS, EXIT_RADIUS


class Exit:
    """Single exit point on the map."""

    def __init__(self, pos: tuple[float, float]):
        self.pos    = np.array(pos, dtype=float)
        self.radius = EXIT_RADIUS

    def contains(self, point: np.ndarray) -> bool:
        return float(np.linalg.norm(point - self.pos)) < self.radius
