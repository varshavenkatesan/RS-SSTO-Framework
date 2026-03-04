"""
Rescue Priority Module
======================
Assigns rescue priority to victims based on hazard risk and accessibility.
"""

from __future__ import annotations
import numpy as np
from utils.math_utils import distance

def compute_rescue_score(agent, env, local_panic: float) -> float:
    """
    Calculate rescue priority score (0.0 to 10.0+).
    Higher is more critical.
    - Close to hazard = high risk.
    - Far from exit = low accessibility.
    - High panic = needs urgent help.
    """
    if agent.evacuated:
        return 0.0

    # Risk from hazard
    dist_to_hazard = distance(agent.pos, env.hazard_pos)
    # If distance is small, risk is high. Max risk near 0 distance.
    risk_score = 0.0
    if dist_to_hazard < env.hazard_radius * 2.5:
        # Scale 0 to 5 based on proximity
        risk_score = 5.0 * max(0, 1.0 - dist_to_hazard / (env.hazard_radius * 2.5))
        
    # Accessibility (distance to exit) - further away = harder to reach = needs more help
    dist_to_exit = distance(agent.pos, env.exit.pos)
    access_score = (dist_to_exit / 800.0) * 3.0  # normalize somewhat, max ~3.0
    
    # Panic multiplier
    panic_score = local_panic * 2.0
    
    return risk_score + access_score + panic_score
