"""
Sensor Fusion Module
====================
Simulates multi-sensor detection (Radar, Thermal, Drone) and classification.
Determines victim status and confidence levels.
"""

from __future__ import annotations
import numpy as np
import random

def fuse_sensors(agent, env) -> tuple[str, float]:
    """
    Simulate sensor fusion output for an agent.
    Returns (classification, confidence).
    Classification can be: Conscious, Unconscious, Trapped, or Deceased.
    """
    # Base confidence
    confidence = 0.7 + random.random() * 0.25
    
    # Classification logic based on health and proximity to hazard
    if agent.health <= 0:
        classification = "Deceased"
        confidence = 0.99
    elif agent.health < 30:
        classification = "Unconscious"
        confidence -= 0.1
    elif env.is_inside_hazard(agent.pos):
        classification = "Trapped"
        confidence -= 0.05
    else:
        classification = "Conscious"
        
    return classification, min(1.0, confidence)

def get_radar_noise(pos: np.ndarray, intensity: float = 2.0) -> np.ndarray:
    """Simulate radar measurement noise."""
    return pos + np.random.normal(0, intensity, size=2)
