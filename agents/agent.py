"""
Agent Module
============
Represents a single evacuating person in the simulation.
"""

from __future__ import annotations
import numpy as np
from utils.math_utils import distance, clamp_speed
from sim_config import AGENT_MAX_SPEED, EXIT_POSITIONS, EXIT_RADIUS


class Agent:
    """A single evacuee / victim."""

    __slots__ = (
        "pos", "vel", "panic", "goal", "evacuated",
        "mass", "max_speed", "radius",
        # PSO memory
        "pbest_pos", "pbest_dist",
        # Stuck detection
        "stuck_frames",
        # Added for Rescue Prioritization
        "rescue_score",
        # Added for Demographics/Health
        "health", "profile",
        # Added for Sensor Fusion
        "classification", "fusion_confidence",
    )

    def __init__(self, x: float, y: float):
        self.pos: np.ndarray      = np.array([x, y], dtype=float)
        self.vel: np.ndarray      = np.zeros(2, dtype=float)
        self.panic: float         = 0.0
        self.goal: np.ndarray     = np.array(EXIT_POSITIONS[0], dtype=float)  # Default goal, can be reassigned
        self.evacuated: bool      = False
        self.mass: float          = 1.0
        
        # Demographics
        self.health: float        = 100.0
        self.profile: str         = np.random.choice(["Adult", "Child", "Elderly"], p=[0.7, 0.15, 0.15])
        
        if self.profile == "Child":
            self.max_speed: float = AGENT_MAX_SPEED * 1.2
        elif self.profile == "Elderly":
            self.max_speed: float = AGENT_MAX_SPEED * 0.6
        else:
            self.max_speed: float = AGENT_MAX_SPEED
            
        self.radius: float        = 4.0
        self.stuck_frames: int    = 0
        
        # Sensor Fusion
        self.classification: str   = "Conscious"
        self.fusion_confidence: float = 0.9
        
        # PSO personal best
        self.pbest_pos: np.ndarray  = self.pos.copy()
        self.pbest_dist: float      = distance(self.pos, self.goal)

    # ── core interface ────────────────────────────────────────────────────
    def apply_force(self, force: np.ndarray, dt: float = 1.0) -> None:
        """Apply a force vector and update velocity (F = ma, a = F/m)."""
        acc = force / self.mass
        self.vel = self.vel + acc * dt
        self.vel = clamp_speed(self.vel, self.max_speed)

    def update_position(self, dt: float = 1.0) -> None:
        """Advance position by velocity × dt and check exit."""
        self.pos = self.pos + self.vel * dt

        # Boundary clamping
        self.pos[0] = np.clip(self.pos[0], 0, 800)
        self.pos[1] = np.clip(self.pos[1], 0, 600)

        if self.calculate_distance(self.goal) < EXIT_RADIUS:
            self.evacuated = True

        # Update PSO personal best
        if distance(self.pos, self.goal) < self.pbest_dist:
            self.pbest_dist = distance(self.pos, self.goal)
            self.pbest_pos = self.pos.copy()

    def calculate_distance(self, target: np.ndarray) -> float:
        """Euclidean distance to *target*."""
        return distance(self.pos, target)

    def reset(self, x: float, y: float) -> None:
        """Reset agent to a fresh starting state at (x, y)."""
        self.pos          = np.array([x, y], dtype=float)
        self.vel          = np.zeros(2, dtype=float)
        self.panic        = 0.0
        self.health       = 100.0
        self.goal         = np.array(EXIT_POSITIONS[0], dtype=float)
        self.evacuated    = False
        self.pbest_pos    = self.pos.copy()
        self.pbest_dist   = distance(self.pos, self.goal)
        self.stuck_frames = 0
