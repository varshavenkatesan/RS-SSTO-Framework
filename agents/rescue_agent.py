"""
Rescue Agent Module
===================
Simulates a rescue team member navigating the disaster zone to reach high-priority victims.
"""

from __future__ import annotations
import numpy as np
from utils.math_utils import distance, clamp_speed, unit_vector

class RescueAgent:
    def __init__(self, start_pos: np.ndarray, env):
        self.pos = np.array(start_pos, dtype=float)
        self.vel = np.zeros(2, dtype=float)
        self.max_speed = 3.5  # Rescuers are slightly faster
        self.target_agent = None
        self.env = env
        self.radius = 5.0
        self.evacuated = False
        
    def step(self, agents: list):
        # 1. Find highest priority target
        best_score = -1.0
        best_target = None
        for a in agents:
            if not a.evacuated and getattr(a, 'rescue_score', 0.0) > best_score:
                best_score = a.rescue_score
                best_target = a
                    
        self.target_agent = best_target
        
        if not self.target_agent:
            self.vel *= 0.8  # slow down if no target
            self.pos += self.vel
            return

        # 2. Move towards target
        target_pos = self.target_agent.pos
        dist_to_target = distance(self.pos, target_pos)
        
        if dist_to_target < 10.0:
            # Reached target, slow down
            self.vel *= 0.5
            self.pos += self.vel
            return
            
        goal_dir = unit_vector(self.pos, target_pos)
        base_force = goal_dir * 3.0
        
        # 3. Obstacle avoidance
        obs_force = np.zeros(2)
        for obs in self.env.obstacles:
            nearest = obs.nearest_point(self.pos)
            diff = self.pos - nearest
            d = float(np.linalg.norm(diff))
            if 0 < d < 40:
                n_hat = diff / d
                obs_force += n_hat * (40 - d) * 0.3
                tangent = np.array([-n_hat[1], n_hat[0]])
                goal_alignment = np.dot(tangent, goal_dir)
                obs_force += tangent * goal_alignment * 1.5
                
        # 4. Agent avoidance (don't trample victims)
        agent_force = np.zeros(2)
        for a in agents:
            if a == self.target_agent or a.evacuated:
                continue
            adiff = self.pos - a.pos
            adist = float(np.linalg.norm(adiff))
            if 0 < adist < 15.0:
                n_hat = adiff / adist
                agent_force += n_hat * (15.0 - adist) * 0.5

        # Combine
        combined_vel = base_force + obs_force + agent_force
        self.vel = clamp_speed(self.vel + combined_vel * 0.5, self.max_speed)
        
        # 5. Update pos
        self.pos += self.vel
        self.pos[0] = np.clip(self.pos[0], 0, 800)
        self.pos[1] = np.clip(self.pos[1], 0, 600)
