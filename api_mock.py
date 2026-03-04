"""
API Mock Module
===============
Simulates generating data for a mobile application by dropping JSON state to disk.
"""

import json
import os
import time

def dump_app_state(agents, rescue_agents, env, algo_name, frame, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    
    payload = {
        "timestamp": time.time(),
        "algorithm": algo_name,
        "frame": frame,
        "hazard_info": {
            "center": [float(env.hazard_pos[0]), float(env.hazard_pos[1])],
            "radius": float(env.hazard_radius)
        },
        "victims": [],
        "rescue_teams": []
    }
    
    for a in agents:
        if not a.evacuated:
            payload["victims"].append({
                "pos": [float(a.pos[0]), float(a.pos[1])],
                "panic": float(getattr(a, "panic", 0.0)),
                "priority_score": float(getattr(a, "rescue_score", 0.0))
            })
            
    for ra in rescue_agents:
        target_pos = None
        if ra.target_agent:
            target_pos = [float(ra.target_agent.pos[0]), float(ra.target_agent.pos[1])]
        payload["rescue_teams"].append({
            "pos": [float(ra.pos[0]), float(ra.pos[1])],
            "target": target_pos
        })
        
    with open(os.path.join(out_dir, "app_state.json"), "w") as f:
        json.dump(payload, f, indent=2)
