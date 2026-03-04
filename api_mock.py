"""
API Mock Module
===============
Simulates generating data for a mobile application by dropping JSON state to disk.
"""

import json
import os
import time

def dump_app_state(agents, rescue_agents, env, algo_name, frame, out_dir=None):
    if out_dir is None:
        # Default to the React dashboard public folder if it exists, else local output
        dashboard_public = os.path.join(os.path.dirname(__file__), "dashboard", "public")
        out_dir = dashboard_public if os.path.exists(dashboard_public) else "output"
        
    os.makedirs(out_dir, exist_ok=True)
    
    payload = {
        "timestamp": time.time(),
        "algorithm": algo_name,
        "frame": frame,
        "hazard_info": {
            "center": [float(env.hazard_pos[0]), float(env.hazard_pos[1])],
            "radius": float(env.hazard_radius)
        },
        "exits": [[float(ex.pos[0]), float(ex.pos[1])] for ex in env.exits],
        "victims": [],
        "rescue_teams": []
    }
    
    for a in agents:
        if not a.evacuated:
            payload["victims"].append({
                "pos": [float(a.pos[0]), float(a.pos[1])],
                "panic": float(getattr(a, "panic", 0.0)),
                "priority_score": float(getattr(a, "rescue_score", 0.0)),
                "health": float(getattr(a, "health", 100.0)),
                "profile": getattr(a, "profile", "Adult")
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
