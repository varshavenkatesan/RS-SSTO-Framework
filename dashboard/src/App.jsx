import React, { useState, useEffect } from 'react';

function App() {
  const [state, setState] = useState(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const res = await fetch('/app_state.json');
        if (!res.ok) throw new Error('No state file');
        const data = await res.json();
        setState(data);
        setError(false);
      } catch (err) {
        setError(true);
      }
    };

    const interval = setInterval(fetchData, 500);
    return () => clearInterval(interval);
  }, []);

  if (!state) {
    return (
      <div style={{ display: 'flex', height: '100vh', alignItems: 'center', justifyContent: 'center' }}>
        <p>{error ? "Waiting for Simulation to Start..." : "Loading Advanced Dashboard..."}</p>
      </div>
    );
  }

  const { victims, rescue_teams, hazard_info, exits, algorithm, frame } = state;
  const avgPanic = victims.length > 0 ? (victims.reduce((acc, v) => acc + v.panic, 0) / victims.length).toFixed(2) : 0;
  const avgHealth = victims.length > 0 ? (victims.reduce((acc, v) => acc + v.health, 0) / victims.length).toFixed(1) : 100;

  const profiles = victims.reduce((acc, v) => {
    acc[v.profile] = (acc[v.profile] || 0) + 1;
    return acc;
  }, {});

  return (
    <div className="dashboard-container">
      <div className="sidebar">
        <div className="header">
          <h1>Rescue Command</h1>
          <div className="status-badge">LIVE</div>
        </div>

        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-label">ALGORITHM</div>
            <div className="stat-value" style={{ color: '#58a6ff' }}>{algorithm}</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">AVG PANIC</div>
            <div className="stat-value" style={{ color: avgPanic > 0.5 ? '#f85149' : '#3fb950' }}>{avgPanic}</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">AVG HEALTH</div>
            <div className="stat-value" style={{ color: avgHealth < 80 ? '#f85149' : '#3fb950' }}>{avgHealth}%</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">VICTIM PROFILES</div>
            <div style={{ fontSize: '13px', marginTop: '8px' }}>
               Adults: {profiles.Adult || 0} | Elderly: {profiles.Elderly || 0} | Children: {profiles.Child || 0}
            </div>
          </div>
        </div>

        <div className="legend">
          <div className="legend-item">
            <div className="dot" style={{ background: '#58a6ff' }}></div>
            <span>Calm Agent</span>
          </div>
          <div className="legend-item">
            <div className="dot" style={{ background: '#f85149' }}></div>
            <span>Panicked Agent</span>
          </div>
          <div className="legend-item">
            <div className="dot" style={{ background: '#2ea043', border: '1px solid white' }}></div>
            <span>Rescue Team</span>
          </div>
          <div className="legend-item">
            <div className="dot" style={{ border: '2px solid red', width: '10px', height: '10px' }}></div>
            <span>High Priority Victim</span>
          </div>
        </div>
      </div>

      <div className="main-view">
        <div className="header">
          <h2 style={{ fontSize: '14px', color: '#8b949e' }}>REAL-TIME SPATIAL FEEDS — FRAME {frame}</h2>
        </div>
        
        <div className="simulation-map">
          {/* Hazard */}
          <div 
            className="hazard-circle hazard-pulse"
            style={{ 
              left: `${hazard_info.center[0]}px`, 
              top: `${hazard_info.center[1]}px`,
              width: `${hazard_info.radius * 2}px`,
              height: `${hazard_info.radius * 2}px`
            }}
          />

          {/* Exits */}
          {exits.map((ex, i) => (
            <div 
              key={i}
              className="exit-rect"
              style={{ 
                left: `${ex[0]}px`, 
                top: `${ex[1]}px`,
                width: '12px',
                height: '40px'
              }}
            />
          ))}

          {/* Victims */}
          {victims.map((v, i) => {
            const r = Math.min(255, 30 + v.panic * 225);
            const g = Math.max(0, 144 - v.panic * 144);
            const b = Math.max(0, 255 - v.panic * 255);
            
            return (
              <div 
                key={i}
                className={`victim-dot ${v.priority_score > 6 ? 'high-priority' : ''}`}
                style={{ 
                  left: `${v.pos[0]}px`, 
                  top: `${v.pos[1]}px`,
                  backgroundColor: `rgb(${r}, ${g}, ${b})`
                }}
              />
            );
          })}

          {/* Rescue Teams */}
          {rescue_teams.map((rt, i) => (
            <div 
              key={i}
              className="rescue-team"
              style={{ 
                left: `${rt.pos[0]}px`, 
                top: `${rt.pos[1]}px`
              }}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

export default App;
