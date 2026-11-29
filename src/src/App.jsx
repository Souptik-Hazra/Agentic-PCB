import React, { useState } from 'react';
import Dashboard from './views/Dashboard';
import Detection from './views/Detection';
import pcbLogo from './assets/pcb-logo.svg';

const PAGES = [
  { key: 'Detection', label: 'Inspect', icon: '⚡' },
  { key: 'Dashboard', label: 'Analytics', icon: '📊' },
];

export default function App() {
  const [activePage, setActivePage] = useState('Detection');

  return (
    <div className="pcb-app">
      {/* Circuit-trace animated background */}
      <div className="circuit-bg" aria-hidden="true">
        <svg className="circuit-svg" viewBox="0 0 1440 60" preserveAspectRatio="none">
          <path className="trace trace-1" d="M0 30 H200 L220 10 H400 L420 30 H600 L620 50 H800 L820 30 H1000 L1020 10 H1200 L1220 30 H1440" />
          <path className="trace trace-2" d="M0 50 H150 L170 30 H350 L370 50 H550 L570 10 H750 L770 50 H950 L970 30 H1150 L1170 50 H1440" />
          <circle className="node" cx="220" cy="10" r="3" />
          <circle className="node" cx="420" cy="30" r="3" />
          <circle className="node" cx="620" cy="50" r="3" />
          <circle className="node" cx="820" cy="30" r="3" />
          <circle className="node" cx="1020" cy="10" r="3" />
          <circle className="node" cx="1220" cy="30" r="3" />
        </svg>
      </div>

      {/* Top Navigation Bar */}
      <nav className="pcb-navbar">
        <div className="navbar-inner">
          {/* Brand / Logo */}
          <div className="navbar-brand" onClick={() => setActivePage('Detection')}>
            <div className="brand-icon">
              <img src={pcbLogo} alt="PCBinspect logo" width="36" height="36" />
            </div>
            <div className="brand-text">
              <span className="brand-name">PCB<span className="brand-accent">inspect</span></span>
              <span className="brand-tagline">AI-Powered Defect Analysis</span>
            </div>
          </div>

          {/* Navigation Links */}
          <div className="navbar-links">
            {PAGES.map((page) => (
              <button
                key={page.key}
                className={`nav-link ${activePage === page.key ? 'active' : ''}`}
                onClick={() => setActivePage(page.key)}
              >
                <span className="nav-icon">{page.icon}</span>
                <span className="nav-label">{page.label}</span>
                {activePage === page.key && <div className="nav-indicator" />}
              </button>
            ))}
          </div>

          {/* Right side info */}
          <div className="navbar-meta">
            <span className="meta-badge">v1.0</span>
            <span className="meta-chip">SwinV2 + FRCNN</span>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="pcb-main">
        <div className="main-container">
          {activePage === 'Dashboard' && <Dashboard />}
          {activePage === 'Detection' && <Detection />}
        </div>
      </main>

      {/* Footer */}
      <footer className="pcb-footer">
        <div className="footer-inner">
          <div className="footer-trace" aria-hidden="true">
            <svg viewBox="0 0 1440 4" preserveAspectRatio="none">
              <line x1="0" y1="2" x2="1440" y2="2" stroke="rgba(0,229,170,0.15)" strokeWidth="1"/>
            </svg>
          </div>
          <span>PCB Inspection System</span>
          <span className="footer-dot">·</span>
          <span>Built with React &amp; Vite</span>
          <span className="footer-dot">·</span>
          <span>SwinV2-Tiny Backbone</span>
        </div>
      </footer>
    </div>
  );
}
