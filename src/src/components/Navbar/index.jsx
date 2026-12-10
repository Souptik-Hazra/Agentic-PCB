import pcbLogo from '../../assets/pcb-logo.svg';

const PAGES = [
  { key: 'Detection', label: 'Inspect', icon: '⚡' },
  { key: 'Dashboard', label: 'Analytics', icon: '📊' },
];

export default function Navbar({ activePage, onPageChange }) {
  return (
    <nav className="pcb-navbar">
      <div className="navbar-inner">
        <button
          type="button"
          className="navbar-brand"
          aria-label="Go to Inspect"
          onClick={() => onPageChange('Detection')}
        >
          <div className="brand-icon">
            <img src={pcbLogo} alt="PCBinspect logo" width="36" height="36" />
          </div>
          <div className="brand-text">
            <span className="brand-name">PCB<span className="brand-accent">inspect</span></span>
            <span className="brand-tagline">AI-Powered Defect Analysis</span>
          </div>
        </button>

        <div className="navbar-links">
          {PAGES.map((page) => (
            <button
              key={page.key}
              className={`nav-link ${activePage === page.key ? 'active' : ''}`}
              onClick={() => onPageChange(page.key)}
              aria-current={activePage === page.key ? 'page' : undefined}
            >
              <span className="nav-icon">{page.icon}</span>
              <span className="nav-label">{page.label}</span>
              {activePage === page.key && <div className="nav-indicator" />}
            </button>
          ))}
        </div>

      </div>
    </nav>
  );
}
