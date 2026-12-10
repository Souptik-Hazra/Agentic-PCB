export default function LoadingBanner() {
  return (
    <div className="loading-banner">
      <div className="loading-circuit">
        <svg viewBox="0 0 400 24" className="loading-trace-svg">
          <line x1="0" y1="12" x2="400" y2="12" className="loading-trace-line" />
          <circle cx="50" cy="12" r="3" className="loading-node ln-1" />
          <circle cx="150" cy="12" r="3" className="loading-node ln-2" />
          <circle cx="250" cy="12" r="3" className="loading-node ln-3" />
          <circle cx="350" cy="12" r="3" className="loading-node ln-4" />
        </svg>
      </div>
      <span>Multi-agent inspection in progress…</span>
    </div>
  );
}
