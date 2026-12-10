export default function Footer() {
  return (
    <footer className="pcb-footer">
      <div className="footer-inner">
        <div className="footer-trace" aria-hidden="true">
          <svg viewBox="0 0 1440 4" preserveAspectRatio="none">
            <line x1="0" y1="2" x2="1440" y2="2" stroke="rgba(0,229,170,0.15)" strokeWidth="1" />
          </svg>
        </div>
        <span>PCB Inspection System</span>
        <span className="footer-dot">·</span>
        <span>Built with React &amp; Vite</span>
        <span className="footer-dot">·</span>
        <span>SwinV2-Tiny Backbone</span>
      </div>
    </footer>
  );
}
