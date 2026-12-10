export default function CircuitBackground() {
  return (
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
  );
}
