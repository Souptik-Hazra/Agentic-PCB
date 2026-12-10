import './index.css';

export default function ThresholdControl({ threshold, onThresholdChange, disabled }) {
  return (
    <details className="threshold-control">
      <summary
        className={`threshold-trigger${disabled ? ' disabled' : ''}`}
        aria-label={`Set detection threshold, currently ${Math.round(threshold * 100)} percent`}
        aria-controls="threshold-panel"
        onClick={(event) => {
          if (disabled) event.preventDefault();
        }}
      >
        <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M4 6h5m4 0h7M4 12h9m4 0h3M4 18h3m4 0h9" />
          <circle cx="11" cy="6" r="2" />
          <circle cx="15" cy="12" r="2" />
          <circle cx="9" cy="18" r="2" />
        </svg>
        <span>Threshold</span>
        <strong>{Math.round(threshold * 100)}%</strong>
      </summary>
      <div className="threshold-panel" id="threshold-panel">
        <div className="threshold-panel-heading">
          <label htmlFor="detection-threshold">Confidence score</label>
          <output htmlFor="detection-threshold">{threshold.toFixed(2)}</output>
        </div>
        <input
          id="detection-threshold"
          className="threshold-slider"
          type="range"
          min="0.05"
          max="1"
          step="0.05"
          value={threshold}
          disabled={disabled}
          onChange={(event) => onThresholdChange(Number(event.target.value))}
        />
        <div className="threshold-slider-hints">
          <span>More detections</span>
          <span>Higher confidence</span>
        </div>
      </div>
    </details>
  );
}
