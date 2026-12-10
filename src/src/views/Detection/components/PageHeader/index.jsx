import ThresholdControl from '../ThresholdControl';

export default function PageHeader({ threshold, onThresholdChange, disabled }) {
  return (
    <div className="page-hero">
      <div className="page-hero-copy">
        <h1 className="st-title">PCB Defect Detection</h1>
        <p className="st-caption">
          Upload a PCB image for AI-powered multi-agent defect inspection.
        </p>
      </div>
      <ThresholdControl
        threshold={threshold}
        onThresholdChange={onThresholdChange}
        disabled={disabled}
      />
    </div>
  );
}
