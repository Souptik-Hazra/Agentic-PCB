import Expander from '../../../../components/Expander';
import DetectionTable from '../DetectionTable';
import SectionHeader from '../SectionHeader';
import { renderReportSection } from '../../utils/reportRenderer';

function PerformanceMetrics({ performance }) {
  return (
    <div style={{ marginTop: '1.5rem' }}>
      <Expander title="Performance Metrics">
        <div className="st-table-wrap">
          <table className="st-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(performance).map(([key, value]) => (
                <tr key={key}>
                  <td>{key.replace(/_s$/, '').replace(/_/g, ' ').replace(/\b\w/g, (character) => character.toUpperCase())}</td>
                  <td>
                    <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.82rem' }}>
                      {typeof value === 'number'
                        ? value < 1
                          ? `${(value * 1000).toFixed(2)} ms`
                          : `${value.toFixed(4)} s`
                        : String(value)}
                    </code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Expander>
    </div>
  );
}

function SupervisorReport({ finalReport }) {
  const reportSources = {
    gemini: 'Gemini 3.5 Flash-Lite (Multimodal)',
    groq: 'Groq',
    fallback: 'Local OpenCV Active Verification',
    pending: 'Report service placeholder',
  };
  const reportPending = finalReport?.report_source === 'pending';
  const providerError = finalReport?.report?.provider_error || finalReport?.report?.gemini_error;
  const providerWarning = finalReport?.report?.provider_warning;

  return (
    <>
      <div className="section-divider" />
      <SectionHeader
        title="Supervisor Inspection Report"
        status={reportPending ? '…' : '✓'}
        statusColor={reportPending ? 'pulse' : 'green'}
      />

      <div className={finalReport?.report_source === 'fallback' || reportPending ? 'st-alert-info' : 'st-alert-success'} style={{ marginBottom: '1rem' }}>
        Report source: {reportSources[finalReport?.report_source] || 'Local OpenCV Active Verification'}
      </div>

      {finalReport?.report && (
        <div>
          {providerError && (
            <div className="st-alert-error" style={{ marginBottom: '1rem' }}>
              {providerError}
            </div>
          )}
          {providerWarning && (
            <div className="st-alert-info" style={{ marginBottom: '1rem' }}>
              {providerWarning}
            </div>
          )}
          {Object.entries(finalReport.report)
            .filter(([section]) => !['local_agent_findings', 'gemini_error', 'provider_error', 'provider_warning'].includes(section))
            .map(([section, value]) => (
              <Expander key={section} title={section.replace(/_/g, ' ').toUpperCase()}>
                {renderReportSection(section, value)}
              </Expander>
            ))}
        </div>
      )}
    </>
  );
}

export default function OverallResults({ result, totalDefects, onImageZoom }) {
  if (!result || (!result.image_base64 && !result.final_report)) return null;

  return (
    <div className="results-section">
      {result.image_base64 && (
        <>
          <div className="section-divider" />
          <SectionHeader
            title="Overall PCB Detection"
            status={totalDefects > 0 ? `${totalDefects} defects found` : 'All clear'}
            statusColor={totalDefects > 0 ? 'red' : 'green'}
          />

          <div className="result-image-card">
            <button
              type="button"
              className="image-zoom-button"
              aria-label="Enlarge overall PCB detections image"
              onClick={() => onImageZoom({ src: result.image_base64, alt: 'Overall PCB detections' })}
            >
              <img
                src={result.image_base64}
                alt=""
                title="Click to inspect full resolution"
                className="result-image"
              />
            </button>
            <div className="result-image-caption">All detected PCB defect categories • Click to enlarge</div>
          </div>

          <div className="agent-stats-row">
            <div className="stat-card accent">
              <div className="stat-label">Total Defects</div>
              <div className="stat-value">{totalDefects}</div>
            </div>
          </div>

          <Expander title={<span><span className="badge-check">✓</span> View all detection details</span>}>
            {totalDefects > 0 ? (
              <DetectionTable detections={result.detections || []} />
            ) : (
              <div className="st-alert-info">No defects detected.</div>
            )}
          </Expander>
        </>
      )}

      {result.final_report && <SupervisorReport finalReport={result.final_report} />}
      {result.performance && <PerformanceMetrics performance={result.performance} />}
    </div>
  );
}
