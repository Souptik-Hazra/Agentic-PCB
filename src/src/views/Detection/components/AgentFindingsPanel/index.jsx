import Expander from '../../../../components/Expander';
import { AGENTS } from '../../constants';
import { formatEvidence } from '../../utils/reportRenderer';
import DetectionTable from '../DetectionTable';

export default function AgentFindingsPanel({
  activeFindings,
  activeTab,
  hasResult,
  loading,
  onImageZoom,
}) {
  const activeAgent = AGENTS.find((agent) => agent.key === activeTab);

  if (!hasResult || !activeFindings) {
    return loading ? (
      <div className="st-alert-info" style={{ marginBottom: '2rem' }}>
        Analysing <strong>{activeAgent?.label}</strong> in parallel… Please wait.
      </div>
    ) : (
      <div className="st-alert-info" style={{ marginBottom: '2rem' }}>
        <strong>{activeAgent?.label}</strong> — Awaiting inspection.
        Upload a PCB image and click "Run Detection" to begin.
      </div>
    );
  }

  const hasDetections = (activeFindings.filtered_detections || []).length > 0;
  const imagePanels = [
    {
      src: activeFindings.image_base64,
      alt: activeFindings.agent_name || 'PCB findings',
      title: 'Detections',
      caption: `Assigned classes: ${(activeFindings.assigned_classes || []).join(', ')}`,
    },
    ...(activeTab !== 'board_assessment'
      ? [{
          src: activeFindings.opencv_image_base64,
          alt: `${activeFindings.agent_name || 'Agent'} OpenCV processing`,
          title: 'OpenCV processing',
          caption: activeTab === 'trace_integrity' && hasDetections
            ? 'Unmodified trace crops with wider surrounding PCB context.'
            : activeTab === 'trace_integrity'
              ? 'No trace defects were detected, so no ROI processing was run.'
            : hasDetections
              ? 'Processed ROI: edge or threshold response with detected contours highlighted.'
              : 'Full-board OpenCV preview; no assigned detections were available for ROI analysis.',
          emptyText: activeTab === 'trace_integrity' && !hasDetections
            ? 'No trace detections to process.'
            : 'OpenCV processing image is unavailable for this result.',
        }]
      : []),
  ].filter((panel) => panel.src || panel.emptyText);

  return (
    <div className="agent-result-panel">
      {imagePanels.length > 0 && (
        <div className="agent-image-grid">
          {imagePanels.map((panel) => (
            <div className="result-image-card" key={panel.title}>
              <h3 className="result-image-title">{panel.title}</h3>
              {panel.src ? (
                <button
                  type="button"
                  className="image-zoom-button"
                  aria-label={`Enlarge ${panel.alt} image`}
                  onClick={() => onImageZoom({ src: panel.src, alt: panel.alt })}
                >
                  <img
                    src={panel.src}
                    alt=""
                    title="Click to inspect full resolution"
                    className="result-image"
                  />
                </button>
              ) : (
                <div className="opencv-empty-state">{panel.emptyText}</div>
              )}
              <div className="result-image-caption">
                {panel.src ? `${panel.caption} • Click image to enlarge` : panel.caption}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="agent-stats-row">
        <div className="stat-card">
          <div className="stat-label">Detected Issues</div>
          <div className="stat-value">{activeFindings.filtered_detections?.length || 0}</div>
        </div>
      </div>

      <Expander title={<span><span className="badge-check">✓</span> View detections</span>}>
        {activeFindings.filtered_detections?.length > 0 ? (
          <DetectionTable detections={activeFindings.filtered_detections} />
        ) : (
          <div className="st-alert-info">No defects in this agent's assigned classes.</div>
        )}
      </Expander>

      <Expander title={<span><span className="badge-check">✓</span> View OpenCV evidence</span>}>
        {activeFindings.opencv_evidence?.length > 0 ? (
          <div className="st-table-wrap">
            <table className="st-table">
              <thead>
                <tr>
                  <th>Detection</th>
                  <th>Defect</th>
                  <th>Verification</th>
                  <th>Evidence</th>
                </tr>
              </thead>
              <tbody>
                {activeFindings.opencv_evidence.map((evidence, index) => (
                  <tr key={index}>
                    <td>{evidence.detection_id}</td>
                    <td><strong>{evidence.class_name}</strong></td>
                    <td>
                      {evidence.verification ? (
                        <span className={evidence.verification.toUpperCase().includes('CONFIRMED') ? 'badge-green' : ''}>
                          {evidence.verification}
                        </span>
                      ) : '—'}
                    </td>
                    <td>{formatEvidence(evidence.evidence)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="st-alert-info">No additional OpenCV evidence was produced.</div>
        )}
      </Expander>

      <Expander title={<span><span className="badge-check">✓</span> Analysis & recommendation</span>}>
        <div className="st-alert-info">{activeFindings.analysis || 'Analysis complete.'}</div>
      </Expander>
    </div>
  );
}
