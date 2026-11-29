import React, { useState, useRef, useEffect } from 'react';
import Expander from '../components/Expander';
import uploadCloudIcon from '../assets/upload-cloud.svg';

const AGENTS = [
  { key: 'trace_integrity', label: 'Trace Integrity' },
  { key: 'copper_geometry', label: 'Copper Geometry' },
  { key: 'hole_edge_integrity', label: 'Hole & Edge' },
  { key: 'board_assessment', label: 'Board Assessment' },
];

function formatEvidence(ev) {
  if (!ev) return '—';
  if (typeof ev === 'string') return ev;
  if (typeof ev === 'object') {
    if (Array.isArray(ev)) {
      return ev.map(formatEvidence).join(', ');
    }
    return Object.entries(ev)
      .map(([k, v]) => {
        const label = k.replace(/_/g, ' ');
        if (typeof v === 'number') return `${label}: ${v}`;
        if (Array.isArray(v)) {
          const items = v
            .map((item) =>
              typeof item === 'object'
                ? Object.entries(item).map(([ik, iv]) => `${ik}: ${iv}`).join(', ')
                : String(item)
            )
            .join('; ');
          return `${label}: [${items}]`;
        }
        if (typeof v === 'object' && v !== null) {
          return `${label}: {${formatEvidence(v)}}`;
        }
        return `${label}: ${v}`;
      })
      .join('  |  ');
  }
  return String(ev);
}

function renderInlineMarkdown(text) {
  const str = String(text ?? '');
  const tokens = str.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return tokens.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx} style={{ color: 'var(--pcb-text)' }}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={idx}
          style={{
            backgroundColor: 'rgba(0, 229, 170, 0.08)',
            padding: '0.1rem 0.4rem',
            borderRadius: '4px',
            fontSize: '0.86em',
            fontFamily: 'var(--pcb-font-mono)',
            color: 'var(--pcb-accent)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return <em key={idx}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

function renderReportSection(sec, val) {
  if (sec === 'local_agent_findings') {
    return (
      <div>
        <div className="st-alert-info" style={{ marginBottom: '0.75rem' }}>
          Detailed findings and visualisations are available in the four specialised agent tabs above.
        </div>
        {typeof val === 'object' && val !== null && (
          <div className="st-table-wrap">
            <table className="st-table">
              <thead>
                <tr>
                  <th>Agent</th>
                  <th>Assigned Classes</th>
                  <th>Issues Detected</th>
                  <th>Analysis</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(val).map(([agentKey, agentData]) => {
                  const defectCount = agentData?.filtered_detections?.length || 0;
                  return (
                    <tr key={agentKey}>
                      <td><strong>{agentData?.agent_name || agentKey}</strong></td>
                      <td>{(agentData?.assigned_classes || []).join(', ')}</td>
                      <td>
                        <span className={`detection-count ${defectCount > 0 ? 'has-issues' : 'clear'}`}>
                          {defectCount} {defectCount === 1 ? 'issue' : 'issues'}
                        </span>
                      </td>
                      <td>{agentData?.analysis || '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    );
  }

  if (sec === 'gemini_error') {
    return <div className="st-alert-error">{String(val)}</div>;
  }

  if (Array.isArray(val)) {
    if (val.length === 0) return <p className="st-caption">None reported.</p>;
    if (typeof val[0] === 'object' && val[0] !== null) {
      const keys = Object.keys(val[0]);
      return (
        <div className="st-table-wrap">
          <table className="st-table">
            <thead>
              <tr>
                {keys.map((k) => (
                  <th key={k}>{k.replace(/_/g, ' ').toUpperCase()}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {val.map((item, idx) => (
                <tr key={idx}>
                  {keys.map((k) => (
                    <td key={k}>{typeof item[k] === 'object' ? formatEvidence(item[k]) : renderInlineMarkdown(item[k] ?? '—')}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }
    return (
      <ul style={{ paddingLeft: '1.25rem', lineHeight: '1.8' }}>
        {val.map((item, idx) => (
          <li key={idx} style={{ marginBottom: '0.35rem' }}>{renderInlineMarkdown(item)}</li>
        ))}
      </ul>
    );
  }

  if (typeof val === 'object' && val !== null) {
    return (
      <div className="st-table-wrap">
        <table className="st-table">
          <thead>
            <tr>
              <th>Property</th>
              <th>Value</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(val).map(([k, v]) => (
              <tr key={k}>
                <td><strong>{k.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())}</strong></td>
                <td>{typeof v === 'object' ? formatEvidence(v) : renderInlineMarkdown(v)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return <p style={{ lineHeight: '1.6' }}>{renderInlineMarkdown(val)}</p>;
}

/* Reusable section header with circuit accent */
function SectionHeader({ icon, title, status, statusColor }) {
  return (
    <div className="section-header">
      <div className="section-header-line" />
      <h2 className="section-header-title">
        {icon && <span className="section-icon">{icon}</span>}
        {status && (
          <span className={`section-status ${statusColor || ''}`}>{status}</span>
        )}
        <span>{title}</span>
      </h2>
    </div>
  );
}

function parseSseEvent(rawEvent) {
  if (!rawEvent.trim()) return null;
  let eventName = 'message';
  const dataLines = [];
  for (const line of rawEvent.split(/\r?\n/)) {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  return { eventName, payload: JSON.parse(dataLines.join('\n')) };
}

export default function Detection() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState('trace_integrity');
  const [zoomImage, setZoomImage] = useState(null);
  const fileInputRef = useRef(null);
  const abortRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const onSelectFile = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    abortRef.current?.abort();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setResult(null);
    setError(null);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const handleRunDetection = async () => {
    if (!file) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/detect/stream?threshold=0.6', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Server error (${res.status})`);
      }

      if (!res.body) {
        throw new Error('Streaming is not supported by this browser.');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      const applyEvent = (rawEvent) => {
        const parsed = parseSseEvent(rawEvent);
        if (!parsed) return;
        const { eventName, payload } = parsed;

        if (eventName === 'error') {
          throw new Error(payload.detail || 'Streaming detection failed.');
        }
        if (eventName === 'agent') {
          setResult((prev) => ({
            ...(prev || {}),
            agent_findings: {
              ...(prev?.agent_findings || {}),
              [payload.agent_key]: payload.findings,
            },
          }));
        } else if (eventName === 'overall') {
          setResult((prev) => ({
            ...(prev || {}),
            image_base64: payload.image_base64,
            detections: payload.detections,
          }));
        } else if (eventName === 'complete') {
          setResult((prev) => ({
            ...(prev || {}),
            final_report: payload.final_report,
            performance: payload.performance,
          }));
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || '';
        for (const part of parts) {
          applyEvent(part);
        }
      }
      if (buffer.trim()) {
        applyEvent(buffer);
      }
    } catch (err) {
      if (err.name === 'AbortError') return;
      setResult(null);
      setError(
        `Detection error: ${err.message}. Start the backend with start_backend.bat to run inference.`
      );
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
      }
    }
  };

  const activeFindings = result?.agent_findings?.[activeTab];
  const allAgentsDone = AGENTS.every((a) => Boolean(result?.agent_findings?.[a.key]));
  const totalDefects = result?.detections?.length || 0;

  return (
    <div className="detection-page">
      {/* Page Header */}
      <div className="page-hero">
        <h1 className="st-title">
          PCB Defect Detection
        </h1>
        <p className="st-caption">
          Upload a PCB image for AI-powered multi-agent defect inspection.
        </p>
      </div>

      {/* Upload Zone – shown when no file selected */}
      {!file && (
        <div className="st-uploader-container">
          <div
            className="st-dropzone"
            onClick={() => fileInputRef.current?.click()}
          >
            <img src={uploadCloudIcon} alt="" className="st-upload-cloud-icon" aria-hidden="true" />
            <div className="st-upload-main-text">Drag and drop file here</div>
            <div className="st-upload-limit-text">
              Limit 200MB per file • JPG, JPEG, PNG
            </div>
            <button
              type="button"
              className="st-browse-btn"
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              Browse files
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png, image/jpeg, image/jpg"
              style={{ display: 'none' }}
              onChange={onSelectFile}
            />
          </div>
        </div>
      )}

      {/* Image Preview Card */}
      {previewUrl && (
        <div className="preview-card">
          <div className="preview-card-glow" />
          <div className="preview-image-wrap">
            <img
              src={previewUrl}
              alt="Preview"
              className="preview-image"
            />
          </div>

          <div className="preview-info">
            <div className="preview-meta">
              <span className="preview-label">Selected PCB Image</span>
              <span className="preview-filename">{file?.name}</span>
              <span className="preview-details">
                {file?.size ? `${(file.size / 1024).toFixed(1)} KB` : ''} • Threshold: 0.60
              </span>
            </div>

            <div className="preview-actions">
              <button
                className="st-btn-primary"
                onClick={handleRunDetection}
                disabled={loading}
              >
                {loading ? (
                  <>
                    <span className="spinner" />
                    Inspecting…
                  </>
                ) : (
                  'Run Detection'
                )}
              </button>
              <button
                className="st-btn-secondary"
                onClick={() => {
                  if (previewUrl) URL.revokeObjectURL(previewUrl);
                  setFile(null);
                  setPreviewUrl(null);
                  setResult(null);
                  setError(null);
                }}
                disabled={loading}
              >
                Change Image
              </button>
            </div>
          </div>
        </div>
      )}

      {error && <div className="st-alert-error">{error}</div>}

      {/* Loading State */}
      {loading && (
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
      )}

      <div className="section-divider" />

      {/* Specialised Agent Tabs */}
      <SectionHeader
        title="Specialised Agent Visualisations"
        status={allAgentsDone ? '✓ Complete' : loading ? 'Analysing…' : null}
        statusColor={allAgentsDone ? 'green' : 'pulse'}
      />

      <div className="agent-tabs">
        {AGENTS.map((agent) => {
          const findings = result?.agent_findings?.[agent.key];
          const isDone = Boolean(findings);
          const issues = findings?.filtered_detections?.length || 0;
          const hasIssues = isDone && issues > 0;
          const isClear = isDone && issues === 0;

          return (
            <button
              key={agent.key}
              className={`agent-tab ${activeTab === agent.key ? 'active' : ''} ${hasIssues ? 'has-issues' : ''} ${isClear ? 'is-clear' : ''}`}
              onClick={() => setActiveTab(agent.key)}
            >
              {loading && !isDone ? (
                <svg className="agent-tab-reloading" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M21 12a9 9 0 1 1-2.64-6.36" />
                  <polyline points="21 3 21 9 15 9" />
                </svg>
              ) : isDone ? (
                <span className={`agent-tab-tick ${hasIssues ? 'has-issues' : 'clear'}`}>✓</span>
              ) : null}
              <span className="agent-tab-label">{agent.label}</span>
              {isDone && (
                <span className={`agent-tab-badge ${hasIssues ? 'has-issues' : 'clear'}`}>
                  {issues}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Agent Results */}
      {result && activeFindings ? (
        <div className="agent-result-panel">
          {activeFindings.image_base64 && (
            <div className="result-image-card">
              <img
                src={activeFindings.image_base64}
                alt={activeFindings.agent_name}
                title="Click to inspect full resolution"
                onClick={() => setZoomImage({ src: activeFindings.image_base64, alt: activeFindings.agent_name })}
                className="result-image"
              />
              <div className="result-image-caption">
                Assigned classes: {(activeFindings.assigned_classes || []).join(', ')} • Click image to enlarge
              </div>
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
              <div className="st-table-wrap">
                <table className="st-table">
                  <thead>
                    <tr>
                      <th>Defect</th>
                      <th>Confidence</th>
                      <th>Verification</th>
                      <th>Bounding Box</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeFindings.filtered_detections.map((d, i) => {
                      const isConfirmed = d.verification?.toUpperCase().includes('CONFIRMED');
                      const isFalsePos = d.verification?.toUpperCase().includes('FALSE');
                      return (
                        <tr key={i}>
                          <td><strong>{d.class_name}</strong></td>
                          <td>{(d.confidence * 100).toFixed(2)}%</td>
                          <td>
                            {d.verification ? (
                              <span className={isConfirmed ? 'badge-green' : isFalsePos ? 'badge-red' : ''}>
                                {d.verification}
                              </span>
                            ) : '—'}
                          </td>
                          <td>
                            <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.8rem', color: 'var(--pcb-text-secondary)' }}>
                              ({d.bbox.map((n) => typeof n === 'number' ? n.toFixed(1) : n).join(', ')})
                            </code>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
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
                    {activeFindings.opencv_evidence.map((ev, i) => (
                      <tr key={i}>
                        <td>{ev.detection_id}</td>
                        <td><strong>{ev.class_name}</strong></td>
                        <td>
                          {ev.verification ? (
                            <span className={ev.verification.toUpperCase().includes('CONFIRMED') ? 'badge-green' : ''}>
                              {ev.verification}
                            </span>
                          ) : '—'}
                        </td>
                        <td>{formatEvidence(ev.evidence)}</td>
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
      ) : loading ? (
        <div className="st-alert-info" style={{ marginBottom: '2rem' }}>
          Analysing <strong>{AGENTS.find((a) => a.key === activeTab)?.label}</strong> in parallel… Please wait.
        </div>
      ) : (
        <div className="st-alert-info" style={{ marginBottom: '2rem' }}>
          <strong>{AGENTS.find((a) => a.key === activeTab)?.label}</strong> — Awaiting inspection.
          Upload a PCB image and click "Run Detection" to begin.
        </div>
      )}

      {/* Results: Overall + Report + Performance */}
      {result && (result.image_base64 || result.final_report) && (
        <div className="results-section">
          {result.image_base64 && (
            <>
              <div className="section-divider" />

              {/* Overall Detection */}
              <SectionHeader
                title="Overall PCB Detection"
                status={totalDefects > 0 ? `${totalDefects} defects found` : 'All clear'}
                statusColor={totalDefects > 0 ? 'red' : 'green'}
              />

              <div className="result-image-card">
                <img
                  src={result.image_base64}
                  alt="Overall detections"
                  title="Click to inspect full resolution"
                  onClick={() => setZoomImage({ src: result.image_base64, alt: 'Overall PCB detections' })}
                  className="result-image"
                />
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
                  <div className="st-table-wrap">
                    <table className="st-table">
                      <thead>
                        <tr>
                          <th>Defect</th>
                          <th>Confidence</th>
                          <th>Verification</th>
                          <th>Bounding Box</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(result.detections || []).map((d, i) => {
                          const isConfirmed = d.verification?.toUpperCase().includes('CONFIRMED');
                          const isFalsePos = d.verification?.toUpperCase().includes('FALSE');
                          return (
                            <tr key={i}>
                              <td><strong>{d.class_name}</strong></td>
                              <td>{(d.confidence * 100).toFixed(2)}%</td>
                              <td>
                                {d.verification ? (
                                  <span className={isConfirmed ? 'badge-green' : isFalsePos ? 'badge-red' : ''}>
                                    {d.verification}
                                  </span>
                                ) : '—'}
                              </td>
                              <td>
                                <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.8rem', color: 'var(--pcb-text-secondary)' }}>
                                  ({d.bbox.map((n) => typeof n === 'number' ? n.toFixed(1) : n).join(', ')})
                                </code>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="st-alert-info">No defects detected.</div>
                )}
              </Expander>
            </>
          )}

          {/* Supervisor Report */}
          {result.final_report && (
            <>
              <div className="section-divider" />
              <SectionHeader
                title="Supervisor Inspection Report"
                status="✓"
                statusColor="green"
              />

              <div className={result.final_report?.report_source === 'gemini' ? 'st-alert-success' : 'st-alert-info'} style={{ marginBottom: '1rem' }}>
                Report source: {result.final_report?.report_source === 'gemini' ? 'Gemini 2.5 Flash (Multimodal)' : 'Local OpenCV Active Verification'}
              </div>

              {result.final_report?.report && (
                <div>
                  {result.final_report.report.gemini_error && (
                    <div className="st-alert-error" style={{ marginBottom: '1rem' }}>
                      {result.final_report.report.gemini_error}
                    </div>
                  )}
                  {Object.entries(result.final_report.report)
                    .filter(([sec]) => sec !== 'local_agent_findings' && sec !== 'gemini_error')
                    .map(([sec, val]) => (
                      <Expander key={sec} title={sec.replace(/_/g, ' ').toUpperCase()}>
                        {renderReportSection(sec, val)}
                      </Expander>
                    ))}
                </div>
              )}
            </>
          )}

          {/* Performance */}
          {result.performance && (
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
                      {Object.entries(result.performance).map(([k, v]) => (
                        <tr key={k}>
                          <td>{k.replace(/_s$/, '').replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())}</td>
                          <td>
                            <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.82rem' }}>
                              {typeof v === 'number'
                                ? v < 1
                                  ? `${(v * 1000).toFixed(2)} ms`
                                  : `${v.toFixed(4)} s`
                                : String(v)}
                            </code>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Expander>
            </div>
          )}
        </div>
      )}

      {/* Zoom Lightbox */}
      {zoomImage && (
        <div
          className="lightbox-overlay"
          onClick={() => setZoomImage(null)}
        >
          <img
            src={zoomImage.src}
            alt={zoomImage.alt}
            className="lightbox-image"
          />
          <div className="lightbox-hint">Click anywhere to close</div>
        </div>
      )}
    </div>
  );
}
