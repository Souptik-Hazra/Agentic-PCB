export function formatEvidence(evidence) {
  if (!evidence) return '—';
  if (typeof evidence === 'string') return evidence;
  if (typeof evidence === 'object') {
    if (Array.isArray(evidence)) {
      return evidence.map(formatEvidence).join(', ');
    }
    return Object.entries(evidence)
      .map(([key, value]) => {
        const label = key.replace(/_/g, ' ');
        if (typeof value === 'number') return `${label}: ${value}`;
        if (Array.isArray(value)) {
          const items = value
            .map((item) =>
              typeof item === 'object'
                ? Object.entries(item).map(([itemKey, itemValue]) => `${itemKey}: ${itemValue}`).join(', ')
                : String(item)
            )
            .join('; ');
          return `${label}: [${items}]`;
        }
        if (typeof value === 'object' && value !== null) {
          return `${label}: {${formatEvidence(value)}}`;
        }
        return `${label}: ${value}`;
      })
      .join('  |  ');
  }
  return String(evidence);
}

function renderInlineMarkdown(text) {
  const stringValue = String(text ?? '');
  const tokens = stringValue.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return tokens.map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={index} style={{ color: 'var(--pcb-text)' }}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={index}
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
      return <em key={index}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

export function renderReportSection(section, value) {
  if (section === 'local_agent_findings') {
    return (
      <div>
        <div className="st-alert-info" style={{ marginBottom: '0.75rem' }}>
          Detailed findings and visualisations are available in the four specialised agent tabs above.
        </div>
        {typeof value === 'object' && value !== null && (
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
                {Object.entries(value).map(([agentKey, agentData]) => {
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

  if (section === 'gemini_error') {
    return <div className="st-alert-error">{String(value)}</div>;
  }

  if (Array.isArray(value)) {
    if (value.length === 0) return <p className="st-caption">None reported.</p>;
    if (typeof value[0] === 'object' && value[0] !== null) {
      const keys = Object.keys(value[0]);
      return (
        <div className="st-table-wrap">
          <table className="st-table">
            <thead>
              <tr>
                {keys.map((key) => (
                  <th key={key}>{key.replace(/_/g, ' ').toUpperCase()}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {value.map((item, index) => (
                <tr key={index}>
                  {keys.map((key) => (
                    <td key={key}>{typeof item[key] === 'object' ? formatEvidence(item[key]) : renderInlineMarkdown(item[key] ?? '—')}</td>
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
        {value.map((item, index) => (
          <li key={index} style={{ marginBottom: '0.35rem' }}>{renderInlineMarkdown(item)}</li>
        ))}
      </ul>
    );
  }

  if (typeof value === 'object' && value !== null) {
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
            {Object.entries(value).map(([key, item]) => (
              <tr key={key}>
                <td><strong>{key.replace(/_/g, ' ').replace(/\b\w/g, (character) => character.toUpperCase())}</strong></td>
                <td>{typeof item === 'object' ? formatEvidence(item) : renderInlineMarkdown(item)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return <p style={{ lineHeight: '1.6' }}>{renderInlineMarkdown(value)}</p>;
}
