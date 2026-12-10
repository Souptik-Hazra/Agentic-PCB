import { AGENTS } from '../../constants';

export default function AgentTabs({ activeTab, findings, loading, completed, onSelectTab }) {
  return (
    <div className="agent-tabs">
      {AGENTS.map((agent) => {
        const agentFindings = findings?.[agent.key];
        const isDone = Boolean(agentFindings);
        const isSkipped = completed && !isDone;
        const issues = agentFindings?.filtered_detections?.length || 0;
        const hasIssues = isDone && issues > 0;
        const isClear = isDone && issues === 0;

        return (
          <button
            key={agent.key}
            className={`agent-tab ${activeTab === agent.key ? 'active' : ''} ${hasIssues ? 'has-issues' : ''} ${isClear ? 'is-clear' : ''}`}
            onClick={() => onSelectTab(agent.key)}
          >
            {loading && !isDone ? (
              <svg className="agent-tab-reloading" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 12a9 9 0 1 1-2.64-6.36" />
                <polyline points="21 3 21 9 15 9" />
              </svg>
            ) : isDone ? (
              <span className={`agent-tab-tick ${hasIssues ? 'has-issues' : 'clear'}`}>✓</span>
            ) : isSkipped ? (
              <span className="agent-tab-label">–</span>
            ) : null}
            <span className="agent-tab-label">{agent.label}</span>
            {isDone && (
              <span className={`agent-tab-badge ${hasIssues ? 'has-issues' : 'clear'}`}>
                {issues}
              </span>
            )}
            {isSkipped && <span className="agent-tab-badge">Skipped</span>}
          </button>
        );
      })}
    </div>
  );
}
