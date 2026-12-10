export default function SectionHeader({ icon, title, status, statusColor }) {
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
