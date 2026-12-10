export default function DetectionTable({ detections }) {
  return (
    <div className="st-table-wrap">
      <table className="st-table">
        <thead>
          <tr>
            <th>Defect / Candidate</th>
            <th>Confidence</th>
            <th>Verification</th>
            <th>Bounding Box</th>
          </tr>
        </thead>
        <tbody>
          {detections.map((detection, index) => {
            const isConfirmed = detection.verification?.toUpperCase().includes('CONFIRMED');
            const isFalsePos = detection.verification?.toUpperCase().includes('FALSE');
            const confidence = detection.confidence;
            const bbox = Array.isArray(detection.bbox) ? detection.bbox : [];
            return (
              <tr key={detection.detection_id || detection.region_id || index}>
                <td><strong>{detection.class_name || 'Unclassified anomaly'}</strong></td>
                <td>{typeof confidence === 'number' && Number.isFinite(confidence)
                  ? `${(confidence * 100).toFixed(2)}%`
                  : '—'}</td>
                <td>
                  {detection.verification ? (
                    <span className={isConfirmed ? 'badge-green' : isFalsePos ? 'badge-red' : ''}>
                      {detection.verification}
                    </span>
                  ) : '—'}
                </td>
                <td>
                  <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.8rem', color: 'var(--pcb-text-secondary)' }}>
                    ({bbox.map((number) => typeof number === 'number' ? number.toFixed(1) : number).join(', ') || '—'})
                  </code>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
