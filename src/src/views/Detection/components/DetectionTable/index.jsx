export default function DetectionTable({ detections }) {
  return (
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
          {detections.map((detection, index) => {
            const isConfirmed = detection.verification?.toUpperCase().includes('CONFIRMED');
            const isFalsePos = detection.verification?.toUpperCase().includes('FALSE');
            return (
              <tr key={index}>
                <td><strong>{detection.class_name}</strong></td>
                <td>{(detection.confidence * 100).toFixed(2)}%</td>
                <td>
                  {detection.verification ? (
                    <span className={isConfirmed ? 'badge-green' : isFalsePos ? 'badge-red' : ''}>
                      {detection.verification}
                    </span>
                  ) : '—'}
                </td>
                <td>
                  <code style={{ fontFamily: 'var(--pcb-font-mono)', fontSize: '0.8rem', color: 'var(--pcb-text-secondary)' }}>
                    ({detection.bbox.map((number) => typeof number === 'number' ? number.toFixed(1) : number).join(', ')})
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
