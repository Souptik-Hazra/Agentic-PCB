import React from 'react';
import metadata from '../data/metadata.json';

const CARDS = [
  { label: 'mAP @ 50:95', value: `${(metadata.mAP_50_95 * 100).toFixed(2)}%`, accent: true },
  { label: 'mAP @ 50', value: `${(metadata.mAP_50 * 100).toFixed(2)}%` },
  { label: 'mAP @ 75', value: `${(metadata.mAP_75 * 100).toFixed(2)}%` },
  { label: 'Best Val mAP', value: `${(metadata.best_val_mAP_50_95 * 100).toFixed(2)}%`, accent: true },
  { label: 'Test Samples', value: metadata.test_samples },
  { label: 'Defect Classes', value: Object.keys(metadata.per_class_metrics).length },
];

export default function Dashboard() {
  const classes = Object.entries(metadata.per_class_metrics);

  return (
    <div>
      <h1 className="st-title">Model Performance</h1>
      <p className="st-caption">
        Evaluation summary for SwinV2 + Faster R-CNN PCB defect detector across {metadata.test_samples} test samples.
      </p>

      <div className="st-metrics-grid">
        {CARDS.map((c) => (
          <div key={c.label} className="st-metric-card">
            <div className="st-metric-label">{c.label}</div>
            <div className="st-metric-value" style={c.accent ? { color: 'var(--pcb-accent)' } : undefined}>
              {c.value}
            </div>
          </div>
        ))}
      </div>

      <h2 className="st-subtitle">Class Performance</h2>
      <div className="st-table-wrap">
        <table className="st-table">
          <thead>
            <tr>
              <th>Defect Class</th>
              <th>AP@0.50</th>
              <th>AP@0.50:0.95</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>TP</th>
              <th>FP</th>
              <th>FN</th>
              <th>Support</th>
            </tr>
          </thead>
          <tbody>
            {classes.map(([cls, m]) => {
              const ap50 = m['AP@0.50'] ?? 0;
              return (
                <tr key={cls}>
                  <td><strong>{cls.replace(/_/g, ' ')}</strong></td>
                  <td>
                    <span className={ap50 >= 0.85 ? 'badge-green' : ''}>
                      {ap50.toFixed(4)}
                    </span>
                  </td>
                  <td>{m['AP@0.50:0.95']?.toFixed(4)}</td>
                  <td>{m['Precision']?.toFixed(4)}</td>
                  <td>{m['Recall']?.toFixed(4)}</td>
                  <td>{m['F1-Score']?.toFixed(4)}</td>
                  <td>{m.TP}</td>
                  <td>{m.FP}</td>
                  <td>{m.FN}</td>
                  <td>{m.Support}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
