export default function PreviewCard({
  file,
  previewUrl,
  threshold,
  loading,
  onRunDetection,
  onChangeImage,
}) {
  return (
    <div className="preview-card">
      <div className="preview-card-glow" />
      <div className="preview-image-wrap">
        <img src={previewUrl} alt="Preview" className="preview-image" />
      </div>

      <div className="preview-info">
        <div className="preview-meta">
          <span className="preview-label">Selected PCB Image</span>
          <span className="preview-filename">{file?.name}</span>
          <span className="preview-details">
            {file?.size ? `${(file.size / 1024).toFixed(1)} KB` : ''} • Threshold: {threshold.toFixed(2)}
          </span>
        </div>

        <div className="preview-actions">
          <button
            className="st-btn-primary"
            onClick={onRunDetection}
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
            onClick={onChangeImage}
            disabled={loading}
          >
            Change Image
          </button>
        </div>
      </div>
    </div>
  );
}
