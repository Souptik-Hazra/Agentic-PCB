import { useState } from 'react';
import uploadCloudIcon from '../../../../assets/upload-cloud.svg';
import { MAX_IMAGE_SIZE_MB } from '../../constants';

export default function FileUploader({ inputRef, onSelectFile }) {
  const [isDragging, setIsDragging] = useState(false);

  return (
    <div className="st-uploader-container">
      <div
        className={`st-dropzone ${isDragging ? 'dragover' : ''}`}
        role="region"
        aria-label="PCB image upload"
        onDragEnter={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setIsDragging(false);
          const droppedFile = event.dataTransfer.files?.[0];
          if (droppedFile) onSelectFile(droppedFile);
        }}
      >
        <img src={uploadCloudIcon} alt="" className="st-upload-cloud-icon" aria-hidden="true" />
        <div className="st-upload-main-text">Drag and drop file here</div>
        <div className="st-upload-limit-text">
          Limit {MAX_IMAGE_SIZE_MB} MB per file • JPG, JPEG, PNG
        </div>
        <button
          type="button"
          className="st-browse-btn"
          onClick={() => {
            inputRef.current?.click();
          }}
        >
          Browse files
        </button>
        <input
          ref={inputRef}
          type="file"
          accept="image/png, image/jpeg"
          style={{ display: 'none' }}
          onChange={(event) => {
            const selectedFile = event.target.files?.[0];
            if (selectedFile) onSelectFile(selectedFile);
            event.target.value = '';
          }}
        />
      </div>
    </div>
  );
}
