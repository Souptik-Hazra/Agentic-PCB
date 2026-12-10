import { useEffect, useRef } from 'react';

export default function ImageLightbox({ image, onClose }) {
  const closeButtonRef = useRef(null);

  useEffect(() => {
    if (!image) return undefined;

    const previouslyFocused = document.activeElement;
    const closeButton = closeButtonRef.current;
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        onClose();
      } else if (event.key === 'Tab') {
        event.preventDefault();
        closeButton?.focus();
      }
    };

    closeButton?.focus();
    document.addEventListener('keydown', handleKeyDown);

    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      if (previouslyFocused instanceof HTMLElement) previouslyFocused.focus();
    };
  }, [image, onClose]);

  if (!image) return null;

  return (
    <div
      className="lightbox-overlay"
      role="dialog"
      aria-modal="true"
      aria-label={`Enlarged image: ${image.alt}`}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <button
        ref={closeButtonRef}
        type="button"
        className="lightbox-close"
        aria-label="Close image preview"
        onClick={onClose}
      >
        ×
      </button>
      <img src={image.src} alt={image.alt} className="lightbox-image" />
      <div className="lightbox-hint">Press Escape or use the close button</div>
    </div>
  );
}
