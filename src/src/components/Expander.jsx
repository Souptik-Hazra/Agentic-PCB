import { useState } from 'react';

export default function Expander({ title, children, defaultExpanded = false }) {
  const [open, setOpen] = useState(defaultExpanded);

  return (
    <div className="st-expander">
      <button
        type="button"
        className="st-expander-header"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <svg
          className={`st-expander-chevron ${open ? 'open' : ''}`}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <polyline points="9 18 15 12 9 6" />
        </svg>
        <span>{title}</span>
      </button>
      {open && <div className="st-expander-body">{children}</div>}
    </div>
  );
}
