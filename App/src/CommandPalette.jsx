import { useEffect, useMemo, useRef, useState } from "react";

export default function CommandPalette({ open, onClose, actions }) {
  const [query, setQuery] = useState("");
  const [idx, setIdx] = useState(0);
  const inputRef = useRef(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      a =>
        a.label.toLowerCase().includes(q) ||
        a.group.toLowerCase().includes(q) ||
        (a.keywords || "").toLowerCase().includes(q)
    );
  }, [actions, query]);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setIdx(0);
    setTimeout(() => inputRef.current?.focus(), 10);
  }, [open]);

  useEffect(() => {
    setIdx(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onKey = e => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setIdx(i => (filtered.length ? (i + 1) % filtered.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setIdx(i => (filtered.length ? (i - 1 + filtered.length) % filtered.length : 0));
      } else if (e.key === "Enter" && filtered[idx]) {
        e.preventDefault();
        filtered[idx].run();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, filtered, idx, onClose]);

  if (!open) return null;

  // Group filtered items preserving order
  const groups = [];
  const seen = new Set();
  for (const item of filtered) {
    if (!seen.has(item.group)) {
      seen.add(item.group);
      groups.push(item.group);
    }
  }

  let flatIndex = -1;

  return (
    <div className="lightbox-backdrop" onClick={onClose}>
      <div className="cmdk-modal" onClick={e => e.stopPropagation()} role="dialog" aria-label="Command Palette">
        <div className="cmdk-input-row">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: "var(--text-muted)", flexShrink: 0 }}>
            <circle cx="11" cy="11" r="8" /><path d="m21 21-4.3-4.3" />
          </svg>
          <input
            ref={inputRef}
            className="cmdk-input"
            placeholder="Jump to portal, tab, engine mode, or theme..."
            value={query}
            onChange={e => setQuery(e.target.value)}
          />
          <span className="kbd-chip">ESC</span>
        </div>

        <div className="cmdk-list">
          {filtered.length === 0 ? (
            <div style={{ padding: "22px 14px", textAlign: "center", fontSize: 13, color: "var(--text-muted)" }}>
              No matching commands
            </div>
          ) : (
            groups.map(group => (
              <div key={group}>
                <div className="cmdk-group">{group}</div>
                {filtered
                  .filter(item => item.group === group)
                  .map(item => {
                    flatIndex += 1;
                    const myIdx = flatIndex;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`cmdk-item ${myIdx === idx ? "selected" : ""}`}
                        onMouseEnter={() => setIdx(myIdx)}
                        onClick={() => { item.run(); onClose(); }}
                      >
                        <span>{item.label}</span>
                        {item.hint && <span className="cmdk-hint">{item.hint}</span>}
                      </button>
                    );
                  })}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
