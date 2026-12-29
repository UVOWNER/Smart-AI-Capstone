import { useEffect, useRef, useState } from "react";
import { API } from "./api";

/**
 * Instant Phone-to-Laptop Photo Bridge panel.
 * Displays a scannable QR code for the phone; the instant a photo is taken on the phone,
 * it streams over LAN and invokes `onPhoto(blob)` automatically.
 */
export default function PhoneBridgePanel({ active = true, onPhoto, compact = false }) {
  const [info, setInfo] = useState(null);
  const [selectedUrl, setSelectedUrl] = useState("");
  const [receivedCount, setReceivedCount] = useState(0);
  const [lastStatus, setLastStatus] = useState("");
  const [copied, setCopied] = useState(false);
  const [err, setErr] = useState("");
  const lastSeqRef = useRef(0);
  const onPhotoRef = useRef(onPhoto);
  onPhotoRef.current = onPhoto;

  const loadInfo = async (initSeq = false) => {
    try {
      const r = await fetch(`${API}/api/phone/info`, { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const d = await r.json();
      setInfo(d);
      setErr(d.ok ? "" : (d.error || "Phone bridge is offline."));
      if (initSeq && typeof d.latestSeq === "number") {
        lastSeqRef.current = d.latestSeq;
      }
      if (d.urls?.length) {
        setSelectedUrl(prev => (d.urls.some(u => u.url === prev) ? prev : d.urls[0].url));
      } else {
        setSelectedUrl("");
      }
    } catch {
      setErr("Cannot reach local server for Phone Bridge.");
    }
  };

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    loadInfo(true);

    const pullPhoto = async seq => {
      if (cancelled || seq <= lastSeqRef.current) return;
      lastSeqRef.current = seq;
      setLastStatus("Receiving photo from phone...");
      try {
        const resp = await fetch(`${API}/api/phone/photo/${seq}`, { cache: "no-store" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        if (cancelled) return;
        setReceivedCount(c => c + 1);
        setLastStatus(`Received photo #${seq} from phone ✓`);
        onPhotoRef.current?.(blob);
      } catch (e) {
        if (!cancelled) setLastStatus(`Failed to load phone photo: ${e.message}`);
      }
    };

    // Real-time SSE stream for instant delivery
    const es = new EventSource(`${API}/api/phone/events`);
    es.onmessage = ev => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "hello" && typeof msg.latestSeq === "number" && lastSeqRef.current === 0) {
          lastSeqRef.current = msg.latestSeq;
        } else if (msg.type === "photo" && typeof msg.seq === "number") {
          pullPhoto(msg.seq);
        }
      } catch {}
    };

    // Lightweight fallback poll every 2.5s in case SSE reconnects
    const poll = setInterval(async () => {
      if (cancelled) return;
      try {
        const r = await fetch(`${API}/api/phone/latest`, { cache: "no-store" });
        if (!r.ok) return;
        const d = await r.json();
        if (typeof d.latestSeq === "number" && d.latestSeq > lastSeqRef.current) {
          pullPhoto(d.latestSeq);
        }
      } catch {}
    }, 2500);

    return () => {
      cancelled = true;
      es.close();
      clearInterval(poll);
    };
  }, [active]);

  if (!active) return null;

  const qrSrc = selectedUrl ? `${API}/api/phone/qr.png?url=${encodeURIComponent(selectedUrl)}` : "";

  return (
    <div
      style={{
        padding: compact ? 12 : 16,
        borderRadius: 12,
        background: "var(--surface-alt)",
        border: "1px solid var(--border-strong)",
        marginTop: compact ? 8 : 12,
      }}
    >
      <div className="row-between" style={{ marginBottom: 8 }}>
        <div className="row-wrap" style={{ gap: 8 }}>
          <span className="badge badge-ok">● Instant Phone Capture Ready</span>
          {receivedCount > 0 && (
            <span className="badge badge-info">{receivedCount} received</span>
          )}
        </div>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => loadInfo(false)}>
          Refresh IP
        </button>
      </div>

      {err && <div className="alert alert-warn" style={{ marginBottom: 8 }}>{err}</div>}

      {selectedUrl ? (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 16,
            alignItems: "center",
          }}
        >
          <div
            style={{
              background: "#ffffff",
              padding: 8,
              borderRadius: 10,
              border: "1px solid var(--border)",
              flexShrink: 0,
            }}
          >
            <img
              src={qrSrc}
              alt="Scan with phone camera"
              style={{ width: compact ? 124 : 156, height: compact ? 124 : 156, display: "block" }}
            />
          </div>

          <div style={{ flex: 1, minWidth: 210 }}>
            <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text-strong)", marginBottom: 4 }}>
              Scan QR with your phone camera (same Wi-Fi / Hotspot)
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", lineHeight: 1.5, marginBottom: 8 }}>
              1. Connect your phone to this laptop&apos;s hotspot (<code>X2</code>) or same Wi-Fi.<br />
              2. Scan the QR code once and tap <b>Take Photo &amp; Send Now</b>.<br />
              3. Every photo you snap jumps straight into the app automatically!
            </div>

            {info?.urls?.length > 1 && (
              <div className="row-wrap" style={{ marginBottom: 8, gap: 6 }}>
                {info.urls.map(u => (
                  <button
                    key={u.url}
                    type="button"
                    className={`btn btn-sm ${selectedUrl === u.url ? "btn-primary" : "btn-ghost"}`}
                    onClick={() => setSelectedUrl(u.url)}
                  >
                    {u.label}
                  </button>
                ))}
              </div>
            )}

            <div className="row-wrap" style={{ gap: 6 }}>
              <code
                style={{
                  fontSize: 11.5,
                  padding: "4px 8px",
                  borderRadius: 6,
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  wordBreak: "break-all",
                }}
              >
                {selectedUrl}
              </code>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => {
                  navigator.clipboard?.writeText(selectedUrl).catch(() => {});
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                }}
              >
                {copied ? "Copied ✓" : "Copy link"}
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="alert alert-warn">
          No active Hotspot or Wi-Fi IP detected on this laptop. Turn on Mobile Hotspot (<code>X2</code>) or connect to Wi-Fi, then click <b>Refresh IP</b>.
        </div>
      )}

      {lastStatus && (
        <div className={`alert ${lastStatus.includes("✓") ? "alert-ok" : "alert-warn"}`} style={{ marginTop: 10, marginBottom: 0 }}>
          {lastStatus}
        </div>
      )}
    </div>
  );
}
