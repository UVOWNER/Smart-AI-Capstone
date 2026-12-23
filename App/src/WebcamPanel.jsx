import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { API } from "./api";

/**
 * Real-time CamScanner-style Live Viewfinder:
 * - Streams rear camera (mobile) or webcam/Iriun (laptop)
 * - Runs fast /api/scan-quad (~40-90 ms) to draw a live glowing green 4-corner hover polygon on the page
 * - Shows live Focus/Lighting quality telemetry & optional Auto-Capture when locked and sharp
 */
const WebcamPanel = forwardRef(function WebcamPanel({ onCapture }, ref) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const quadRef = useRef(null);
  const stableCountRef = useRef(0);
  const lastCaptureTsRef = useRef(0);

  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState(() => {
    try { return localStorage.getItem("webcamId") ?? ""; } catch { return ""; }
  });
  const [error, setError] = useState("");
  const [hoverEnabled, setHoverEnabled] = useState(true);
  const [autoCapture, setAutoCapture] = useState(false);
  const [hud, setHud] = useState({ found: false, method: "", qualityOk: true, blur: null, ms: null, stable: 0 });

  useEffect(() => {
    let cancelled = false;
    const stop = () => {
      streamRef.current?.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    };

    (async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError("Browser camera stream requires localhost or HTTPS. On mobile over HTTP, use the Phone Camera button instead.");
        return;
      }
      try {
        stop();
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: "environment" } }),
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        });
        if (cancelled) { stream.getTracks().forEach(t => t.stop()); return; }
        streamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;

        const list = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
        if (cancelled) return;
        setDevices(list);
        setError("");

        if (!deviceId) {
          const iriun = list.find(d => /iriun/i.test(d.label));
          if (iriun) setDeviceId(iriun.deviceId);
        }
      } catch (e) {
        if (cancelled) return;
        if (e.name === "OverconstrainedError" || e.name === "NotFoundError") {
          setDeviceId("");
          setError("Selected camera unavailable; switching to default camera.");
        } else if (e.name === "NotAllowedError") {
          setError("Camera permission denied. Allow camera access in the browser bar.");
        } else if (e.name === "NotReadableError") {
          setError("Camera is in use by another app. Close it and retry.");
        } else {
          setError(e.message);
        }
      }
    })();

    return () => { cancelled = true; stop(); };
  }, [deviceId]);

  const grab = () =>
    new Promise(resolve => {
      const v = videoRef.current;
      if (!v || !v.videoWidth) return resolve(null);
      const c = document.createElement("canvas");
      c.width = v.videoWidth;
      c.height = v.videoHeight;
      c.getContext("2d").drawImage(v, 0, 0);
      c.toBlob(b => resolve(b), "image/jpeg", 0.94);
    });

  useImperativeHandle(ref, () => ({ grab }));
  const snap = async () => {
    const b = await grab();
    if (b) onCapture(b);
  };

  // Smooth live CamScanner quadrilateral hover overlay
  useEffect(() => {
    if (!hoverEnabled) {
      const ov = overlayRef.current;
      if (ov) ov.getContext("2d")?.clearRect(0, 0, ov.width, ov.height);
      quadRef.current = null;
      return;
    }

    let cancelled = false;
    const probeCanvas = document.createElement("canvas");

    const drawQuad = (corners, locked, qualityOk) => {
      const v = videoRef.current;
      const ov = overlayRef.current;
      if (!v || !ov || !v.videoWidth) return;
      if (ov.width !== v.videoWidth || ov.height !== v.videoHeight) {
        ov.width = v.videoWidth;
        ov.height = v.videoHeight;
      }
      const ctx = ov.getContext("2d");
      ctx.clearRect(0, 0, ov.width, ov.height);
      if (!corners || corners.length !== 4) return;

      const pts = corners.map(([nx, ny]) => [nx * ov.width, ny * ov.height]);
      const strokeColor = !qualityOk ? "#f59e0b" : locked ? "#10b981" : "#38bdf8";

      // Dim outside region softly + highlight page interior
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = locked ? "rgba(16, 185, 129, 0.14)" : "rgba(56, 189, 248, 0.12)";
      ctx.fill();
      ctx.lineWidth = Math.max(3, ov.width / 240);
      ctx.strokeStyle = strokeColor;
      ctx.stroke();

      // Corner handles
      const r = Math.max(7, ov.width / 95);
      for (const [x, y] of pts) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.lineWidth = 3;
        ctx.strokeStyle = strokeColor;
        ctx.stroke();
      }
      ctx.restore();
    };

    const loop = async () => {
      while (!cancelled) {
        const v = videoRef.current;
        if (v && v.videoWidth > 0 && v.readyState >= 2) {
          try {
            const pw = 480;
            const ph = Math.round((v.videoHeight / v.videoWidth) * pw);
            probeCanvas.width = pw;
            probeCanvas.height = ph;
            probeCanvas.getContext("2d").drawImage(v, 0, 0, pw, ph);
            const blob = await new Promise(res => probeCanvas.toBlob(res, "image/jpeg", 0.72));
            if (blob && !cancelled) {
              const fd = new FormData();
              fd.append("image", blob, "frame.jpg");
              const resp = await fetch(`${API}/api/scan-quad`, { method: "POST", body: fd });
              if (resp.ok && !cancelled) {
                const d = await resp.json();
                const qOk = d.quality?.ok !== false;
                if (d.found && d.corners_norm) {
                  // Exponential smoothing for silky CamScanner hover feel
                  const prev = quadRef.current;
                  let smoothed = d.corners_norm;
                  let maxDelta = 1;
                  if (prev) {
                    maxDelta = Math.max(
                      ...d.corners_norm.map((p, i) =>
                        Math.hypot(p[0] - prev[i][0], p[1] - prev[i][1])
                      )
                    );
                    smoothed = d.corners_norm.map((p, i) => [
                      prev[i][0] * 0.35 + p[0] * 0.65,
                      prev[i][1] * 0.35 + p[1] * 0.65,
                    ]);
                  }
                  quadRef.current = smoothed;
                  if (maxDelta < 0.035 && qOk) stableCountRef.current += 1;
                  else stableCountRef.current = 0;

                  const isLocked = stableCountRef.current >= 2;
                  drawQuad(smoothed, isLocked, qOk);
                  setHud({
                    found: true,
                    method: d.method,
                    qualityOk: qOk,
                    blur: d.quality?.sharpness_laplacian ?? d.quality?.blur_score ?? null,
                    ms: d.latency_ms,
                    stable: stableCountRef.current,
                  });

                  if (
                    autoCapture &&
                    stableCountRef.current >= 3 &&
                    Date.now() - lastCaptureTsRef.current > 3500
                  ) {
                    lastCaptureTsRef.current = Date.now();
                    stableCountRef.current = 0;
                    const shot = await grab();
                    if (shot && !cancelled) onCapture(shot);
                  }
                } else {
                  quadRef.current = null;
                  stableCountRef.current = 0;
                  drawQuad(null, false, qOk);
                  setHud({
                    found: false,
                    method: "",
                    qualityOk: qOk,
                    blur: d.quality?.sharpness_laplacian ?? d.quality?.blur_score ?? null,
                    ms: d.latency_ms,
                    stable: 0,
                  });
                }
              }
            }
          } catch {}
        }
        await new Promise(r => setTimeout(r, 260));
      }
    };

    loop();
    return () => { cancelled = true; };
  }, [hoverEnabled, autoCapture, onCapture]);

  const choose = id => {
    setDeviceId(id);
    try { localStorage.setItem("webcamId", id); } catch {}
  };

  return (
    <div className="mt-8">
      <div className="row-wrap" style={{ marginBottom: 10 }}>
        <select className="select-compact" value={deviceId} onChange={e => choose(e.target.value)} style={{ maxWidth: 240 }}>
          <option value="">Default camera</option>
          {devices.map((d, i) => (
            <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>
          ))}
        </select>
        <button className="btn btn-primary" onClick={snap}>Capture Page</button>
        <label style={{ fontSize: 13, display: "inline-flex", alignItems: "center", gap: 5 }}>
          <input type="checkbox" checked={hoverEnabled} onChange={e => setHoverEnabled(e.target.checked)} />
          Live page border hover
        </label>
        <label style={{ fontSize: 13, display: "inline-flex", alignItems: "center", gap: 5 }}>
          <input type="checkbox" checked={autoCapture} onChange={e => setAutoCapture(e.target.checked)} disabled={!hoverEnabled} />
          Auto-capture when steady
        </label>
      </div>

      {error && <div className="alert alert-err" style={{ marginBottom: 8 }}>{error}</div>}

      <div className="scanner-stage">
        <video ref={videoRef} autoPlay playsInline muted className="scanner-video" />
        <canvas ref={overlayRef} className="scanner-overlay" />
        <div className="scanner-hud">
          <span className={`scanner-pill ${hud.found && hud.qualityOk ? "locked" : !hud.qualityOk ? "warn" : ""}`}>
            {hud.found
              ? !hud.qualityOk
                ? "Hold steady — focus soft"
                : hud.stable >= 2
                ? "Page locked ✓ Ready to capture"
                : "Page detected — aligning..."
              : "Point camera at a page..."}
          </span>
          {hud.blur != null && (
            <span className="scanner-pill">
              Sharpness: {Math.round(hud.blur)} {hud.ms ? `• ${Math.round(hud.ms)}ms` : ""}
            </span>
          )}
        </div>
      </div>
    </div>
  );
});

export default WebcamPanel;
