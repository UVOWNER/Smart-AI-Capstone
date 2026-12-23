import { useEffect, useRef, useState } from "react";
import { API } from "./api";

/**
 * CamScanner-style Interactive 4-Corner Perspective Crop & Filter Editor:
 * - Drag any of the 4 page corners (touch + mouse)
 * - Rotate 90° left / 90° right / 180°
 * - Switch filter: Magic Color (Shadow-Free) | Crisp B&W | Original
 * - Applies true OpenCV perspective warp + shadow removal via /api/scan
 */
export default function ImageEditor({ origBlob, src, initialCorners, initialMode = "color", onDone, onCancel }) {
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const activeIdx = useRef(-1);

  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [rot, setRot] = useState(0);
  const [mode, setMode] = useState(initialMode);
  const [corners, setCorners] = useState(
    initialCorners && initialCorners.length === 4
      ? initialCorners
      : [
          [0.05, 0.05],
          [0.95, 0.05],
          [0.95, 0.95],
          [0.05, 0.95],
        ]
  );

  useEffect(() => {
    const img = new Image();
    img.onload = () => { imgRef.current = img; setLoaded(true); };
    img.src = src;
  }, [src]);

  useEffect(() => {
    if (!loaded || !imgRef.current || !canvasRef.current) return;
    const img = imgRef.current;
    const c = canvasRef.current;
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    const pts = corners.map(([nx, ny]) => [nx * c.width, ny * c.height]);

    // Darken exterior around the quadrilateral
    ctx.save();
    ctx.fillStyle = "rgba(2, 6, 23, 0.45)";
    ctx.beginPath();
    ctx.rect(0, 0, c.width, c.height);
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[3][0], pts[3][1]);
    ctx.lineTo(pts[2][0], pts[2][1]);
    ctx.lineTo(pts[1][0], pts[1][1]);
    ctx.closePath();
    ctx.fill("evenodd");

    // Glowing green quad outline
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.lineWidth = Math.max(4, c.width / 220);
    ctx.strokeStyle = "#10b981";
    ctx.stroke();

    // Large draggable corner circles
    const r = Math.max(16, c.width / 42);
    pts.forEach(([x, y], idx) => {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.fill();
      ctx.lineWidth = Math.max(4, c.width / 260);
      ctx.strokeStyle = "#4f46e5";
      ctx.stroke();
      ctx.fillStyle = "#0f172a";
      ctx.font = `bold ${Math.round(r * 0.9)}px system-ui`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), x, y);
    });
    ctx.restore();
  }, [loaded, corners]);

  const toNorm = e => {
    const c = canvasRef.current;
    const rect = c.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return [nx, ny];
  };

  const onDown = e => {
    const [nx, ny] = toNorm(e);
    let best = -1;
    let bestDist = 0.09;
    corners.forEach(([cx, cy], idx) => {
      const d = Math.hypot(cx - nx, cy - ny);
      if (d < bestDist) { bestDist = d; best = idx; }
    });
    if (best >= 0) {
      activeIdx.current = best;
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const onMove = e => {
    if (activeIdx.current < 0) return;
    const [nx, ny] = toNorm(e);
    setCorners(prev => prev.map((p, i) => (i === activeIdx.current ? [nx, ny] : p)));
  };

  const onUp = () => { activeIdx.current = -1; };

  const apply = async () => {
    setBusy(true);
    setErr("");
    try {
      let blobToSend = origBlob;
      if (!blobToSend) {
        const res = await fetch(src);
        blobToSend = await res.blob();
      }
      const fd = new FormData();
      fd.append("image", blobToSend, "page.jpg");
      fd.append("enhance", mode === "original" ? "0" : "1");
      fd.append("mode", mode);
      fd.append("auto_orient", "0");
      fd.append("corners", JSON.stringify(corners));
      fd.append("rotate_deg", String(rot));

      const r = await fetch(`${API}/api/scan`, { method: "POST", body: fd });
      if (!r.ok) throw new Error(`Warp failed (${r.status})`);
      const outBlob = await r.blob();
      onDone(outBlob, { corners, mode, rot });
    } catch (e2) {
      setErr(e2.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card" style={{ marginTop: 10, padding: 14, background: "var(--surface-alt)" }}>
      <div className="row-between" style={{ marginBottom: 10 }}>
        <div className="row-wrap">
          <button className="btn btn-sm" type="button" onClick={() => setRot(r => (r + 270) % 360)}>↺ 90°</button>
          <button className="btn btn-sm" type="button" onClick={() => setRot(r => (r + 90) % 360)}>↻ 90°</button>
          <button className="btn btn-sm" type="button" onClick={() => setRot(r => (r + 180) % 360)}>⇅ 180°</button>
          {rot !== 0 && <span className="badge badge-info">Rotate: {rot}°</span>}
        </div>
        <div className="row-wrap">
          <select className="select-compact" value={mode} onChange={e => setMode(e.target.value)}>
            <option value="color">Magic Color (Shadow-Free)</option>
            <option value="bw">Crisp B&amp;W Document</option>
            <option value="original">Original Color</option>
          </select>
          <button className="btn btn-sm" type="button" onClick={() => setCorners([[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]])}>Full Frame</button>
          <button className="btn btn-primary btn-sm" type="button" disabled={busy} onClick={apply}>
            {busy ? "Warping..." : "Apply Crop & Filter"}
          </button>
          <button className="btn btn-ghost btn-sm" type="button" onClick={onCancel}>Cancel</button>
        </div>
      </div>

      <div style={{ fontSize: 12.5, color: "var(--text-muted)", marginBottom: 8 }}>
        Drag the 4 numbered corners to align with the paper edges — OpenCV will straighten perspective &amp; remove shadows.
      </div>
      {err && <div className="alert alert-err" style={{ marginBottom: 8 }}>{err}</div>}
      <canvas
        ref={canvasRef}
        style={{ width: "100%", borderRadius: 10, touchAction: "none", cursor: "grab", display: "block" }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
      />
    </div>
  );
}
