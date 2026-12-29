import { useEffect, useRef, useState } from "react";
import { API } from "./api";

const FIELDS = [
  ["rest_angle", "Rest angle (°)", 0, 180],
  ["turn_angle", "Turn angle (°)", 0, 180],
  ["motor_start_ms", "Motor head start (ms)", 0, 5000],
  ["arm_sweep_ms", "Arm sweep time (ms)", 200, 8000],
  ["motor_stop_ms", "Motor stop delay (ms)", 0, 5000],
  ["arm_return_ms", "Arm return time (ms)", 200, 5000],
];

async function call(path, method = "GET", body, signal) {
  const r = await fetch(`${API}${path}`, {
    method, signal, cache: 'no-store',
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error ?? `Error ${r.status}`);
  return d;
}

export default function TurnerPanel({ active }) {
  const [status, setStatus] = useState(null);
  const [online, setOnline] = useState(null);
  const [issue, setIssue] = useState('');
  const [cfg, setCfg] = useState(null);
  const [angle, setAngle] = useState(90);
  const [ms, setMs] = useState(500);
  const [working, setWorking] = useState("");
  const [msg, setMsg] = useState({ text: "", ok: true });
  const [camLive, setCamLive] = useState(false);
  const [camUrl, setCamUrl] = useState("");
  const [camFrame, setCamFrame] = useState(null);
  const [camErr, setCamErr] = useState("");
  const [camRot, setCamRot] = useState(180);
  const edited = useRef(false);

  useEffect(() => {
    if (!active) { setCamLive(false); return; }
    fetch(`${API}/api/cam/status`, { cache: "no-store" })
      .then(r => r.json())
      .then(d => { if (d.cam_url) setCamUrl(d.cam_url); })
      .catch(() => {});
  }, [active]);

  useEffect(() => {
    if (!active || !camLive) return;
    let stop = false, last = null;
    const ctrl = new AbortController();
    setCamErr("");
    (async () => {
      while (!stop) {
        try {
          const r = await fetch(`${API}/preview?rotate=${camRot}`, { cache: "no-store", signal: ctrl.signal });
          if (r.status === 200) {
            const u = URL.createObjectURL(await r.blob());
            if (stop) { URL.revokeObjectURL(u); break; }
            setCamFrame(u);
            setCamErr("");
            if (last) URL.revokeObjectURL(last);
            last = u;
          } else if (r.status !== 204) {
            const d = await r.json().catch(() => ({}));
            if (!stop) {
              if (d.cam_url) setCamUrl(d.cam_url);
              setCamErr(d.error || `ESP32-CAM preview failed (HTTP ${r.status}).`);
            }
          }
        } catch (e) {
          if (!stop && e.name !== "AbortError") setCamErr("Cannot contact local exhibition server.");
        }
        await new Promise(r2 => setTimeout(r2, 800));
      }
    })();
    return () => { stop = true; ctrl.abort(); if (last) URL.revokeObjectURL(last); setCamFrame(null); };
  }, [active, camLive, camRot]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let id;
    const tick = async () => {
      try {
        const s = await call("/api/turner/status", 'GET', undefined, controller.signal);
        if (controller.signal.aborted) return;
        if (!s.ok || !s.ip) throw new Error('Invalid Pico status. Check the exhibition server.');
        setStatus(s);
        setOnline(true);
        if (!s.config || !edited.current) setCfg(s.config);
      } catch (err) {
        if (controller.signal.aborted) return;
        setIssue(err.message === 'Failed to fetch' ? 'Cannot contact the exhibition server. Check START_EXHIBITION.bat.' : err.message);
        setOnline(false);
        setStatus(null);
      }
      if (!controller.signal.aborted) id = setTimeout(tick, 2500);
    };
    tick();
    return () => { controller.abort(); clearTimeout(id); };
  }, [active]);

  const act = async (label, fn) => {
    setWorking(label);
    setMsg({ text: "", ok: true });
    try { setMsg({ text: await fn(), ok: true }); }
    catch (e) { setMsg({ text: e.message, ok: false }); }
    finally { setWorking(""); }
  };

  const turn = () =>
    act("turn", async () => {
      const d = await call("/turn", "POST");
      return d.state === "stopped" ? "Controller reports stopped. Check the arm." : `Cycle complete (${d.turns} total). Check the page.`;
    });
  const stop = () =>
    call("/api/turner/stop", "POST")
      .then(() => setMsg({ text: "Stop request acknowledged. The arm may still return to rest. Verify motion has stopped.", ok: true }))
      .catch(e => setMsg({ text: e.message, ok: false }));
  const moveServo = () => act("servo", async () => (await call("/api/turner/servo", "POST", { angle }), `Servo moved to ${angle}°.`));
  const runMotor = () => act("motor", async () => (await call("/api/turner/motor", "POST", { ms }), `Motor ran for ${ms} ms.`));
  const save = () =>
    act("save", async () => {
      const body = Object.fromEntries(FIELDS.map(([k]) => [k, Number(cfg[k])]));
      const d = await call("/api/turner/config", "POST", body);
      setCfg(d.config);
      edited.current = false;
      return "Calibration saved permanently on Raspberry Pi Pico 2 W.";
    });
  const reset = () =>
    act("reset", async () => {
      const d = await call("/api/turner/config/reset", "POST");
      setCfg(d.config);
      edited.current = false;
      return "Calibration reset to factory defaults.";
    });

  const busy = !!working || !!status?.busy || !!status?.auto;
  const off = online !== true;

  return (
    <div>
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">IoT Hardware — Raspberry Pi Pico 2 W &amp; ESP32-CAM</h2>
            <p className="card-sub">Wireless page turner and camera checks. Use a physical power cut-off for emergencies.</p>
          </div>
          {online === null && <span className="badge badge-info">Checking Pico...</span>}
          {online === false && <span className="badge badge-err">Pico connection failed</span>}
          {online && status && (
            <span className="badge badge-ok">Online • {status.ip} • {status.turns} cycles • {status.auto ? 'Automatic' : status.busy ? 'Busy' : 'Idle'}</span>
          )}
        </div>

        {online === false && (
          <div className="alert alert-warn" role="status">
            <b>{issue}</b><br />
            Disconnect servo and motor power before restarting the Pico. Run <code>CONNECT_PICO.bat</code> in the exhibition folder and enter the address shown after <code>Turner IP:</code>. This panel retries automatically.
          </div>
        )}

        <div className="row-wrap mt-12">
          <button className="btn btn-primary" onClick={turn} disabled={off || busy}>
            {working === "turn" ? "Turning page..." : "Turn One Page"}
          </button>
          <button className="btn btn-danger" onClick={stop} disabled={off}>Request stop</button>
        </div>
        {msg.text && <div className={`alert ${msg.ok ? "alert-ok" : "alert-err"}`}>{msg.text}</div>}
      </div>

      <div className="card">
        <div className="row-between">
          <div>
            <h3 className="card-title">ESP32-CAM Live Preview</h3>
            <p className="card-sub">
              Configured address: <code>{camUrl || "server/.env"}</code> · Run <code>CONNECT_CAM.bat</code> to auto-find or update the camera IP without restarting.
            </p>
          </div>
          {camLive && !camErr && camFrame && <span className="badge badge-ok">Live</span>}
          {camLive && camErr && <span className="badge badge-err">Camera unreachable</span>}
        </div>
        <div className="row-wrap mt-8">
          <button className={`btn btn-sm ${camLive ? "btn-danger" : "btn-primary"}`} onClick={() => setCamLive(v => !v)}>
            {camLive ? "Stop Live Preview" : "Start Live Preview"}
          </button>
          <select className="select-compact" value={camRot} onChange={e => setCamRot(Number(e.target.value))}>
            <option value={0}>Rotate 0°</option>
            <option value={90}>Rotate 90°</option>
            <option value={180}>Rotate 180°</option>
            <option value={270}>Rotate 270°</option>
          </select>
        </div>
        {camErr && <div className="alert alert-warn mt-8">{camErr}</div>}
        {camLive && (
          <div className="mt-8">
            {camFrame
              ? <img src={camFrame} alt="ESP32-CAM live preview" style={{ maxWidth: "100%", maxHeight: 420, borderRadius: 8, border: "1px solid var(--border)" }} />
              : !camErr && <p className="card-sub">Connecting to ESP32-CAM...</p>}
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">Actuator Manual Calibration</h3>
          <label className="field-label">Servo Angle: <b>{angle}°</b></label>
          <input type="range" min="0" max="180" value={angle} onChange={e => setAngle(Number(e.target.value))} style={{ width: "100%" }} />
          <div className="row-wrap mt-8">
            <button className="btn btn-sm" onClick={moveServo} disabled={off || busy}>Move to {angle}°</button>
            {[0, 90, 180].map(a => (
              <button key={a} className="btn btn-ghost btn-sm" disabled={off || busy}
                onClick={() => { setAngle(a); act("servo", async () => (await call("/api/turner/servo", "POST", { angle: a }), `Servo moved to ${a}°.`)); }}>
                {a}°
              </button>
            ))}
          </div>

          <div className="mt-16">
            <label className="field-label">DC Feeder Motor Pulse (ms)</label>
            <div className="row-wrap">
              <input className="input" type="number" min="1" max="3000" step="1" value={ms} style={{ width: 110 }}
                onChange={e => setMs(Math.max(1, Math.min(3000, Number(e.target.value) || 1)))} />
              <button className="btn btn-sm" onClick={runMotor} disabled={off || busy}>Pulse Motor</button>
            </div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Image quality thresholds</h3>
          <p className="card-sub">Software checks on the central region. For the 15 clear photos and 30 generated controls, see Test results. Calibrate the mounted camera separately.</p>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, lineHeight: 1.7 }}>
            <li><b>Focus / Blur Sensor (Laplacian Variance):</b> Sharp pages ≥ 55.0; Blurry rejected &lt; 55.0.</li>
            <li><b>Blank Page Sensor (Adaptive Ink Ratio):</b> Rejects empty/blank pages with ink density &lt; 0.6%.</li>
            <li><b>Exposure:</b> Mean below 65, or above 242 with less than 0.2% dark pixels. Sparse bright sheets also need connected strokes.</li>
            <li><b>Page outline:</b> Detection checks four distinct convex corners. Check the crop visually before OCR.</li>
          </ul>
        </div>
      </div>

      <div className="card">
          <h3 className="card-title">Pico timing and angles</h3>
        {cfg ? (
          <>
            <div className="grid-3 mt-8">
              {FIELDS.map(([k, label, lo, hi]) => (
                <div key={k}>
                  <label className="field-label">{label}</label>
                  <input
                    className="input"
                    type="number" min={lo} max={hi} value={cfg[k]}
                    onChange={e => { edited.current = true; setCfg({ ...cfg, [k]: e.target.value }); }}
                  />
                </div>
              ))}
            </div>
            <div className="row-wrap mt-12">
              <button className="btn btn-primary btn-sm" onClick={save} disabled={off || busy}>Save to Pico Flash</button>
              <button className="btn btn-ghost btn-sm" onClick={reset} disabled={off || busy}>Reset Defaults</button>
            </div>
          </>
        ) : (
          <p className="card-sub" style={{ marginBottom: 0 }}>{online ? 'This firmware sets timing and angles in main.py. It does not support saving settings from the browser.' : 'Connect the Pico to see which settings its firmware supports.'}</p>
        )}
      </div>
    </div>
  );
}
