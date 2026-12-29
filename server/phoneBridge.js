// Instant Phone-to-Laptop Photo Bridge (LAN-only dedicated server on port 3012).
// Keeps the main Smart Study app strictly loopback-only on 127.0.0.1:3011 while
// letting a phone on the same Wi-Fi/hotspot snap a photo straight into Scan!
import crypto from 'node:crypto';
import { execFile } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import multer from 'multer';
import sharp from 'sharp';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const PYTHON = path.join(ROOT, '.venv', 'Scripts', 'python.exe');
const PHONE_PORT = Number(process.env.PHONE_BRIDGE_PORT || 3012);
const TOKEN = crypto.randomBytes(10).toString('hex');

const MAX_PHOTOS = 12;
let seqCounter = 0;
const inbox = new Map(); // seq -> { seq, buf, mime, size, ts }
const sseClients = new Set();
const qrCache = new Map(); // url -> Buffer (PNG)

function listLanEndpoints() {
  const ifaces = os.networkInterfaces();
  const list = [];
  for (const [name, entries] of Object.entries(ifaces)) {
    for (const info of entries || []) {
      if (info.family !== 'IPv4' || info.internal) continue;
      if (!/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(info.address)) continue;
      const isHotspot = info.address === '192.168.137.1';
      list.push({
        ip: info.address,
        iface: name,
        label: isHotspot ? `Laptop Hotspot (${info.address})` : `Wi-Fi / LAN (${info.address})`,
        priority: isHotspot ? 0 : 1,
        url: `http://${info.address}:${PHONE_PORT}/phone?t=${TOKEN}`,
      });
    }
  }
  list.sort((a, b) => a.priority - b.priority || a.ip.localeCompare(b.ip));
  return list;
}

function generateQrPng(text) {
  if (qrCache.has(text)) return Promise.resolve(qrCache.get(text));
  return new Promise((resolve, reject) => {
    const script = [
      'import io, sys, qrcode',
      'qr = qrcode.QRCode(box_size=8, border=2)',
      'qr.add_data(sys.argv[1])',
      'qr.make(fit=True)',
      'img = qr.make_image(fill_color="black", back_color="white")',
      'buf = io.BytesIO(); img.save(buf, format="PNG")',
      'sys.stdout.buffer.write(buf.getvalue())',
    ].join('; ');
    execFile(
      PYTHON,
      ['-I', '-B', '-c', script, text],
      { encoding: 'buffer', maxBuffer: 2 * 1024 * 1024, timeout: 8000 },
      (err, stdout) => {
        if (err || !stdout?.length) return reject(err || new Error('QR generation failed'));
        if (qrCache.size > 32) qrCache.clear();
        qrCache.set(text, stdout);
        resolve(stdout);
      }
    );
  });
}

function mobileCameraHtml(token) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Smart Study AI — Phone Snap</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: #0b1220; color: #f1f5f9; min-height: 100dvh;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 20px;
  }
  .card {
    width: 100%; max-width: 420px; background: #131d33;
    border: 1px solid #243352; border-radius: 18px; padding: 22px 20px;
    box-shadow: 0 18px 40px rgba(0,0,0,.45); text-align: center;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(16,185,129,.15); color: #34d399;
    border: 1px solid rgba(16,185,129,.35); border-radius: 999px;
    padding: 4px 12px; font-size: 12px; font-weight: 700; margin-bottom: 12px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; }
  h1 { margin: 0 0 6px; font-size: 21px; }
  .sub { margin: 0 0 18px; font-size: 13.5px; color: #94a3b8; line-height: 1.5; }
  .btn-wrap {
    position: relative; overflow: hidden; display: block; width: 100%;
    border-radius: 14px; margin-bottom: 11px;
  }
  .btn-snap {
    display: block; width: 100%; padding: 18px 16px; border-radius: 14px;
    background: linear-gradient(135deg, #10b981, #059669); color: #fff;
    font-size: 17px; font-weight: 800; border: none;
    box-shadow: 0 8px 22px rgba(16,185,129,.32); pointer-events: none;
  }
  .btn-gallery {
    display: block; width: 100%; padding: 14px 16px; border-radius: 12px;
    background: #1d2a45; color: #e2e8f0; border: 1px solid #30456e;
    font-size: 14.5px; font-weight: 700; pointer-events: none;
  }
  .file-overlay {
    position: absolute; inset: 0; width: 100%; height: 100%;
    opacity: 0.001; cursor: pointer; z-index: 5; font-size: 100px;
  }
  .tip {
    margin-top: 12px; font-size: 11.5px; color: #94a3b8; line-height: 1.45;
  }
  .status {
    margin-top: 14px; padding: 11px 12px; border-radius: 10px; font-size: 13.5px;
    font-weight: 600; display: none; line-height: 1.45;
  }
  .status.ok { display: block; background: rgba(16,185,129,.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); }
  .status.err { display: block; background: rgba(239,68,68,.16); color: #fca5a5; border: 1px solid rgba(239,68,68,.35); }
  .status.wait { display: block; background: rgba(56,189,248,.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,.32); }
  .thumb {
    margin-top: 14px; width: 100%; max-height: 240px; object-fit: contain;
    border-radius: 10px; border: 1px solid #2b3c60; display: none;
  }
  .count { margin-top: 10px; font-size: 12px; color: #94a3b8; }
</style>
</head>
<body>
  <div class="card">
    <div class="badge"><span class="dot"></span>Connected to Smart Study AI</div>
    <h1>Phone Instant Scan</h1>
    <p class="sub">Take a photo of the page — it appears automatically on the laptop.<br>صوّر الورقة بالموبايل وهتوصل فورًا على اللابتوب.</p>

    <div class="btn-wrap">
      <div class="btn-snap">
        Take Photo &amp; Send Now<br><span style="font-size:13px;font-weight:600;opacity:.92">التقط صورة وأرسلها فورًا</span>
      </div>
      <input id="camInput" class="file-overlay" type="file" accept="image/*" capture="environment">
    </div>

    <div class="btn-wrap">
      <div class="btn-gallery">
        Camera / Gallery (Compatible)<br><span style="font-size:12px;font-weight:500;opacity:.85">الكاميرا أو المعرض (لو الزر الأول لم يفتح)</span>
      </div>
      <input id="galInput" class="file-overlay" type="file" accept="image/*">
    </div>

    <div id="status" class="status"></div>
    <img id="thumb" class="thumb" alt="Last sent photo">
    <div id="count" class="count">Ready · No photos sent yet</div>
    <div class="tip">If your QR scanner opened a mini preview window, tap <b>⋮ → Open in Chrome / Safari</b>.<br>لو فتحت الرابط داخل برنامج الـ QR، اختر <b>فتح في Chrome / Safari</b>.</div>
  </div>

<script>
  const TOKEN = ${JSON.stringify(token)};
  const statusEl = document.getElementById('status');
  const thumbEl = document.getElementById('thumb');
  const countEl = document.getElementById('count');
  let sentCount = 0;

  function setStatus(cls, text) {
    statusEl.className = 'status ' + cls;
    statusEl.textContent = text;
  }

  async function uploadFile(file) {
    if (!file) return;
    setStatus('wait', 'Sending photo to laptop... / جاري إرسال الصورة...');
    try {
      const previewUrl = URL.createObjectURL(file);
      thumbEl.src = previewUrl;
      thumbEl.style.display = 'block';
    } catch {}
    try {
      const fd = new FormData();
      fd.append('photo', file, file.name || 'phone.jpg');
      const r = await fetch('/phone/upload?t=' + encodeURIComponent(TOKEN), { method: 'POST', body: fd });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
      sentCount += 1;
      setStatus('ok', 'Sent to Smart Study AI! ✓ Ready for next page. / وصلت للتطبيق بنجاح ✓');
      countEl.textContent = sentCount + ' photo(s) sent this session · #' + d.seq;
    } catch (err) {
      setStatus('err', 'Send failed: ' + err.message + '. Check that phone & laptop share the same Wi-Fi/hotspot.');
    }
  }

  function bindInput(id) {
    const el = document.getElementById(id);
    el.addEventListener('click', () => {
      setStatus('wait', 'Opening camera / picker... / جاري فتح الكاميرا...');
    });
    el.addEventListener('change', e => {
      const f = e.target.files?.[0];
      e.target.value = '';
      if (f) uploadFile(f);
    });
  }
  bindInput('camInput');
  bindInput('galInput');
</script>
</body>
</html>`;
}

export function attachPhoneBridge(localApp) {
  let bridgeListening = false;
  let bridgeError = '';

  // 1) Localhost-only API endpoints on 127.0.0.1:3011 for the React frontend
  localApp.get('/api/phone/info', (_req, res) => {
    res.set('Cache-Control', 'no-store').json({
      ok: bridgeListening,
      error: bridgeError || undefined,
      port: PHONE_PORT,
      latestSeq: seqCounter,
      urls: listLanEndpoints(),
    });
  });

  localApp.get('/api/phone/qr.png', async (req, res) => {
    const urls = listLanEndpoints();
    const requested = String(req.query.url || '').trim();
    const allowed = urls.find(u => u.url === requested)?.url || urls[0]?.url;
    if (!allowed) return res.status(404).json({ error: 'No active Wi-Fi or Hotspot network found on this laptop.' });
    try {
      const png = await generateQrPng(allowed);
      res.set('Content-Type', 'image/png').set('Cache-Control', 'no-store').send(png);
    } catch (e) {
      res.status(500).json({ error: e.message });
    }
  });

  localApp.get('/api/phone/events', (req, res) => {
    res.set({
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
    });
    res.flushHeaders?.();
    res.write(`data: ${JSON.stringify({ type: 'hello', latestSeq: seqCounter })}\n\n`);
    sseClients.add(res);
    const ping = setInterval(() => {
      try { res.write(': ping\n\n'); } catch {}
    }, 20000);
    req.on('close', () => {
      clearInterval(ping);
      sseClients.delete(res);
    });
  });

  localApp.get('/api/phone/latest', (_req, res) => {
    res.set('Cache-Control', 'no-store').json({ latestSeq: seqCounter });
  });

  localApp.get('/api/phone/photo/:seq', (req, res) => {
    const seq = Number(req.params.seq);
    const item = inbox.get(seq);
    if (!item) return res.status(404).json({ error: 'Photo expired or not found.' });
    res.set('Content-Type', item.mime).set('Cache-Control', 'no-store').send(item.buf);
  });

  // 2) Dedicated LAN-facing Phone Upload Mini-Server on 0.0.0.0:3012
  const lanApp = express();
  const phoneUpload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 15 * 1024 * 1024, files: 1 } });

  const checkToken = (req, res, next) => {
    const t = String(req.query.t || '');
    if (t.length !== TOKEN.length || !crypto.timingSafeEqual(Buffer.from(t), Buffer.from(TOKEN))) {
      return res.status(403).send('Invalid or expired QR link. Please scan the latest QR code on the laptop.');
    }
    next();
  };

  lanApp.get('/phone', checkToken, (_req, res) => {
    res.set('Content-Type', 'text/html; charset=utf-8').set('Cache-Control', 'no-store').send(mobileCameraHtml(TOKEN));
  });

  lanApp.post('/phone/upload', checkToken, phoneUpload.single('photo'), async (req, res) => {
    try {
      if (!req.file?.buffer?.length) return res.status(400).json({ error: 'No image received' });
      // Auto-orient EXIF & normalize to clean high-res JPEG (<= 2400px) so HEIC/PNG/huge phone shots work cleanly
      const buf = await sharp(req.file.buffer)
        .rotate()
        .resize({ width: 2400, height: 2400, fit: 'inside', withoutEnlargement: true })
        .jpeg({ quality: 92 })
        .toBuffer();

      const seq = ++seqCounter;
      const item = { seq, buf, mime: 'image/jpeg', size: buf.length, ts: Date.now() };
      inbox.set(seq, item);
      while (inbox.size > MAX_PHOTOS) {
        const oldest = inbox.keys().next().value;
        inbox.delete(oldest);
      }

      const payload = `data: ${JSON.stringify({ type: 'photo', seq, size: buf.length, ts: item.ts })}\n\n`;
      for (const client of sseClients) {
        try { client.write(payload); } catch {}
      }
      console.log(`[phone-bridge] received photo #${seq} (${buf.length} bytes)`);
      res.json({ ok: true, seq, size: buf.length });
    } catch (e) {
      console.warn('[phone-bridge] upload error:', e.message);
      res.status(400).json({ error: 'Could not process image: ' + e.message });
    }
  });

  const server = lanApp.listen(PHONE_PORT, '0.0.0.0', () => {
    bridgeListening = true;
    console.log(`Phone bridge on 0.0.0.0:${PHONE_PORT}`);
  });
  server.on('error', err => {
    bridgeListening = false;
    bridgeError = err.message;
    console.warn(`[phone-bridge] could not bind port ${PHONE_PORT}: ${err.message}`);
  });
}
