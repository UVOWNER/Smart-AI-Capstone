// Local ESP32-CAM setup & live settings loader (reads server/.env dynamically like pico.js).
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';

const envFile = fileURLToPath(new URL('./.env', import.meta.url));

function problem(message, status = 502) {
  return Object.assign(new Error(message), { status });
}

export function camIP(input) {
  const raw = String(input ?? '').trim();
  const match = raw.match(/\b(\d{1,3}(?:\.\d{1,3}){3})\b/);
  const ip = (match ? match[1] : raw)
    .replace(/^https?:\/\//i, '')
    .replace(/\/.*$/, '');
  if (!net.isIPv4(ip) || !/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip)) {
    throw problem('Enter a private IPv4 address for the ESP32-CAM (for example 192.168.137.244 or 10.227.68.x).');
  }
  return ip;
}

export function camSettings(file = envFile) {
  let text = '';
  let env = {};
  if (fs.existsSync(file)) {
    text = fs.readFileSync(file, 'utf8');
    env = parseEnv(text);
  }
  const rawUrl = (env.CAM_URL || process.env.CAM_URL || '').trim().replace(/\/+$/, '');
  const key = (env.DEVICE_KEY || process.env.DEVICE_KEY || '').trim();
  if (!rawUrl) throw problem('CAM_URL is missing in server/.env.');
  if (!key) throw problem('DEVICE_KEY is missing in server/.env.');
  const url = /^https?:\/\//i.test(rawUrl) ? rawUrl : `http://${rawUrl}`;
  const ip = rawUrl.replace(/^https?:\/\//i, '').replace(/[:/].*$/, '');
  return { text, url, ip, key };
}

export function isValidJpeg(buf, expectedLength = 0) {
  return (
    buf.length > 3000 &&
    buf[0] === 0xff &&
    buf[1] === 0xd8 &&
    buf.subarray(-64).includes(Buffer.from([0xff, 0xd9])) &&
    (!expectedLength || expectedLength === buf.length)
  );
}

export async function fetchCamJpeg(query, timeout = 8000, settings = camSettings()) {
  let r;
  let stage = 'connect';
  let expected = 0;
  let received = 0;
  try {
    const signal = AbortSignal.timeout(timeout);
    r = await fetch(`${settings.url}/capture?${query}`, {
      headers: { 'x-device-key': settings.key, Connection: 'close' },
      signal,
    });
    if (r.status === 401 || r.status === 403) {
      throw problem(`ESP32-CAM at ${settings.url} rejected DEVICE_KEY (HTTP ${r.status}). Check DEVICE_KEY in server/.env.`, 502);
    }
    if (!r.ok) {
      throw problem(`ESP32-CAM at ${settings.url} returned HTTP ${r.status}.`, 502);
    }
    stage = 'body';
    expected = Number(r.headers.get('content-length')) || 0;
    const chunks = [];
    const reader = r.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
    }
    const buf = Buffer.concat(chunks);
    if (!isValidJpeg(buf, expected)) {
      throw problem(`ESP32-CAM at ${settings.url} sent an incomplete or non-JPEG response (${buf.length}/${expected || '?'} bytes).`, 502);
    }
    return buf;
  } catch (err) {
    if (err.status) throw err;
    if (err.name === 'TimeoutError' || err.name === 'AbortError') {
      if (stage === 'body') {
        throw problem(`ESP32-CAM at ${settings.url} stalled mid-image (${received}/${expected || '?'} bytes received before timeout). Check Wi-Fi stability / hotspot / ESP32 power.`, 504);
      }
      throw problem(`ESP32-CAM at ${settings.url} timed out before responding. Check power, 2.4 GHz Wi-Fi, and run CONNECT_CAM.bat if its IP changed.`, 504);
    }
    const code = err.cause?.code || err.code || '';
    if (code === 'ECONNRESET') {
      throw problem(`ESP32-CAM at ${settings.url} reset the connection (${received}/${expected || '?'} bytes). Check 5V power / hotspot stability.`, 502);
    }
    if (code === 'ECONNREFUSED') {
      throw problem(`ESP32-CAM at ${settings.url} refused port 80. Verify the camera IP and firmware.`, 502);
    }
    throw problem(`Cannot reach ESP32-CAM at ${settings.url} (${code || err.message}).`, 502);
  }
}

export async function checkCam({ ip, key }, timeout = 5500) {
  const cleanIp = camIP(ip);
  const url = `http://${cleanIp}`;
  const buf = await fetchCamJpeg('size=vga&q=20&fast=1', timeout, { url, ip: cleanIp, key });
  return { ip: cleanIp, url, bytes: buf.length };
}

export function saveCamIP(input, file = envFile) {
  const ip = camIP(input);
  const current = camSettings(file);
  if (ip === current.ip) return { ip, changed: false };
  const line = /^([ \t]*CAM_URL[ \t]*=[ \t]*)(["']?)(?:https?:\/\/)?[\d.]+\/?\2([ \t]*(?:#.*)?)$/gm;
  if (current.text.match(line)?.length !== 1) {
    throw problem('Expected one CAM_URL assignment in server/.env.');
  }
  const updated = current.text.replace(line, `$1$2http://${ip}$2$3`);
  if (parseEnv(updated).CAM_URL !== `http://${ip}` || fs.readFileSync(file, 'utf8') !== current.text) {
    throw problem('Settings changed during update. Please try again.');
  }
  const temp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(temp, updated, { flag: 'wx', mode: 0o600 });
  try {
    fs.renameSync(temp, file);
  } finally {
    fs.rmSync(temp, { force: true });
  }
  return { ip, changed: true };
}

export function activePrivateSubnets() {
  const ifaces = os.networkInterfaces();
  const seen = new Map();
  for (const [name, list] of Object.entries(ifaces)) {
    for (const info of list || []) {
      if (info.family !== 'IPv4' || info.internal) continue;
      if (!/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(info.address)) continue;
      const prefix = info.address.split('.').slice(0, 3).join('.');
      if (!seen.has(prefix)) seen.set(prefix, { name, localIp: info.address, prefix });
    }
  }
  return [...seen.values()];
}

function scanPort80(prefix, localIp, timeoutMs = 3000) {
  return new Promise(resolve => {
    const open = [];
    let pending = 254;
    for (let i = 1; i <= 254; i++) {
      const ip = `${prefix}.${i}`;
      if (ip === localIp) {
        if (--pending === 0) resolve(open);
        continue;
      }
      const sock = new net.Socket();
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        sock.destroy();
        if (--pending === 0) resolve(open);
      };
      sock.setTimeout(timeoutMs);
      sock.on('connect', () => { open.push(ip); finish(); });
      sock.on('timeout', finish);
      sock.on('error', finish);
      sock.connect(80, ip);
    }
  });
}

export async function probeCamRoot(ip, timeout = 6000) {
  const cleanIp = camIP(ip);
  const r = await fetch(`http://${cleanIp}/`, {
    headers: { Connection: 'close' },
    signal: AbortSignal.timeout(timeout),
  });
  if (!r.ok) return false;
  const text = (await r.text()).toLowerCase();
  return text.includes('esp32') && text.includes('camera');
}

export async function discoverCam(key) {
  const subnets = activePrivateSubnets();
  const checked = [];
  const matches = [];
  const rootOnly = [];
  for (const sub of subnets) {
    const openIps = await scanPort80(sub.prefix, sub.localIp);
    for (const ip of openIps) {
      checked.push(ip);
      try {
        const res = await checkCam({ ip, key }, 9000);
        matches.push(res);
      } catch (err) {
        try {
          if (await probeCamRoot(ip, 6000)) {
            rootOnly.push({ ip, url: `http://${ip}`, error: err.message });
          }
        } catch {}
      }
    }
  }
  return { subnets, checked, matches, rootOnly };
}
