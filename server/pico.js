// Local Pico setup. Only check the single address supplied by the operator.
import fs from 'node:fs';
import { isIPv4 } from 'node:net';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';

const envFile = fileURLToPath(new URL('./.env', import.meta.url));

function problem(message, status = 502) {
  return Object.assign(new Error(message), { status });
}

export function picoIP(input) {
  const ip = input.trim().replace(/^Turner IP:\s*/i, '').replace(/\s*-\s*API ready$/i, '')
    .replace(/^http:\/\//i, '').replace(/\/$/, '');
  if (!isIPv4(ip) || !/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip)) {
    throw problem('Enter the private IPv4 address printed by the Pico, without /status or a port.');
  }
  return ip;
}

export function picoSettings(file = envFile) {
  const text = fs.readFileSync(file, 'utf8');
  const env = parseEnv(text);
  if (!env.DEVICE_KEY) throw problem('DEVICE_KEY is missing in server/.env.');
  return { text, ip: picoIP(env.TURN_URL || ''), key: env.DEVICE_KEY };
}

export async function checkPico({ ip, key }, request = fetch) {
  const url = `http://${picoIP(ip)}`;
  const signal = AbortSignal.timeout(4500);
  async function get(path, headers) {
    let response;
    try {
      response = await request(url + path, { method: 'GET', headers, redirect: 'manual', signal });
      if (response.status === 401 || response.status === 403) {
        throw problem(`Pico at ${ip} rejected the device key. Check DEVICE_KEY in main.py and server/.env.`);
      }
      if (!response.ok) throw problem(`${ip} returned HTTP ${response.status} for ${path}. Check the Pico IP and firmware.`);
      return await response.json();
    } catch (err) {
      if (err.status) throw err;
      if (err instanceof SyntaxError) throw problem(`${ip} did not return Pico JSON for ${path}. Check the device address.`);
      if (err.cause?.code === 'ECONNREFUSED') throw problem(`${ip} refused port 80. Check that main.py printed API ready.`);
      throw problem(`No response from ${ip}${path} on port 80. Check the current Pico IP, Wi-Fi and hotspot client isolation.`, 504);
    }
  }
  // Check the public root before using the configured key on a potentially reassigned address.
  const root = await get('/');
  if (root?.name !== 'page turner' || root.ok !== true) throw problem(`${ip} does not identify as the page turner. Check the IP.`);
  const s = await get('/status', { 'x-device-key': key });
  if (s?.ok !== true || s.ip !== ip || typeof s.busy !== 'boolean' || typeof s.auto !== 'boolean' || !Number.isInteger(s.turns)) {
    throw problem(`The response from ${ip}/status does not match this Pico firmware. Check its current IP.`);
  }
  return s;
}

// The CLI is the only writer. Never expose a URL-editing or discovery endpoint on the web server.
export async function connectPico(input, file = envFile, request = fetch) {
  const current = picoSettings(file);
  const ip = input.trim() ? picoIP(input) : current.ip;
  const status = await checkPico({ ip, key: current.key }, request);
  if (ip === current.ip) return { ip, changed: false, status };
  if (status.busy || status.auto) throw problem('The Pico reports motion or automatic mode. Make the mechanism safe and idle first.');
  const line = /^([ \t]*TURN_URL[ \t]*=[ \t]*)(["']?)(?:http:\/\/)?[\d.]+\/?\2([ \t]*(?:#.*)?)$/gm;
  if (current.text.match(line)?.length !== 1) throw problem('Expected one TURN_URL assignment in server/.env.');
  const updated = current.text.replace(line, `$1$2http://${ip}$2$3`);
  if (parseEnv(updated).TURN_URL !== `http://${ip}` || fs.readFileSync(file, 'utf8') !== current.text) {
    throw problem('Settings changed during the check. Please try again.');
  }
  const temp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(temp, updated, { flag: 'wx', mode: 0o600 });
  try { fs.renameSync(temp, file); } finally { fs.rmSync(temp, { force: true }); }
  return { ip, changed: true, status };
}
