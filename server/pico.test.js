// Local protocol fixtures only. No real device, credentials or HTTP connection.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { checkPico, connectPico, picoIP, picoSettings } from './pico.js';

const before = 'DEVICE_KEY=fixture\r\nTURN_URL="http://192.168.1.20"  # Pico\r\nCAM_URL=http://192.168.1.18\r\n';
const ip = '192.168.1.23';
const root = { ok: true, name: 'page turner' };
const status = { ok: true, ip, turns: 2, auto: false, busy: false, action: 'idle', last: 'none' };
function fixture(t) {
  const dir = fs.mkdtempSync(fileURLToPath(new URL('../runtime/tmp/pico-', import.meta.url)));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = `${dir}/.env`;
  fs.writeFileSync(file, before);
  return file;
}

test('accept a console line or private address; reject paths and non-local targets', () => {
  assert.equal(picoIP(`Turner IP: ${ip} - API ready`), ip);
  assert.equal(picoIP(`http://${ip}/`), ip);
  for (const text of ['192.168.1.23/turn', '127.0.0.1', '1.2.3.4', '10.1.2.333', 'example.org', '192.168.1.2:80']) {
    assert.throws(() => picoIP(text));
  }
});

test('check identity and status with GET only, change only TURN_URL, reread after saving', async t => {
  const file = fixture(t);
  const calls = [];
  const request = async (url, opts) => {
    calls.push([url, opts.method, opts.headers, opts.redirect]);
    return Response.json(url.endsWith('/status') ? status : root);
  };
  const result = await connectPico(ip, file, request);
  assert.equal(result.changed, true);
  assert.deepEqual(calls, [[`http://${ip}/`, 'GET', undefined, 'manual'], [`http://${ip}/status`, 'GET', {'x-device-key': 'fixture'}, 'manual']]);
  assert.equal(fs.readFileSync(file, 'utf8'), before.replace('192.168.1.20', ip));
  assert.deepEqual(await checkPico(picoSettings(file), request), status);
  assert.equal((await connectPico('', file, request)).changed, false);
});

test('wrong device, bad JSON, timeout or redirect: no key sent and no file changes', async t => {
  const file = fixture(t);
  for (const get of [() => Response.json({ok:true,name:'camera'}), () => new Response('html'),
    () => { throw new Error('timeout'); }, () => new Response(null,{status:302})]) {
    const calls = [];
    await assert.rejects(connectPico(ip, file, async (url, opts) => { calls.push(opts.headers); return get(); }));
    assert.deepEqual(calls, [undefined]);
    assert.equal(fs.readFileSync(file, 'utf8'), before);
  }
});

test('bad key, wrong reported IP, missing fields and active mechanisms cannot change the address', async t => {
  const file = fixture(t);
  for (const [reply, msg] of [[new Response(null,{status:401}), /rejected/], [Response.json({...status, ip:'192.168.1.10'}), /firmware/],
    [Response.json({ok:true, ip}), /firmware/], [Response.json({...status, auto:true}), /idle/], [Response.json({...status, busy:true}), /idle/]]) {
    await assert.rejects(connectPico(ip, file, async url => url.endsWith('/status') ? reply : Response.json(root)), msg);
    assert.equal(fs.readFileSync(file, 'utf8'), before);
  }
});
