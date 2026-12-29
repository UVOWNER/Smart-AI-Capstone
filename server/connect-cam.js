import { execFileSync } from 'node:child_process';
import { createInterface } from 'node:readline/promises';
import { activePrivateSubnets, camIP, camSettings, checkCam, discoverCam, saveCamIP } from './cam.js';

function getWifiBandHint() {
  try {
    const out = execFileSync('netsh', ['wlan', 'show', 'interfaces'], { encoding: 'utf8', timeout: 4000 });
    const ssid = (out.match(/^\s*SSID\s*:\s*(.+)$/m) || [])[1]?.trim();
    const band = (out.match(/^\s*Band\s*:\s*(.+)$/m) || [])[1]?.trim();
    return { ssid, band };
  } catch {
    return {};
  }
}

const cli = createInterface({ input: process.stdin, output: process.stdout });
try {
  const current = camSettings();
  const subnets = activePrivateSubnets();
  const wifi = getWifiBandHint();

  console.log('Smart Study - ESP32-CAM Connection Helper');
  console.log('Current CAM_URL:', current.url);
  if (wifi.ssid) {
    console.log(`Current Wi-Fi:   ${wifi.ssid}${wifi.band ? ` (${wifi.band})` : ''}`);
    if (wifi.band && /5\s*GHz/i.test(wifi.band)) {
      console.log('WARNING: Wi-Fi is on 5 GHz! ESP32-CAM ONLY supports 2.4 GHz Wi-Fi.');
      console.log('         Switch your phone/laptop hotspot band to 2.4 GHz so the camera can connect.');
    }
  }
  if (subnets.length) {
    console.log('Active subnets: ', subnets.map(s => `${s.prefix}.x (this laptop: ${s.localIp})`).join(', '));
  }

  let targetIp = current.ip;
  if (!process.argv.includes('--check')) {
    console.log('');
    console.log('Options:');
    console.log('  - Type AUTO to scan your current Wi-Fi network for the ESP32-CAM automatically');
    console.log('  - Type/paste the camera IP (e.g. 10.227.68.120 or 192.168.137.244)');
    console.log('  - Press Enter to test the current CAM_URL');
    const answer = (await cli.question('\nESP32-CAM IP, AUTO, or Enter: ')).trim();

    if (answer.toUpperCase() === 'AUTO' || answer.toUpperCase() === 'A') {
      console.log('Scanning local network(s) for ESP32-CAM on port 80...');
      const { matches, checked, rootOnly } = await discoverCam(current.key);
      if (!matches.length) {
        if (rootOnly?.length) {
          const found = rootOnly[0];
          saveCamIP(found.ip);
          console.log(`Found ESP32-CAM at ${found.url} (saved to server/.env), BUT /capture failed:`);
          throw new Error(found.error);
        }
        console.log(`Checked ${checked.length} port-80 device(s); no ESP32-CAM responded.`);
        throw new Error('ESP32-CAM not found on the current Wi-Fi network. Make sure it is powered on and connected to a 2.4 GHz hotspot shared with this laptop.');
      }
      targetIp = matches[0].ip;
      console.log(`Found ESP32-CAM at http://${targetIp} (${matches[0].bytes} byte JPEG test frame)!`);
    } else if (answer) {
      targetIp = camIP(answer);
    }
  }

  console.log(`Testing ESP32-CAM at http://${targetIp} ...`);
  const res = await checkCam({ ip: targetIp, key: current.key });
  const saved = saveCamIP(res.ip);
  console.log(`ESP32-CAM ONLINE at ${res.url} (valid ${res.bytes}-byte JPEG frame received!).`);
  if (saved.changed) {
    console.log('Saved new CAM_URL to server/.env. Live Preview in the browser will pick it up immediately!');
  } else {
    console.log('Configured CAM_URL works. Open the browser and click Start Live Preview.');
  }
} catch (e) {
  console.error('\nERROR:', e.message);
  console.error('Checklist:');
  console.error('  1. Hotspot MUST be 2.4 GHz (not 5 GHz).');
  console.error('  2. ESP32-CAM must be powered with a stable 5V supply and reset after turning on the hotspot.');
  console.error('  3. Laptop and ESP32-CAM must be on the SAME hotspot (client/AP isolation OFF).');
  process.exitCode = 1;
} finally {
  cli.close();
}
