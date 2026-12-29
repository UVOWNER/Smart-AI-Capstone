import { execFileSync } from 'node:child_process';
import { createInterface } from 'node:readline/promises';
import { connectPico, picoSettings, picoIP } from './pico.js';

// Optional USB console view for Windows laptops without Thonny. Never write to the REPL.
function readUSB() {
  const script = String.raw`
    $ErrorActionPreference = 'Stop'
    $limit = [DateTime]::UtcNow.AddSeconds(15)
    do {
      $devices = @(Get-CimInstance Win32_PnPEntity -Filter "PNPClass = 'Ports' AND DeviceID LIKE 'USB%VID_2E8A&PID_0005%'" | Where-Object { $_.Status -eq 'OK' })
      if ($devices.Count -gt 0) { break }
      Start-Sleep -Milliseconds 350
    } while ([DateTime]::UtcNow -lt $limit)
    if ($devices.Count -ne 1 -or $devices[0].Name -notmatch '\((COM\d+)\)') { 'NO_PORT'; exit }
    $port = [System.IO.Ports.SerialPort]::new($Matches[1], 115200)
    $port.ReadTimeout = 600
    $port.DtrEnable = $true
    try {
      $port.Open()
      $until = [DateTime]::UtcNow.AddSeconds(32)
      while ([DateTime]::UtcNow -lt $until) {
        try { $line = $port.ReadLine() } catch [TimeoutException] { continue }
        if ($line -match 'Turner IP:\s*([\d.]+)\s*- API ready') { $Matches[1]; exit }
        if ($line -match 'WiFi failed \(code (-?\d+)\)') { 'WIFI:' + $Matches[1]; exit }
        if ($line -match 'Traceback \(most recent call last\)') { 'TRACEBACK'; exit }
      }
      'SILENT'
    } finally { $port.Dispose() }`;
  let result;
  try {
    result = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script],
      { encoding: 'utf8', timeout: 55000, stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  } catch { throw new Error('USB console unavailable. Close any serial editor, or enter the IP from its output.'); }
  if (result === 'NO_PORT') throw new Error('No single MicroPython Pico USB port found. Use a data cable or enter the IP manually.');
  if (result === 'TRACEBACK') throw new Error('The board reported a Python error. Inspect the traceback in the MicroPython console.');
  if (result.startsWith('WIFI:')) throw new Error(`Board reported WiFi failed (code ${result.slice(5)}). Check the hotspot and Wi-Fi credentials.`);
  if (result === 'SILENT') throw new Error('No startup line seen. This firmware prints the IP once. Check the hotspot device list or the serial console.');
  return picoIP(result);
}

const cli = createInterface({ input: process.stdin, output: process.stdout });
try {
  console.log('Smart Study - Pico 2 W connection check (GET only)');
  console.log('Disconnect motor and servo power first. The board moves the servo at boot.');
  console.log('Current TURN_URL: http://' + picoSettings().ip);
  let value = '';
  if (!process.argv.includes('--check')) {
    console.log('On your trusted hotspot, enter the Pico IP from "Turner IP: ... - API ready".');
    console.log('To listen for the startup line, close Thonny, type USB, then plug in the Pico with a data cable.');
    value = (await cli.question('Pico IP, USB, or Enter to test the current address: ')).trim();
    if (value.toUpperCase() === 'USB') {
      console.log('Connect the Pico now (15 seconds). Waiting for the startup message for up to 32 more seconds...');
      value = readUSB();
    }
    if (value && picoIP(value) !== picoSettings().ip) {
      value = picoIP(value);
      const answer = await cli.question(`Check ${value} and save it only if the Pico responds? [y/N] `);
      if (answer.trim().toLowerCase() !== 'y') throw new Error('Cancelled.');
    }
  }
  const { ip, changed, status } = await connectPico(value);
  console.log(`Pico online: ${ip}. Busy: ${status.busy}. Automatic mode: ${status.auto}.`);
  console.log(changed ? 'Saved TURN_URL in the exhibition server/.env. Open Teacher Portal > Hardware.' : 'The configured address works.');
} catch (e) {
  console.error(e.message);
  console.error('No settings changed. See hardware/README.md.');
  process.exitCode = 1;
} finally { cli.close(); }
