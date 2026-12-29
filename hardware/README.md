# IoT Hardware Integration (Zero Arduino Boards)

Use the camera and Pico on a trusted, shared Wi-Fi network. The following Pico instructions match the supplied 415-line MicroPython main.py. Use the calibration form in EXHIBITION_PACKAGE to record physical observations.

## 1. ESP32-CAM (AI-Thinker OV2640) — Wireless Optical Capture
- **Mounting:** The software requests a 180° image rotation for the inverted mount. Check the printed target on the rig before use.
- **Expected HTTP Endpoint (`CAM_URL` in `server/.env`):**
  - `GET /capture?size=uxga&q=10&flash=0` (authenticated via `x-device-key` header) → returns raw JPEG bytes.
  - Supports automatic fallback across `uxga` → `sxga` → `xga` and fast `vga` live preview polling.

## 2. Connect the Pico 2 W without moving the feeder

1. Disconnect power to the motor and servo before applying power to the board. The supplied firmware commands 180° on startup, even with SELF_TEST disabled. Keep the mechanism clear and leave its button alone: it toggles automatic mode. A software stop can still move the arm back to 180°.
2. Use the same trusted Wi-Fi as the laptop. The Pico needs 2.4 GHz. Use a WPA2-Personal compatible hotspot that allows devices to communicate. Check the board's current address after each hotspot restart; DHCP may assign another address.
3. From the exhibition folder run `CONNECT_PICO.bat`. Choose one route:
   - Enter the IP from the Pico's current `Turner IP: ... - API ready` message in the MicroPython console or the hotspot's connected-device list. You may paste the whole startup line.
   - Without an editor, close any serial programs, enter `USB`, then connect **only the Pico** with a USB data cable within 15 seconds. The helper listens for the startup message on a single standard MicroPython Pico serial port. It does not flash the board or send console commands. If the board was already running, it may have printed the IP earlier.
   - Press Enter alone to check the current setting without changing it.
4. Confirm a new address only if it belongs to your Pico. The helper checks `GET /` for `page turner`, then `GET /status` with the configured key. Only a verified, idle Pico can replace the address. The helper changes only `TURN_URL` in the exhibition `server/.env` and never sends a motion request. The gateway reads the current setting on each request.
5. Open `http://127.0.0.1:3011/` → Teacher Portal → Hardware. Allow a few seconds for **Online** and the correct IP. This confirms connectivity only. A reported cycle count does not prove that paper advanced.

### Troubleshooting

- **WiFi failed (code …):** the board failed to join. Verify the hotspot name and password privately on the board, 2.4 GHz availability, client capacity and stable power. Check the actual code and any traceback. The button can work even if Wi-Fi fails. An idle blinking LED indicates no assigned IP in this firmware.
- **IP displayed, connection timed out:** with main.py still running, open `http://<Pico-IP>/` in the laptop browser. Expect JSON containing `"name": "page turner"`. If absent, check client/AP isolation, IP changes, power and the console for errors. Use a different trusted hotspot that allows communication between clients if necessary. Do not press Stop in the editor while testing: it stops the web server too.
- **Rejected key:** check `DEVICE_KEY` on the board against `server/.env`. The camera shares this key; avoid changing it casually. Direct browser access to `/status` lacks the key and normally returns 401. Use `http://127.0.0.1:3011/api/turner/status` for the authenticated status check.
- **No USB port:** a charging-only cable cannot show console messages. Use a data cable, close other serial programs, and check the selected board in Thonny. A MicroPython shell showing `>>>` is idle; keep actuator power isolated while running main.py.

### Controller interface

The firmware serves HTTP on port 80. Only `/` is public. The authenticated routes are `GET /status`, `POST /turn`, `POST /stop`, `POST /servo?angle=0..180`, and `POST /motor?ms=1..3000`. The manual pulse limit is separate from the programmed turn cycle. Stop returns an acknowledgement only. Angles and times are constants in main.py; this version does not expose `/config`. Keep the original firmware and `.env` private because they contain credentials.
