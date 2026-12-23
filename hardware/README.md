# IoT Hardware Integration (Zero Arduino Boards)

Smart Study AI pairs its Edge GPU software platform with two wireless microcontrollers over a shared local Wi-Fi hotspot — strictly complying with the **Egypt STEM Grade 12 Capstone Zero-Arduino hardware constraint**.

## 1. ESP32-CAM (AI-Thinker OV2640) — Wireless Optical Capture
- **Mounting & Calibration:** Mounted inverted on the overhead scanning stand (`180°` hardware rotation calibrated by default in `server/ser2.js` and `App/src/Grade.jsx`).
- **Expected HTTP Endpoint (`CAM_URL` in `server/.env`):**
  - `GET /capture?size=uxga&q=10&flash=0` (authenticated via `x-device-key` header) → returns raw JPEG bytes.
  - Supports automatic fallback across `uxga` → `sxga` → `xga` and fast `vga` live preview polling.

## 2. Raspberry Pi Pico 2 W (MicroPython) — Automated Page Turner
- **Actuators:** Servo sweeper arm + DC paper feeder motor with persistent flash-stored calibration.
- **Expected HTTP Endpoints (`TURN_URL` in `server/.env`, authenticated via `x-device-key`):**
  - `GET /status` — Online telemetry, IP address, turn count, busy state, and active config.
  - `POST /turn` — Executes a full calibrated page-turn cycle.
  - `POST /stop` — Immediate emergency stop (returns arm to rest angle).
  - `POST /servo?angle=0..180` — Direct servo angle calibration.
  - `POST /motor?ms=1..10000` — Direct DC feeder motor pulse test.
  - `GET /config` / `POST /config` / `POST /config/reset` — Read, save to flash, or reset (`rest_angle`, `turn_angle`, `motor_start_ms`, `arm_sweep_ms`, `motor_stop_ms`, `arm_return_ms`).

> **Note:** Place your flashed ESP32-CAM firmware (`.ino` / `.cpp`) and Raspberry Pi Pico 2 W MicroPython (`main.py`) source files in this `hardware/` directory before publishing so evaluators can inspect the complete microcontroller code alongside the AI backend.
