"""Unified Smart Study AI Inference Engine — Edge-First Hybrid Architecture.

Default Mode (`edge_primary`):
  1. Runs FIRST on Local Edge GPU (RTX 3050 6GB):
     - Vision (English OCR / ChartQA): local Vision model (qwen2.5vl:7b / 3b)
     - Text (STEM RAG / Grading / Quiz): local STEM Reasoning model (qwen3:4b / qwen2.5:7b)
  2. Automatic Failover -> 4-Key Rotating Cloud Engine if Local Edge GPU is offline or errors.

Also supports runtime switching via /api/engine:
  - `edge_primary`  (default): Local Edge GPU Primary -> Cloud 4-Key Failover
  - `edge_fast`              : 100% GPU Fast Local (qwen2.5vl:3b + qwen3:4b) -> Cloud Failover
  - `cloud_primary`          : Cloud 4-Key Rotation Primary -> Local Edge GPU Failover

Never logs or prints API keys. All caches live inside D:\smart-study-ai\cache\.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache" / "ai_responses"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / "server" / ".env", override=False)

DEFAULT_CLOUD_MODEL = os.getenv("CLOUD_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
DEFAULT_LOCAL_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b"))
DEFAULT_FAST_VISION_MODEL = os.getenv("OLLAMA_FAST_VISION_MODEL", "qwen2.5vl:3b")
DEFAULT_TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "qwen2.5:7b")
DEFAULT_FALLBACK_TEXT_MODEL = os.getenv("OLLAMA_FALLBACK_TEXT_MODEL", "qwen3:4b")
MIN_INTERVAL_SEC = float(os.getenv("CLOUD_MIN_INTERVAL", os.getenv("GEMINI_MIN_INTERVAL", "2.4")))
MAX_RETRIES = int(os.getenv("CLOUD_MAX_RETRIES", os.getenv("GEMINI_MAX_RETRIES", "6")))

_lock = threading.Lock()
_last_call_ts = 0.0
_key_cooldowns: dict[int, float] = {}
_key_cursor = 0
_installed_local_cache: tuple[float, set[str]] = (0.0, set())

# Runtime profile override (None = use env AI_PROVIDER)
_runtime_profile: Optional[str] = None

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove optional <think>...</think> reasoning tags from Qwen3 outputs."""
    return _THINK_RE.sub("", text).strip()


def parse_json_safe(raw: str) -> dict[str, Any]:
    """Robustly parse LLM JSON output (strips <think>, markdown fences, and bad LaTeX backslashes)."""
    s = strip_thinking(raw).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        candidate = m.group(0) if m else s
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', candidate)
            fixed = re.sub(r'\\u(?![0-9a-fA-F]{4})', r'\\\\u', fixed)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                # Final regex recovery for answer_letter / score if reasoning string had unescaped quotes
                out: dict[str, Any] = {}
                ml = re.search(r'"answer_letter"\s*:\s*"([^"]+)"', candidate)
                if ml:
                    out["answer_letter"] = ml.group(1)
                ms = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', candidate)
                if ms:
                    out["score"] = float(ms.group(1))
                if out:
                    return out
                raise


def _collect_cloud_keys() -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        for k in raw.split(","):
            k = k.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)

    _add(os.getenv("CLOUD_API_KEYS", ""))
    _add(os.getenv("GEMINI_API_KEYS", ""))
    for i in range(1, 11):
        suffix = "" if i == 1 else f"_{i}"
        _add(os.getenv(f"GEMINI_API_KEY{suffix}", ""))
        _add(os.getenv(f"CLOUD_API_KEY{suffix}", ""))
    return keys


def _installed_local_models(force: bool = False) -> set[str]:
    global _installed_local_cache
    now = time.monotonic()
    if not force and (now - _installed_local_cache[0]) < 15.0:
        return _installed_local_cache[1]
    try:
        r = requests.get(f"{DEFAULT_LOCAL_URL}/api/tags", timeout=3)
        if r.ok:
            names = {m.get("name", "") for m in r.json().get("models", [])}
            _installed_local_cache = (now, names)
            return names
    except Exception:
        pass
    return _installed_local_cache[1]


def _normalize_profile(raw: str) -> str:
    p = raw.strip().lower()
    if p in ("cloud", "cloud_primary", "gemini"):
        return "cloud_primary"
    if p in ("edge_fast", "local_fast", "ollama_fast"):
        return "edge_fast"
    return "edge_primary"


def get_profile() -> str:
    if _runtime_profile:
        return _runtime_profile
    return _normalize_profile(os.getenv("AI_PROVIDER", "edge_primary"))


def set_engine_profile(profile: str) -> dict[str, Any]:
    global _runtime_profile
    p = profile.strip().lower()
    valid = {"edge_primary", "edge_fast", "cloud_primary", "local_balanced", "local_fast", "cloud"}
    if p not in valid:
        raise ValueError(f"Profile must be one of: edge_primary, edge_fast, cloud_primary")
    _runtime_profile = _normalize_profile(p)
    return get_engine_status()


def get_provider() -> str:
    return "cloud" if get_profile() == "cloud_primary" else "ollama"


def _pick_local_model(has_image: bool) -> str:
    installed = _installed_local_models()
    prof = get_profile()
    if has_image:
        if prof == "edge_fast" and DEFAULT_FAST_VISION_MODEL in installed:
            return DEFAULT_FAST_VISION_MODEL
        if DEFAULT_VISION_MODEL in installed:
            return DEFAULT_VISION_MODEL
        if DEFAULT_FAST_VISION_MODEL in installed:
            return DEFAULT_FAST_VISION_MODEL
        return DEFAULT_VISION_MODEL
    # Text STEM task (RAG / Grading / Quiz / Translation)
    preferred_text = os.getenv("OLLAMA_TEXT_MODEL", DEFAULT_TEXT_MODEL).strip()
    if preferred_text and preferred_text in installed:
        return preferred_text
    if DEFAULT_FALLBACK_TEXT_MODEL in installed:
        return DEFAULT_FALLBACK_TEXT_MODEL
    if DEFAULT_VISION_MODEL in installed:
        return DEFAULT_VISION_MODEL
    return DEFAULT_FAST_VISION_MODEL


def get_model(has_image: bool = False) -> str:
    if get_provider() == "cloud":
        return os.getenv("CLOUD_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_CLOUD_MODEL)).strip()
    return _pick_local_model(has_image=has_image)


def get_engine_status() -> dict[str, Any]:
    installed = sorted(_installed_local_models(force=True))
    prof = get_profile()
    n_keys = len(_collect_cloud_keys())
    labels = {
        "edge_primary": "Edge-First Hybrid (Local GPU Primary → Cloud Backup)",
        "edge_fast": "Edge GPU Fast (100% VRAM → Cloud Backup)",
        "cloud_primary": f"Cloud High-Precision ({n_keys}-Key Failover → Edge Backup)",
    }
    return {
        "profile": prof,
        "engine_label": labels.get(prof, "Smart Study AI Engine"),
        "mode": "cloud" if prof == "cloud_primary" else "local",
        "active_text_model": get_model(has_image=False),
        "active_vision_model": get_model(has_image=True),
        "local_models_installed": installed,
        "cloud_keys_configured": n_keys,
        "local_online": len(installed) > 0,
    }


def list_models() -> list[dict[str, Any]]:
    if get_provider() != "cloud":
        r = requests.get(f"{DEFAULT_LOCAL_URL}/api/tags", timeout=15)
        r.raise_for_status()
        return r.json().get("models", [])
    keys = _collect_cloud_keys()
    if not keys:
        raise RuntimeError("No cloud API keys configured in server/.env")
    r = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": keys[0]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json().get("models", [])


def _cache_key(provider: str, model: str, parts: list[dict[str, Any]], gen_config: dict[str, Any]) -> str:
    h = hashlib.sha256()
    if provider not in ("gemini", "cloud"):
        h.update(f"P:{provider}:".encode("utf-8"))
    h.update(model.encode("utf-8"))
    for p in parts:
        if "text" in p:
            h.update(b"T:")
            h.update(p["text"].encode("utf-8"))
        elif "inline_data" in p:
            h.update(b"I:")
            h.update(p["inline_data"].get("mime_type", "").encode("utf-8"))
            h.update(p["inline_data"].get("data", "").encode("utf-8"))
    h.update(b"C:")
    h.update(json.dumps(gen_config, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _wait_rate_limit(n_keys: int) -> None:
    global _last_call_ts
    interval = MIN_INTERVAL_SEC / max(1, min(n_keys, 4))
    with _lock:
        now = time.monotonic()
        wait = interval - (now - _last_call_ts)
        if wait > 0:
            time.sleep(wait)
        _last_call_ts = time.monotonic()


def _pick_cloud_key(keys: list[str]) -> tuple[int, str]:
    global _key_cursor
    now = time.monotonic()
    with _lock:
        n = len(keys)
        for offset in range(n):
            idx = (_key_cursor + offset) % n
            if _key_cooldowns.get(idx, 0.0) <= now:
                _key_cursor = (idx + 1) % n
                return idx, keys[idx]
        soonest = min(range(n), key=lambda i: _key_cooldowns.get(i, 0.0))
        wait = _key_cooldowns.get(soonest, 0.0) - now
    if wait > 0:
        time.sleep(min(wait, 65.0))
    return soonest, keys[soonest]


def _mark_key_cooldown(idx: int, seconds: float) -> None:
    with _lock:
        _key_cooldowns[idx] = time.monotonic() + seconds


def image_part(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict[str, Any]:
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": base64.b64encode(image_bytes).decode("ascii"),
        }
    }


def _schema_to_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    tmap = {
        "OBJECT": "object",
        "ARRAY": "array",
        "STRING": "string",
        "NUMBER": "number",
        "INTEGER": "integer",
        "BOOLEAN": "boolean",
    }
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out["type"] = tmap.get(v.upper(), v.lower())
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _schema_to_json_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out["items"] = _schema_to_json_schema(v)
        else:
            out[k] = v
    return out


def _call_local_gpu(
    parts: list[dict[str, Any]],
    cfg: dict[str, Any],
    model: str,
    timeout: int = 180,
) -> tuple[str, float]:
    texts = [p["text"] for p in parts if "text" in p]
    images = [p["inline_data"]["data"] for p in parts if "inline_data" in p]
    msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(texts)}
    if images:
        msg["images"] = images

    use_think = os.getenv("OLLAMA_THINK", "0").strip() == "1"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {
            "temperature": cfg.get("temperature", 0),
            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            "num_predict": cfg.get("maxOutputTokens", 1024),
            "repeat_penalty": float(cfg.get("repeat_penalty", 1.15)),
            "repeat_last_n": 128,
        },
    }
    # For qwen3 models, explicitly control native thinking mode so structured JSON doesn't starve num_predict
    if model.startswith("qwen3"):
        payload["think"] = use_think
        if use_think:
            payload["options"]["num_predict"] = max(2048, int(cfg.get("maxOutputTokens", 1024)))

    if "responseSchema" in cfg:
        payload["format"] = _schema_to_json_schema(cfg["responseSchema"])
    elif cfg.get("responseMimeType") == "application/json":
        payload["format"] = "json"

    t0 = time.perf_counter()
    r = requests.post(f"{DEFAULT_LOCAL_URL}/api/chat", json=payload, timeout=timeout)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if not r.ok:
        raise RuntimeError(f"Local Edge GPU error {r.status_code}: {r.text[:400]}")
    data = r.json()
    text = strip_thinking((data.get("message") or {}).get("content", ""))
    if not text:
        raise RuntimeError("No text returned from Local Edge GPU")
    return text, latency_ms


def _call_cloud_pool(
    parts: list[dict[str, Any]],
    cfg: dict[str, Any],
    model: str,
    timeout: int = 90,
) -> tuple[str, float]:
    keys = _collect_cloud_keys()
    if not keys:
        raise RuntimeError("No cloud API keys configured in server/.env")

    # Strip local-only keys before sending to Cloud API
    cloud_cfg = {k: v for k, v in cfg.items() if k not in ("repeat_penalty", "repeat_last_n")}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {"contents": [{"parts": parts}], "generationConfig": cloud_cfg}
    total_attempts = max(MAX_RETRIES, len(keys) * 3)
    last_err: Optional[Exception] = None

    for attempt in range(total_attempts):
        _wait_rate_limit(len(keys))
        key_idx, key = _pick_cloud_key(keys)
        t0 = time.perf_counter()
        try:
            r = requests.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                json=payload,
                timeout=timeout,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                cd = float(retry_after) + 1.0 if (retry_after and retry_after.isdigit()) else min(60.0, 12.0 * (attempt + 1))
                _mark_key_cooldown(key_idx, cd)
                last_err = RuntimeError(f"Cloud quota 429 on key #{key_idx + 1} (attempt {attempt + 1}/{total_attempts})")
                if attempt < total_attempts - 1:
                    continue
                break
            if r.status_code in (401, 403):
                _mark_key_cooldown(key_idx, 300.0)
                last_err = RuntimeError(f"Cloud auth {r.status_code} on key #{key_idx + 1}")
                if attempt < total_attempts - 1:
                    continue
                break
            if r.status_code >= 500:
                last_err = RuntimeError(f"Cloud service {r.status_code}: {r.text[:200]}")
                if attempt < total_attempts - 1:
                    time.sleep(min(20.0, 3.0 * (attempt + 1)))
                    continue
                break
            if not r.ok:
                raise RuntimeError(f"Cloud engine error {r.status_code}: {r.text[:400]}")

            data = r.json()
            cand = (data.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content", {}).get("parts") or [])).strip()
            if not text:
                reason = (data.get("promptFeedback") or {}).get("blockReason") or cand.get("finishReason", "unknown")
                raise RuntimeError(f"No text returned from Cloud engine (reason: {reason})")
            return text, latency_ms
        except (requests.ConnectionError, requests.Timeout) as e:
            last_err = e
            if attempt < total_attempts - 1:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            break

    assert last_err is not None
    raise last_err


def run_inference(
    parts: list[dict[str, Any]],
    generation_config: Optional[dict[str, Any]] = None,
    model: Optional[str] = None,
    use_cache: bool = True,
    timeout: int = 90,
) -> tuple[str, float, bool]:
    """Run inference using Edge-First Hybrid architecture (Local GPU Primary -> Cloud 4-Key Failover)."""
    provider = get_provider()
    has_image = any("inline_data" in p for p in parts)
    m = (model or get_model(has_image=has_image)).strip()
    cfg = {"temperature": 0, **(generation_config or {})}
    if provider != "cloud" and m.startswith("qwen3"):
        cfg = {**cfg, "_think": os.getenv("OLLAMA_THINK", "0"), "_ctx": os.getenv("OLLAMA_NUM_CTX", "8192")}
    ckey = _cache_key(provider, m, parts, cfg)
    cpath = CACHE_DIR / f"{ckey}.json"

    if use_cache and cpath.exists():
        data = json.loads(cpath.read_text(encoding="utf-8"))
        return data["text"], float(data.get("latency_ms", 0.0)), True

    # EDGE-FIRST MODE (Default): Local RTX 3050 Primary -> Automatic Cloud 4-Key Failover if offline/errors
    if provider != "cloud":
        try:
            text, latency_ms = _call_local_gpu(parts, cfg, m, timeout=max(timeout, 180))
            if use_cache:
                cpath.write_text(
                    json.dumps({"provider": "local", "model": m, "text": text, "latency_ms": round(latency_ms, 2)}, ensure_ascii=False),
                    encoding="utf-8",
                )
            return text, latency_ms, False
        except Exception as local_err:
            if os.getenv("AUTO_FALLBACK_CLOUD", "1").strip() != "0" and _collect_cloud_keys():
                cloud_m = os.getenv("CLOUD_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_CLOUD_MODEL)).strip()
                print(f"[ai_engine] Local Edge GPU unavailable ({local_err}); failing over to Cloud Backup ({cloud_m})", flush=True)
                text, latency_ms = _call_cloud_pool(parts, cfg, cloud_m, timeout=timeout)
                return text, latency_ms, False
            raise

    # CLOUD-PRIMARY MODE: 4-Key Cloud Pool -> Automatic Local Edge GPU Failover if exhausted
    try:
        text, latency_ms = _call_cloud_pool(parts, cfg, m, timeout=timeout)
        if use_cache:
            cpath.write_text(
                json.dumps({"provider": "cloud", "model": m, "text": text, "latency_ms": round(latency_ms, 2)}, ensure_ascii=False),
                encoding="utf-8",
            )
        return text, latency_ms, False
    except Exception as cloud_err:
        if os.getenv("AUTO_FALLBACK_LOCAL", "1").strip() != "0" and _installed_local_models():
            fb_model = _pick_local_model(has_image=has_image)
            print(f"[ai_engine] Cloud keys unavailable ({cloud_err}); failing over to Local Edge GPU ({fb_model})", flush=True)
            text, latency_ms = _call_local_gpu(parts, cfg, fb_model, timeout=max(timeout, 180))
            return text, latency_ms, False
        raise


call_gemini = run_inference
