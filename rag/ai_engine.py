"""Unified Smart Study AI Inference Engine — Edge-First Hybrid Architecture.

Default Mode (`edge_primary`):
  1. Runs FIRST on Local Edge GPU (RTX 3050 6GB, 100% GPU Offload via q4_0 KV cache):
     - English Vision / ChartQA / Rubric Grading: `qwen3.5:4b` (3.2 GB VRAM)
     - Arabic Handwriting OCR Specialist: `Nuqta-Arabic-OCR-4B` (3.3 GB VRAM, via `rag/arabic_ocr.py`)
     - STEM Reasoning / RAG / Textbooks-Only Grading: `qwen3.5:9b-stem` (`IQ4_XS`, 4.8 GB VRAM) + `rag/pal_math.py`
  2. Automatic Failover -> Rotating Cloud Engine Pool if Local Edge GPU is offline or errors.

Also supports runtime switching via /api/engine:
  - `edge_primary`  (default): Local Edge GPU Primary -> Cloud Failover
  - `edge_fast`              : Fast 100% GPU Local Vision -> Cloud Failover
  - `edge_only`              : Strictly 100% Offline Local Edge GPU (zero external network calls)
  - `cloud_primary`          : Cloud Pool Primary -> Local Edge GPU Failover

Never logs or prints API keys. All caches live inside the project `cache/` directory.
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

DEFAULT_CLOUD_MODEL = os.getenv("CLOUD_MODEL", "cloud-vision-fast")
DEFAULT_CLOUD_BASE_URL = os.getenv("CLOUD_API_BASE_URL", "").rstrip("/")
DEFAULT_CLOUD_PROTOCOL = os.getenv("CLOUD_API_PROTOCOL", "openai")
DEFAULT_CLOUD_KEY_HEADER = os.getenv("CLOUD_API_KEY_HEADER", "Authorization")
DEFAULT_CLOUD_ENDPOINT_SUFFIX = os.getenv("CLOUD_API_ENDPOINT_SUFFIX", "/chat/completions")
DEFAULT_LOCAL_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))
DEFAULT_FAST_VISION_MODEL = os.getenv("OLLAMA_FAST_VISION_MODEL", "qwen3.5:4b")
DEFAULT_CHART_MODEL = os.getenv("OLLAMA_CHART_MODEL", "qwen3.5:4b")
DEFAULT_ARABIC_OCR_MODEL = os.getenv("OLLAMA_ARABIC_OCR_MODEL", "hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF:Q4_K_M")
DEFAULT_TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "qwen3.5:9b-stem")
DEFAULT_FALLBACK_TEXT_MODEL = os.getenv("OLLAMA_FALLBACK_TEXT_MODEL", "qwen2.5:7b")
MIN_INTERVAL_SEC = float(os.getenv("CLOUD_MIN_INTERVAL", "2.4"))
MAX_RETRIES = int(os.getenv("CLOUD_MAX_RETRIES", "6"))

_lock = threading.Lock()
_last_call_ts = 0.0
_key_cooldowns: dict[int, float] = {}
_key_cursor = 0
_installed_local_cache: tuple[float, set[str]] = (0.0, set())

# Runtime overrides (None = use env defaults)
_runtime_profile: Optional[str] = None
_runtime_think: Optional[bool] = None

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
            # Escape invalid backslashes (e.g. LaTeX \frac, \theta, \sqrt, \times, \() safely
            fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', candidate)
            fixed = re.sub(r'\\u(?![0-9a-fA-F]{4})', r'\\\\u', fixed)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                # Final regex recovery for structured STEM fields if LaTeX quotes broke JSON
                out: dict[str, Any] = {}
                ml = re.search(r'"answer_letter"\s*:\s*"([^"]+)"', candidate)
                if ml:
                    out["answer_letter"] = ml.group(1)
                ma = re.search(r'"answer"\s*:\s*"([^"]*)"', candidate)
                if ma:
                    out["answer"] = ma.group(1)
                ms = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', candidate)
                if ms:
                    out["score"] = float(ms.group(1))
                mf = re.search(r'"feedback"\s*:\s*"(.*?)"\s*(?:,|\})', candidate, re.DOTALL)
                if mf:
                    out["feedback"] = mf.group(1)
                for arr_key in ("strengths", "improvements", "reading_issues"):
                    m_arr = re.search(rf'"{arr_key}"\s*:\s*\[(.*?)\]', candidate, re.DOTALL)
                    if m_arr:
                        out[arr_key] = re.findall(r'"([^"]+)"', m_arr.group(1))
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
    for i in range(1, 11):
        suffix = "" if i == 1 else f"_{i}"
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
    return set()


def _normalize_profile(raw: str) -> str:
    p = raw.strip().lower()
    if p in ("cloud", "cloud_primary"):
        return "cloud_primary"
    if p in ("edge_only", "local_only", "offline", "offline_only"):
        return "edge_only"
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
    valid = {"edge_primary", "edge_fast", "edge_only", "cloud_primary", "local_balanced", "local_fast", "local_only", "offline", "cloud"}
    if p not in valid:
        raise ValueError("Profile must be one of: edge_primary, edge_fast, edge_only, cloud_primary")
    _runtime_profile = _normalize_profile(p)
    return get_engine_status()


def get_think_mode() -> bool:
    if _runtime_think is not None:
        return _runtime_think
    return os.getenv("OLLAMA_THINK", "0").strip() == "1"


def set_think_mode(enabled: bool) -> dict[str, Any]:
    global _runtime_think
    _runtime_think = bool(enabled)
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
        return os.getenv("CLOUD_MODEL", DEFAULT_CLOUD_MODEL).strip()
    return _pick_local_model(has_image=has_image)


def get_engine_status() -> dict[str, Any]:
    installed = sorted(_installed_local_models(force=True))
    prof = get_profile()
    n_keys = len(_collect_cloud_keys())
    labels = {
        "edge_primary": "Edge-First Hybrid (100% GPU 9B+4B+Nuqta → Cloud Backup)",
        "edge_fast": "Edge Fast (100% GPU • Qwen3.5 4B 0.87s + Nuqta 4B)",
        "edge_only": "Local only • 9B + 4B + Nuqta",
        "cloud_primary": f"Cloud High-Precision ({n_keys}-Key → Best Local Backup)",
    }
    is_cloud = prof == "cloud_primary"
    has_nuqta = any("nuqta-arabic-ocr" in m.lower() for m in installed)
    local_ar_name = "Nuqta-Arabic-OCR 4B (Local 100% GPU)" if has_nuqta else "Qari-OCR-v0.3-VL-2B (Local GPU)"
    has_q35 = any(m.startswith("qwen3.5:4b") for m in installed)
    chart_local = DEFAULT_CHART_MODEL if has_q35 else DEFAULT_FAST_VISION_MODEL
    return {
        "profile": prof,
        "engine_label": labels.get(prof, "Smart Study AI Engine"),
        "mode": "cloud" if is_cloud else "local",
        "active_text_model": "Cloud High-Precision STEM Engine" if is_cloud else get_model(has_image=False),
        "active_vision_model": "Cloud High-Precision Vision Engine" if is_cloud else get_model(has_image=True),
        "active_chart_model": "Cloud High-Precision Vision Engine" if is_cloud else chart_local,
        "active_arabic_ocr": f"Cloud {n_keys}-Key Support → {local_ar_name} Backup" if is_cloud else local_ar_name,
        "local_models_installed": installed,
        "cloud_keys_configured": n_keys,
        "local_online": len(installed) > 0,
        "think_mode": get_think_mode(),
    }


def list_models() -> list[dict[str, Any]]:
    if get_provider() != "cloud":
        r = requests.get(f"{DEFAULT_LOCAL_URL}/api/tags", timeout=15)
        r.raise_for_status()
        return r.json().get("models", [])
    keys = _collect_cloud_keys()
    base = os.getenv("CLOUD_API_BASE_URL", DEFAULT_CLOUD_BASE_URL).rstrip("/")
    protocol = os.getenv("CLOUD_API_PROTOCOL", DEFAULT_CLOUD_PROTOCOL).strip().lower()
    key_header = os.getenv("CLOUD_API_KEY_HEADER", DEFAULT_CLOUD_KEY_HEADER).strip() or "Authorization"
    if not keys or not base:
        raise RuntimeError("Cloud failover URL or API keys not configured in server/.env")
    hdr_val = f"Bearer {keys[0]}" if key_header.lower() == "authorization" and not keys[0].lower().startswith("bearer ") else keys[0]
    url = f"{base}/models" if protocol == "openai" else base
    r = requests.get(
        url,
        headers={key_header: hdr_val},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    return data.get("data") or data.get("models") or []


def _cache_key(provider: str, model: str, parts: list[dict[str, Any]], gen_config: dict[str, Any]) -> str:
    h = hashlib.sha256()
    if provider != "cloud":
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
    think: Optional[bool] = None,
) -> tuple[str, float]:
    texts = [p["text"] for p in parts if "text" in p]
    images = [p["inline_data"]["data"] for p in parts if "inline_data" in p]
    msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(texts)}
    if images:
        msg["images"] = images

    use_think = (get_think_mode() if think is None else bool(think)) and model.startswith("qwen3")
    default_ctx = 4096 if "9b" in model.lower() else int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    want_format: Any = None
    if "responseSchema" in cfg:
        want_format = _schema_to_json_schema(cfg["responseSchema"])
    elif cfg.get("responseMimeType") == "application/json":
        want_format = "json"

    t0 = time.perf_counter()

    # Budget-Bounded Unsloth Thinking Mode for Qwen3 / Qwen3.5:
    # Uses temp=0.6, top_p=0.95, top_k=20 + streaming cap (prevents greedy infinite thinking loops)
    # and runs a fast structured-JSON finalizer when JSON schema output is requested.
    if use_think:
        max_think_chars = int(cfg.get("_max_think_chars", 3600))
        sys_msg = (
            "Think concisely and accurately inside your thought block (target 120-260 words; "
            "do NOT repeat steps once verified), then immediately provide a clear final answer."
        )
        t_opts: dict[str, Any] = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "num_ctx": default_ctx,
            "num_predict": max(1800, int(cfg.get("maxOutputTokens", 1024))),
        }
        if "vl:7b" not in model.lower():
            t_opts["num_gpu"] = 99
        t_payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": sys_msg}, msg],
            "stream": True,
            "think": True,
            "options": t_opts,
        }
        r = requests.post(f"{DEFAULT_LOCAL_URL}/api/chat", json=t_payload, stream=True, timeout=timeout)
        if not r.ok:
            raise RuntimeError(f"Local Edge GPU error {r.status_code}: {r.text[:400]}")
        thk_parts: list[str] = []
        ans_parts: list[str] = []
        thk_len = 0
        capped = False
        for line in r.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            m_obj = obj.get("message") or {}
            tk = m_obj.get("thinking", "")
            ct = m_obj.get("content", "")
            if tk:
                thk_parts.append(tk)
                thk_len += len(tk)
                if thk_len >= max_think_chars and not ans_parts:
                    capped = True
                    r.close()
                    break
            if ct:
                ans_parts.append(ct)
            if obj.get("done"):
                break
        thk_txt = "".join(thk_parts).strip()
        ans_txt = strip_thinking("".join(ans_parts)).strip()

        if want_format is not None:
            trace = (thk_txt + "\n\n" + ans_txt).strip()[-3200:]
            orig_c = msg["content"]
            # Preserve BOTH the start instructions AND the end (<question>/<student_answer>)!
            task_excerpt = orig_c if len(orig_c) <= 2400 else (orig_c[:700] + "\n...\n" + orig_c[-1700:])
            fin_opts: dict[str, Any] = {
                "temperature": 0.0,
                "num_ctx": default_ctx,
                "num_predict": int(cfg.get("maxOutputTokens", 1024)),
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
            }
            if "vl:7b" not in model.lower():
                fin_opts["num_gpu"] = 99
            fin_payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Original task:\n{task_excerpt}\n\n"
                            f"Verified reasoning trace:\n{trace}\n\n"
                            "Using the verified reasoning trace above, output ONLY the required valid JSON object."
                        ),
                    }
                ],
                "stream": False,
                "think": False,
                "format": want_format,
                "options": fin_opts,
            }
            r2 = requests.post(f"{DEFAULT_LOCAL_URL}/api/chat", json=fin_payload, timeout=90)
            if not r2.ok:
                raise RuntimeError(f"Local Edge GPU JSON finalizer error {r2.status_code}: {r2.text[:300]}")
            ans_txt = strip_thinking((r2.json().get("message") or {}).get("content", "")).strip()
        elif capped or not ans_txt:
            orig_c = msg["content"]
            task_excerpt = orig_c if len(orig_c) <= 2400 else (orig_c[:700] + "\n...\n" + orig_c[-1700:])
            wrap_opts: dict[str, Any] = {
                "temperature": 0.0,
                "num_ctx": default_ctx,
                "num_predict": int(cfg.get("maxOutputTokens", 1024)),
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
            }
            if "vl:7b" not in model.lower():
                wrap_opts["num_gpu"] = 99
            wrap_payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"{task_excerpt}\n\n"
                            f"Use your completed analysis below to write ONLY the clear final answer (no meta-commentary):\n\n{thk_txt[-2600:]}"
                        ),
                    }
                ],
                "stream": False,
                "think": False,
                "options": wrap_opts,
            }
            r2 = requests.post(f"{DEFAULT_LOCAL_URL}/api/chat", json=wrap_payload, timeout=90)
            if r2.ok:
                ans_txt = strip_thinking((r2.json().get("message") or {}).get("content", "")).strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not ans_txt:
            raise RuntimeError("No text returned from Local Edge GPU (Deep Thinking mode)")
        return ans_txt, latency_ms

    # Fast Standard Mode (think=False)
    # Qwen3.5 uses repeat_penalty=1.0 & presence_penalty=0.0 so structured JSON quotes/braces/digits never corrupt!
    default_rep = 1.0 if model.startswith("qwen3.5") else 1.15
    opts: dict[str, Any] = {
        "temperature": cfg.get("temperature", 0),
        "num_ctx": default_ctx,
        "num_predict": cfg.get("maxOutputTokens", 1024),
        "repeat_penalty": float(cfg.get("repeat_penalty", default_rep)),
        "repeat_last_n": 128,
    }
    # Force 100% GPU offload for models that fit cleanly in 6GB VRAM with q4_0 KV cache
    if "vl:7b" not in model.lower():
        opts["num_gpu"] = 99
    payload: dict[str, Any] = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": opts,
    }
    # For qwen3 / qwen3.5 models, disable thinking in Fast mode & neutralize presence_penalty=1.5 for clean JSON
    if model.startswith("qwen3"):
        payload["think"] = False
        if model.startswith("qwen3.5"):
            opts["presence_penalty"] = 0.0

    if want_format is not None:
        payload["format"] = want_format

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
    base = os.getenv("CLOUD_API_BASE_URL", DEFAULT_CLOUD_BASE_URL).rstrip("/")
    protocol = os.getenv("CLOUD_API_PROTOCOL", DEFAULT_CLOUD_PROTOCOL).strip().lower()
    key_header = os.getenv("CLOUD_API_KEY_HEADER", DEFAULT_CLOUD_KEY_HEADER).strip() or "Authorization"
    endpoint_suffix = os.getenv("CLOUD_API_ENDPOINT_SUFFIX", DEFAULT_CLOUD_ENDPOINT_SUFFIX).strip()
    if not keys or not base:
        raise RuntimeError("Cloud failover URL or API keys not configured in server/.env")

    # Strip local-only keys before sending to Cloud API
    cloud_cfg = {k: v for k, v in cfg.items() if k not in ("repeat_penalty", "repeat_last_n", "_think", "_ctx", "_max_think_chars")}
    if protocol == "openai":
        url = f"{base}{endpoint_suffix}" if endpoint_suffix else f"{base}/chat/completions"
        content_items: list[dict[str, Any]] = []
        for p in parts:
            if "text" in p:
                content_items.append({"type": "text", "text": p["text"]})
            elif "inline_data" in p:
                mime = p["inline_data"].get("mime_type", "image/jpeg")
                b64 = p["inline_data"].get("data", "")
                content_items.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content_items}],
            "temperature": cloud_cfg.get("temperature", 0),
            "max_tokens": cloud_cfg.get("maxOutputTokens", 1024),
        }
        if cloud_cfg.get("responseMimeType") == "application/json":
            payload["response_format"] = {"type": "json_object"}
    else:
        url = f"{base}/{model}{endpoint_suffix}"
        payload = {"contents": [{"parts": parts}], "generationConfig": cloud_cfg}

    total_attempts = max(MAX_RETRIES, len(keys) * 3)
    last_err: Optional[Exception] = None

    for attempt in range(total_attempts):
        _wait_rate_limit(len(keys))
        key_idx, key = _pick_cloud_key(keys)
        hdr_val = f"Bearer {key}" if key_header.lower() == "authorization" and not key.lower().startswith("bearer ") else key
        t0 = time.perf_counter()
        try:
            r = requests.post(
                url,
                headers={"Content-Type": "application/json", key_header: hdr_val},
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
            if "choices" in data:
                msg_out = (data.get("choices") or [{}])[0].get("message") or {}
                text = str(msg_out.get("content") or "").strip()
            else:
                item = (data.get("candidates") or data.get("outputs") or [{}])[0]
                text = "".join(p.get("text", "") for p in (item.get("content", {}).get("parts") or [])).strip()
            if not text:
                reason = item.get("finishReason", "empty_response") if "choices" not in data else "empty_response"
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


from contextvars import ContextVar

_route = ContextVar('inference_route', default=None)

def last_inference():
    return _route.get()

def run_inference(
    parts: list[dict[str, Any]],
    generation_config: Optional[dict[str, Any]] = None,
    model: Optional[str] = None,
    use_cache: bool = True,
    timeout: int = 90,
    think: Optional[bool] = None,
) -> tuple[str, float, bool]:
    """Run inference using Edge-First Hybrid architecture (Local GPU Primary -> Cloud 4-Key Failover)."""
    provider = get_provider()
    has_image = any("inline_data" in p for p in parts)
    m = (model or get_model(has_image=has_image)).strip()
    eff_think = get_think_mode() if think is None else bool(think)
    cfg = {"temperature": 0, **(generation_config or {})}
    if provider != "cloud" and m.startswith("qwen3"):
        cfg = {**cfg, "_think": "1" if eff_think else "0", "_ctx": os.getenv("OLLAMA_NUM_CTX", "8192")}
    _route.set({'provider':'cloud' if provider=='cloud' else 'local', 'model':m, 'fallback':False})
    if os.getenv('EXHIBITION') == '1':
        use_cache = False
    ckey = _cache_key(provider, m, parts, cfg)
    cpath = CACHE_DIR / f"{ckey}.json"

    if use_cache and cpath.exists():
        data = json.loads(cpath.read_text(encoding="utf-8"))
        return data["text"], float(data.get("latency_ms", 0.0)), True

    # EDGE-FIRST MODE (Default): Local RTX 3050 Primary -> Automatic Cloud 4-Key Failover if offline/errors
    if provider != "cloud":
        try:
            text, latency_ms = _call_local_gpu(parts, cfg, m, timeout=max(timeout, 180), think=eff_think)
            if use_cache:
                cpath.write_text(
                    json.dumps({"provider": "local", "model": m, "text": text, "latency_ms": round(latency_ms, 2)}, ensure_ascii=False),
                    encoding="utf-8",
                )
            return text, latency_ms, False
        except Exception as local_err:
            if get_profile() != "edge_only" and os.getenv("AUTO_FALLBACK_CLOUD", "1").strip() != "0" and _collect_cloud_keys():
                cloud_m = os.getenv("CLOUD_MODEL", DEFAULT_CLOUD_MODEL).strip()
                print(f"[ai_engine] Local Edge GPU unavailable ({local_err}); failing over to Cloud Backup ({cloud_m})", flush=True)
                text, latency_ms = _call_cloud_pool(parts, cfg, cloud_m, timeout=timeout)
                _route.set({"provider":"cloud", "model":"cloud", "fallback":True})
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
            _route.set({"provider":"local", "model":fb_model, "fallback":True})
            text, latency_ms = _call_local_gpu(parts, cfg, fb_model, timeout=max(timeout, 180), think=eff_think)
            return text, latency_ms, False
        raise
