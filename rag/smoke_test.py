"""Smoke test: verify Smart Study AI Edge-First Hybrid engine configuration."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.ai_engine import call_ai, get_engine_status


def main():
    status = get_engine_status()
    print("Smart Study AI Engine Status:", status)
    txt, ms, cached = call_ai(
        [{"text": "Reply with exactly: OK"}],
        {"maxOutputTokens": 16},
        use_cache=False,
    )
    print(f"[SUCCESS] reply={txt!r} latency={ms:.0f}ms cached={cached}")


if __name__ == "__main__":
    main()
