# Contributing to Smart Study AI

Thank you for your interest in improving **Smart Study AI**!

## Development Workflow
1. Fork the repository and create a feature branch (`git checkout -b feature/my-improvement`).
2. Copy `server/.env.example` to `server/.env` (never commit real API keys or `server/data/`).
3. Keep all large model weights, textbook PDFs, and caches outside version control (already listed in `.gitignore`).
4. Run syntax and build checks before opening a Pull Request:
   - Python: `python -m py_compile rag/*.py eval/*.py`
   - Node gateway: `node --check server/ser2.js`
   - React UI: `cd App && npm run build`
5. If modifying retrieval, grading, OCR, or scanner pipelines, re-run the corresponding `eval/eval_*.py` script (`seed=42`) and report before/after metrics in your PR description.
