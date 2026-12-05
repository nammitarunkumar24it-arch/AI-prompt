# Risk-Tiered Gemini Prompt Automation Prototype

A lightweight, runnable prototype showing how to automate prompts with **Gemini LLMs** across **Low**, **Medium (E-commerce)**, and **High (Medical)** criticality tasks using policy-based guardrails, confidence gates, and Human-in-the-Loop (HITL) routing.

## Architecture

1. **`prompts_config.json`** — Defines risk policies (`LOW`, `MEDIUM`, `HIGH`) and structured prompt templates.
2. **`prompt_automator.py`** — Renders prompt templates, calls Gemini (`google-genai` SDK or built-in HTTPS REST fallback via `GEMINI_API_KEY`), runs deterministic policy guardrails, routes execution (`AUTO_EXECUTED`, `PENDING_HUMAN_APPROVAL`, or `BLOCKED`), and logs every run to `audit_log.jsonl`.
3. **`test_automator.py`** — Unit tests verifying low/medium/high criticality routing and guardrail enforcement.

## Quick Start

### 1. Run in Offline Demo Mode (no API key required)
```powershell
python prompt_automator.py --demo
```

### 2. Run with Live Gemini API
Optional SDK install (`google-genai`), or skip `pip install` and use the built-in standard-library HTTPS client:
```powershell
$env:GEMINI_API_KEY = "your-api-key"
python prompt_automator.py --task all
```

### 3. Run Tests
```powershell
python -m unittest -v test_automator.py
```
