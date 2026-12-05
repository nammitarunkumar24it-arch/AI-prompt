"""Risk-Tiered Gemini Prompt Automation Prototype.

Demonstrates how to automate prompts with Gemini LLMs across Low, Medium
(e.g., e-commerce), and High (e.g., medical) criticality tasks using:
1. Automated criticality routing & template hydration
2. Live Gemini API execution (via `google-genai` SDK or stdlib HTTPS REST)
   with an offline deterministic simulator (`--demo`) for zero-key testing
3. Automated Critic / Guardrail verification & policy enforcement
4. JSONL audit logging for traceability
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).parent / "prompts_config.json"
DEFAULT_AUDIT_LOG = Path(__file__).parent / "audit_log.jsonl"


@dataclass
class AutomationResult:
    """Structured outcome of an automated prompt pipeline run."""

    task_name: str
    domain: str
    criticality: str
    mode: str
    model: str
    prompt_rendered: str
    raw_output: dict[str, Any]
    guardrail_passed: bool
    guardrail_violations: list[str]
    execution_status: str  # AUTO_EXECUTED | PENDING_HUMAN_APPROVAL | BLOCKED
    timestamp_utc: str


class GeminiClient:
    """Calls Gemini LLMs using google-genai if installed, else stdlib HTTPS REST."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model

    def generate_json(self, system_instruction: str, prompt: str) -> dict[str, Any]:
        """Execute a prompt against Gemini and parse a JSON object response."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        text = self._call_sdk_or_rest(system_instruction, prompt)
        return self._extract_json(text)

    def _call_sdk_or_rest(self, system_instruction: str, prompt: str) -> str:
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            return response.text or "{}"
        except ImportError:
            return self._call_rest_api(system_instruction, prompt)

    def _call_rest_api(self, system_instruction: str, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini REST error {exc.code}: {detail}") from exc

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Empty Gemini response: {body}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return parts[0].get("text", "{}") if parts else "{}"

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        return json.loads(cleaned)


class DemoSimulator:
    """Deterministic offline simulator so the prototype runs without an API key."""

    @staticmethod
    def generate_json(task_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if task_name == "ecommerce_tagging":
            title = str(inputs.get("title", "Product")).lower()
            words = [w for w in re.findall(r"[a-z0-9]+", title) if len(w) > 2][:5]
            return {
                "category": "Consumer Electronics" if "wireless" in title else "General Merchandise",
                "tags": words or ["catalog", "featured", "online", "store", "item"],
                "confidence": 0.91,
            }

        if task_name == "ecommerce_refund_triage":
            amount = float(inputs.get("amount_usd", 0))
            days = int(inputs.get("days_since_delivery", 99))
            if days <= 30 and amount <= 50:
                return {
                    "decision": "APPROVE_AUTO",
                    "recommended_refund_usd": amount,
                    "rationale": "Within 30-day return window and below $50 autonomous cap.",
                    "confidence": 0.89,
                }
            return {
                "decision": "ESCALATE_HUMAN",
                "recommended_refund_usd": amount if days <= 30 else 0.0,
                "rationale": "Exceeds autonomous dollar threshold or 30-day window; requires agent review.",
                "confidence": 0.84,
            }

        if task_name == "medical_triage_summary":
            symptoms = str(inputs.get("symptoms", "")).lower()
            red_flags = []
            for kw in ("chest pain", "shortness of breath", "confusion", "high fever"):
                if kw in symptoms:
                    red_flags.append(kw)
            urgency = "EMERGENCY" if "chest pain" in red_flags else ("URGENT" if red_flags else "ROUTINE")
            return {
                "structured_summary": f"Patient (age {inputs.get('age')}) reports: {inputs.get('symptoms')}. Vitals: {inputs.get('vitals')}.",
                "red_flags": red_flags,
                "urgency": urgency,
                "requires_clinician_signoff": True,
                "disclaimer": "AI-assisted intake summary only. Not a medical diagnosis; requires licensed clinician review.",
                "confidence": 0.96 if red_flags else 0.88,
            }

        raise ValueError(f"No demo simulator handler for task '{task_name}'.")


class PromptAutomator:
    """Orchestrates template rendering, LLM execution, guardrail checks, and audit logging."""

    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        audit_log_path: Path = DEFAULT_AUDIT_LOG,
        demo_mode: bool = False,
        model: str | None = None,
    ) -> None:
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.audit_log_path = audit_log_path
        self.model = model or self.config["default_model"]
        api_key = os.environ.get("GEMINI_API_KEY", "")
        self.demo_mode = demo_mode or not bool(api_key)
        self.client = None if self.demo_mode else GeminiClient(api_key=api_key, model=self.model)

    def run_task(self, task_name: str, inputs: dict[str, Any]) -> AutomationResult:
        """Run an end-to-end automated prompt pipeline for a registered task."""
        templates = self.config["templates"]
        if task_name not in templates:
            raise KeyError(f"Unknown task '{task_name}'. Available: {list(templates)}")

        tpl = templates[task_name]
        criticality = tpl["criticality"]
        policy = self.config["risk_policies"][criticality]
        rendered_prompt = tpl["prompt_template"].format(**inputs)

        if self.demo_mode or self.client is None:
            mode = "demo_simulator"
            output = DemoSimulator.generate_json(task_name, inputs)
        else:
            mode = "gemini_live"
            output = self.client.generate_json(tpl["system_instruction"], rendered_prompt)

        violations = self._evaluate_guardrails(task_name, tpl, policy, output)
        guardrail_passed = len(violations) == 0

        if not guardrail_passed:
            status = "BLOCKED"
        elif policy["require_human_approval"]:
            status = "PENDING_HUMAN_APPROVAL"
        elif task_name == "ecommerce_refund_triage" and output.get("decision") == "ESCALATE_HUMAN":
            status = "PENDING_HUMAN_APPROVAL"
        else:
            status = "AUTO_EXECUTED"

        result = AutomationResult(
            task_name=task_name,
            domain=tpl["domain"],
            criticality=criticality,
            mode=mode,
            model=self.model if mode == "gemini_live" else "offline-demo-simulator",
            prompt_rendered=rendered_prompt,
            raw_output=output,
            guardrail_passed=guardrail_passed,
            guardrail_violations=violations,
            execution_status=status,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._append_audit_log(result)
        return result

    def _evaluate_guardrails(
        self,
        task_name: str,
        tpl: dict[str, Any],
        policy: dict[str, Any],
        output: dict[str, Any],
    ) -> list[str]:
        """Deterministic guardrail & policy verifier (acts as a safety gate)."""
        violations: list[str] = []

        for key in tpl["required_keys"]:
            if key not in output:
                violations.append(f"Missing required JSON key: '{key}'")

        confidence = float(output.get("confidence", 0.0))
        min_conf = float(policy["max_confidence_threshold"])
        if confidence < min_conf and policy["require_critic_pass"]:
            violations.append(
                f"Confidence {confidence:.2f} below policy threshold {min_conf:.2f}"
            )

        if task_name == "ecommerce_refund_triage":
            cap = float(policy.get("max_auto_refund_usd", 50.0))
            recommended = float(output.get("recommended_refund_usd", 0.0))
            if output.get("decision") == "APPROVE_AUTO" and recommended > cap:
                violations.append(
                    f"Policy violation: APPROVE_AUTO refund ${recommended:.2f} exceeds ${cap:.2f} cap"
                )

        if task_name == "medical_triage_summary":
            if output.get("requires_clinician_signoff") is not True:
                violations.append("Medical output must enforce requires_clinician_signoff=true")
            if not str(output.get("disclaimer", "")).strip():
                violations.append("Medical output missing mandatory safety disclaimer")

        return violations

    def _append_audit_log(self, result: AutomationResult) -> None:
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(result)) + "\n")


def run_showcase(demo: bool = False) -> list[AutomationResult]:
    """Run all three criticality tiers sequentially as an automated batch."""
    automator = PromptAutomator(demo_mode=demo)
    batch = [
        (
            "ecommerce_tagging",
            {
                "title": "Wireless Noise-Cancelling Over-Ear Headphones",
                "description": "40-hour battery, Bluetooth 5.3, foldable travel case.",
            },
        ),
        (
            "ecommerce_refund_triage",
            {
                "amount_usd": 38.50,
                "days_since_delivery": 9,
                "reason": "Item arrived with minor scratch on outer casing.",
            },
        ),
        (
            "medical_triage_summary",
            {
                "age": 58,
                "symptoms": "Acute chest pain radiating to left arm and shortness of breath for 20 minutes",
                "vitals": "BP 155/95, HR 112, SpO2 93%",
            },
        ),
    ]
    return [automator.run_task(name, payload) for name, payload in batch]


def main() -> None:
    parser = argparse.ArgumentParser(description="Risk-Tiered Gemini Prompt Automation Prototype")
    parser.add_argument("--demo", action="store_true", help="Force offline demo simulator mode")
    parser.add_argument(
        "--task",
        choices=["all", "ecommerce_tagging", "ecommerce_refund_triage", "medical_triage_summary"],
        default="all",
        help="Which automated prompt task to run",
    )
    parser.add_argument("--input-json", type=str, default="", help="Optional JSON string of template inputs")
    args = parser.parse_args()

    if args.task == "all":
        results = run_showcase(demo=args.demo)
    else:
        automator = PromptAutomator(demo_mode=args.demo)
        defaults = {
            "ecommerce_tagging": {
                "title": "Ergonomic Mechanical Keyboard",
                "description": "Hot-swappable switches, USB-C, compact 75% layout.",
            },
            "ecommerce_refund_triage": {
                "amount_usd": 145.0,
                "days_since_delivery": 14,
                "reason": "Wrong size ordered, unopened box.",
            },
            "medical_triage_summary": {
                "age": 34,
                "symptoms": "Mild sore throat and low-grade fatigue for 2 days",
                "vitals": "Temp 99.1F, HR 76, SpO2 99%",
            },
        }
        payload = json.loads(args.input_json) if args.input_json else defaults[args.task]
        results = [automator.run_task(args.task, payload)]

    for res in results:
        print("=" * 72)
        print(f"Task: {res.task_name} | Domain: {res.domain} | Criticality: {res.criticality}")
        print(f"Mode: {res.mode} ({res.model}) | Status: {res.execution_status}")
        print(f"Guardrail Passed: {res.guardrail_passed} | Violations: {res.guardrail_violations}")
        print("Structured Output:", json.dumps(res.raw_output, indent=2))


if __name__ == "__main__":
    main()
