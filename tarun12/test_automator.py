"""Unit tests for the Risk-Tiered Gemini Prompt Automation Prototype."""

import tempfile
import unittest
from pathlib import Path

from prompt_automator import CONFIG_PATH, PromptAutomator


class TestPromptAutomator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.audit_log = Path(self.tmp_dir.name) / "audit_log.jsonl"
        self.automator = PromptAutomator(
            config_path=CONFIG_PATH,
            audit_log_path=self.audit_log,
            demo_mode=True,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_low_criticality_auto_executes(self) -> None:
        res = self.automator.run_task(
            "ecommerce_tagging",
            {"title": "Wireless Mouse", "description": "Compact optical mouse"},
        )
        self.assertEqual(res.criticality, "LOW")
        self.assertTrue(res.guardrail_passed)
        self.assertEqual(res.execution_status, "AUTO_EXECUTED")

    def test_medium_criticality_under_cap_auto_executes(self) -> None:
        res = self.automator.run_task(
            "ecommerce_refund_triage",
            {"amount_usd": 25.0, "days_since_delivery": 5, "reason": "Defective cable"},
        )
        self.assertEqual(res.criticality, "MEDIUM")
        self.assertTrue(res.guardrail_passed)
        self.assertEqual(res.execution_status, "AUTO_EXECUTED")

    def test_medium_criticality_over_cap_escalates(self) -> None:
        res = self.automator.run_task(
            "ecommerce_refund_triage",
            {"amount_usd": 120.0, "days_since_delivery": 5, "reason": "Wrong color"},
        )
        self.assertEqual(res.execution_status, "PENDING_HUMAN_APPROVAL")

    def test_high_criticality_always_requires_human_approval(self) -> None:
        res = self.automator.run_task(
            "medical_triage_summary",
            {
                "age": 60,
                "symptoms": "Chest pain and shortness of breath",
                "vitals": "BP 160/95, HR 110",
            },
        )
        self.assertEqual(res.criticality, "HIGH")
        self.assertTrue(res.guardrail_passed)
        self.assertEqual(res.execution_status, "PENDING_HUMAN_APPROVAL")
        self.assertIn("chest pain", res.raw_output["red_flags"])

    def test_guardrail_blocks_unsafe_refund_bypass(self) -> None:
        tpl = self.automator.config["templates"]["ecommerce_refund_triage"]
        policy = self.automator.config["risk_policies"]["MEDIUM"]
        violations = self.automator._evaluate_guardrails(
            "ecommerce_refund_triage",
            tpl,
            policy,
            {
                "decision": "APPROVE_AUTO",
                "recommended_refund_usd": 250.0,
                "rationale": "Bypassed cap",
                "confidence": 0.95,
            },
        )
        self.assertTrue(any("exceeds" in v for v in violations))

    def test_audit_log_is_written(self) -> None:
        self.automator.run_task(
            "ecommerce_tagging",
            {"title": "Desk Lamp", "description": "LED lamp"},
        )
        lines = self.audit_log.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
