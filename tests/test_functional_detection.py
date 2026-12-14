import json
import tempfile
import unittest
from pathlib import Path

from src.simulated_web_agent.functional.detector import run_functional_detection


class FunctionalDetectionTests(unittest.TestCase):
    def test_action_error_creates_evidence_backed_functional_issue(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "basic_info.json").write_text(
                json.dumps(
                    {
                        "persona": "A shopper",
                        "intent": "Open a product page",
                    }
                ),
                encoding="utf-8",
            )
            (trace_dir / "action_result_trace.jsonl").write_text(
                json.dumps(
                    {
                        "step": 1,
                        "action": {"action": "click", "target": "product_link"},
                        "page_url": "https://example.test/",
                        "error": "Error executing action: target not found",
                        "terminated": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            report_paths = run_functional_detection([trace_dir])

            self.assertEqual(len(report_paths), 1)
            report = json.loads(report_paths[0].read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["failed_action_count"], 1)
            issue = report["issues"][0]
            self.assertEqual(issue["source_detector"], "functional")
            self.assertEqual(issue["category"], "interaction_execution")
            self.assertEqual(issue["page_url"], "https://example.test/")
            self.assertEqual(issue["evidence_status"], "weakly_supported")
            self.assertIn("target not found", issue["evidence"][0]["content"])

    def test_successful_actions_do_not_create_issues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "basic_info.json").write_text("{}", encoding="utf-8")
            (trace_dir / "action_result_trace.jsonl").write_text(
                json.dumps(
                    {
                        "step": 0,
                        "action": {"action": "click", "target": "product_link"},
                        "page_url": "https://example.test/product",
                        "error": None,
                        "terminated": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            report_path = run_functional_detection([trace_dir])[0]
            report = json.loads(report_path.read_text(encoding="utf-8"))

            self.assertEqual(report["issues"], [])
            self.assertEqual(report["metadata"]["action_count"], 1)
            self.assertEqual(report["metadata"]["failed_action_count"], 0)

    def test_missing_action_result_trace_is_not_reported_as_clean(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "basic_info.json").write_text("{}", encoding="utf-8")

            report_paths = run_functional_detection([trace_dir])

            self.assertEqual(report_paths, [])
            self.assertFalse((trace_dir / "functional_issues.json").exists())
