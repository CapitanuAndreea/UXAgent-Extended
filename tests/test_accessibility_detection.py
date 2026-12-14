import json
import tempfile
import unittest
from pathlib import Path

from src.simulated_web_agent.accessibility.detector import (
    run_accessibility_detection,
)
from src.simulated_web_agent.accessibility.rules import collect_static_violations


class AccessibilityDetectionTests(unittest.TestCase):
    def test_detects_static_html_issues_with_page_evidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "raw_html").mkdir()
            (trace_dir / "basic_info.json").write_text(
                json.dumps(
                    {
                        "persona": "A shopper",
                        "intent": "Find a book",
                        "start_url": "https://example.test/",
                    }
                ),
                encoding="utf-8",
            )
            (trace_dir / "observation_trace.jsonl").write_text(
                json.dumps(
                    {
                        "tabs": [
                            {
                                "is_active": True,
                                "url": "https://example.test/books",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (trace_dir / "raw_html" / "raw_html_0.html").write_text(
                """<!doctype html>
                <html>
                  <head><title>Books</title></head>
                  <body>
                    <img src="cover.jpg">
                    <img src="decorative.png" alt="">
                    <button></button>
                    <input type="search" id="search">
                    <label for="query">Query</label><input id="query">
                    <textarea>Default text</textarea>
                    <select><option>Choose a category</option></select>
                    <a href="/books">Books</a>
                    <iframe src="/preview"></iframe>
                  </body>
                </html>""",
                encoding="utf-8",
            )

            report_path = run_accessibility_detection([trace_dir])[0]
            report = json.loads(report_path.read_text(encoding="utf-8"))

            rule_ids = {
                evidence["type"]
                for issue in report["issues"]
                for evidence in issue["evidence"]
            }
            self.assertEqual(
                rule_ids,
                {"html-lang", "image-alt", "button-name", "control-label", "iframe-title"},
            )
            self.assertTrue(
                all(issue["source_detector"] == "accessibility" for issue in report["issues"])
            )
            self.assertEqual(
                sum(
                    evidence["type"] == "control-label"
                    for issue in report["issues"]
                    for evidence in issue["evidence"]
                ),
                3,
            )
            self.assertTrue(
                all(
                    issue["page_url"] == "https://example.test/books"
                    for issue in report["issues"]
                )
            )
            self.assertEqual(report["metadata"]["method"], "static_html_rules")
            self.assertEqual(report["metadata"]["snapshot_count"], 1)

    def test_ignores_hidden_content_and_flags_referenced_duplicate_ids(self):
        violations = collect_static_violations(
            """<html lang="en"><head><title>Test</title></head>
            <body>
              <div hidden><button></button><img src="hidden.png"></div>
              <div style="display: none"><button></button></div>
              <input aria-labelledby="ambiguous">
              <span id="ambiguous">First name</span>
              <span id="ambiguous">Second name</span>
              <span id="unused">Not referenced</span>
              <span id="unused">Also not referenced</span>
            </body></html>"""
        )

        self.assertEqual(
            [violation["rule_id"] for violation in violations],
            ["duplicate-referenced-id"],
        )
        self.assertEqual(violations[0]["wcag"], "4.1.2")

    def test_missing_html_snapshots_are_not_reported_as_accessible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)

            report_paths = run_accessibility_detection([trace_dir])

            self.assertEqual(report_paths, [])
            self.assertFalse((trace_dir / "accessibility_issues.json").exists())
