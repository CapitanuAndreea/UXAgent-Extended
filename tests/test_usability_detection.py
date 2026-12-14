import json
import tempfile
import unittest
from pathlib import Path

from src.simulated_web_agent.usability.detector import run_usability_detection
from src.simulated_web_agent.usability.evidence import load_observation_trace
from src.simulated_web_agent.findings.models import Evidence, Issue


class UsabilityDetectionTests(unittest.TestCase):
    def test_large_catalog_issue_uses_structured_evidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "basic_info.json").write_text(
                json.dumps(
                    {
                        "persona": "A quick mobile shopper",
                        "intent": "Find and open a book",
                    }
                ),
                encoding="utf-8",
            )
            (trace_dir / "memory_trace.json").write_text(
                json.dumps(
                    [
                        {
                            "kind": "reflection",
                            "content": "There are too many results and no easy search.",
                            "timestamp": 0,
                            "importance": 0.8,
                        },
                        {
                            "kind": "thought",
                            "content": "I hope I didn't leave the kettle on because there are too many numbers.",
                            "timestamp": 1,
                            "importance": 0.2,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            (trace_dir / "action_trace.json").write_text(
                json.dumps(
                    [
                        json.dumps(
                            {
                                "action": "click",
                                "target": "next",
                                "description": "Open the next page",
                            }
                        )
                    ]
                ),
                encoding="utf-8",
            )
            observation = {
                "html": "<strong>1000</strong><strong>1</strong><strong>20</strong>"
                "results - showingto. Page 1 of 50",
                "clickable_elements": ["next"],
                "input_elements": [],
                "tabs": [
                    {
                        "is_active": True,
                        "url": "https://example.test/books",
                    }
                ],
                "terminated": False,
            }
            (trace_dir / "observation_trace.jsonl").write_text(
                json.dumps(observation) + json.dumps({**observation, "step": 1}),
                encoding="utf-8",
            )
            (trace_dir / "survey_result.json").write_text(
                json.dumps(
                    {
                        "answers": [
                            {
                                "question_id": "q1",
                                "value": "3",
                                "reason": "I felt overwhelmed by the large volume of books across many pages.",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report_paths = run_usability_detection([trace_dir])

            self.assertEqual(len(report_paths), 1)
            report = json.loads(report_paths[0].read_text(encoding="utf-8"))
            issue = next(
                item
                for item in report["issues"]
                if item["category"] == "search_and_filtering"
            )
            self.assertEqual(report["schema_version"], "1.1")
            self.assertEqual(issue["page_url"], "https://example.test/books")
            self.assertEqual(issue["source_detector"], "usability")
            self.assertIn(issue["evidence_status"], {"supported", "confirmed"})
            evidence_types = {item["source"] for item in issue["evidence"]}
            self.assertIn("observation_trace.jsonl", evidence_types)
            self.assertIn("memory_trace.json", evidence_types)
            self.assertIn("survey_result.json", evidence_types)
            self.assertFalse(
                any(
                    "kettle" in str(item.get("content", "")).lower()
                    for item in issue["evidence"]
                )
            )
            survey_evidence = next(
                item
                for item in issue["evidence"]
                if item["source"] == "survey_result.json"
            )
            self.assertEqual(survey_evidence["data"]["value"], "3")
            self.assertEqual(issue["severity"], "low")

    def test_shared_issue_model_supports_other_detectors(self):
        issue = Issue(
            id="run-FUNCTIONAL-001",
            title="Link does not navigate",
            description="The link did not reach its expected destination.",
            category="navigation",
            page_url="https://example.test/",
            evidence=[
                Evidence(
                    type="navigation_failure",
                    source="observation_trace.jsonl",
                    step=1,
                    page_url="https://example.test/",
                    content="URL remained unchanged after clicking the link.",
                )
            ],
            severity="medium",
            remediation="Repair the link destination.",
            evidence_status="supported",
            confidence=0.8,
            source_detector="functional",
        )

        payload = issue.to_dict()
        schema_path = (
            Path(__file__).parents[1]
            / "src"
            / "simulated_web_agent"
            / "findings"
            / "issue.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["source_detector"], "functional")
        self.assertEqual(set(payload), set(schema["required"]))
        self.assertEqual(set(payload["evidence"][0]), set(schema["$defs"]["evidence"]["required"]))

    def test_concatenated_observation_objects_are_parsed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            path = trace_dir / "observation_trace.jsonl"
            path.write_text(
                '{"step": 0, "terminated": false}'
                '{"step": 1, "terminated": true}',
                encoding="utf-8",
            )

            observations = load_observation_trace(path)

            self.assertEqual(
                observations,
                [
                    {"step": 0, "terminated": False},
                    {"step": 1, "terminated": True},
                ],
            )

    def test_opinion_without_observable_evidence_is_not_a_large_catalog_issue(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "basic_info.json").write_text(
                json.dumps({"persona": "A persona", "intent": "Browse"}),
                encoding="utf-8",
            )
            (trace_dir / "memory_trace.json").write_text(
                json.dumps(
                    [
                        {
                            "kind": "reflection",
                            "content": "I feel this website is confusing.",
                            "timestamp": 0,
                            "importance": 0.5,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (trace_dir / "observation_trace.jsonl").write_text(
                json.dumps(
                    {
                        "html": "<h1>Home</h1>",
                        "tabs": [
                            {
                                "is_active": True,
                                "url": "https://example.test/",
                            }
                        ],
                        "terminated": True,
                    }
                ),
                encoding="utf-8",
            )

            report_paths = run_usability_detection([trace_dir])
            report = json.loads(report_paths[0].read_text(encoding="utf-8"))

            self.assertEqual(report["issues"], [])
