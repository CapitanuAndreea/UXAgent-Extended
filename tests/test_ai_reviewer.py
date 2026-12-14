import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.simulated_web_agent.findings.status import (
    initialize_detector_status,
    run_detector_for_traces,
    update_detector_status,
)
from src.simulated_web_agent.reviewer.detector import run_ai_reviewer


def _issue(detector, issue_id, evidence_source):
    return {
        "id": issue_id,
        "title": "A control is not clearly labelled",
        "description": "A visible control has no accessible label.",
        "category": "forms",
        "page_url": "https://example.test/",
        "evidence": [
            {
                "type": "control-label",
                "source": evidence_source,
                "step": 0,
                "page_url": "https://example.test/",
                "content": "The input has no associated label.",
                "data": {"target": "input:nth-of-type(1)"},
            }
        ],
        "severity": "medium",
        "remediation": "Provide an accessible label.",
        "evidence_status": "confirmed",
        "confidence": 0.9,
        "source_detector": detector,
    }


def _write_report(trace_dir, detector, issues):
    filename = {
        "usability": "usability_issues.json",
        "functional": "functional_issues.json",
        "accessibility": "accessibility_issues.json",
    }[detector]
    path = trace_dir / filename
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "run_id": trace_dir.name,
                "generated_at": "2026-01-01T00:00:00+00:00",
                "start_url": "https://example.test/",
                "persona": {"persona": "A user"},
                "intent": "Complete a form",
                "issues": issues,
                "metadata": {"issue_count": len(issues)},
            }
        ),
        encoding="utf-8",
    )
    return path


class DetectorStatusTests(unittest.TestCase):
    def test_records_not_run_skipped_failed_and_completed_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            initialize_detector_status([trace_dir])

            def empty_detector(trace_dirs):
                return [
                    _write_report(trace_dirs[0], "usability", [])
                ]

            def failing_detector(_trace_dirs):
                raise RuntimeError(
                    f"synthetic detector failure for {_trace_dirs[0].name}"
                )

            failures = run_detector_for_traces(
                "usability",
                empty_detector,
                [trace_dir],
            )
            skipped = run_detector_for_traces(
                "functional",
                lambda trace_dirs: self.fail(
                    f"Detector should not run for {trace_dirs[0].name}"
                ),
                [trace_dir],
                missing_input=lambda path: f"required trace is missing in {path.name}",
            )
            failed = run_detector_for_traces(
                "accessibility",
                failing_detector,
                [trace_dir],
            )

            self.assertEqual(failures, [])
            self.assertEqual(skipped, [])
            self.assertEqual(failed, [trace_dir])
            status = json.loads(
                (trace_dir / "detector_status.json").read_text(encoding="utf-8")
            )["detectors"]
            self.assertEqual(status["usability"]["status"], "completed")
            self.assertEqual(status["usability"]["issue_count"], 0)
            self.assertEqual(status["functional"]["status"], "skipped")
            self.assertEqual(status["accessibility"]["status"], "failed")

    def test_not_run_detector_is_preserved_in_review_without_inference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            initialize_detector_status([trace_dir])

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(),
            ) as llm:
                report_path = asyncio.run(run_ai_reviewer([trace_dir]))[0]

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["review_status"], "blocked")
            self.assertEqual(report["detector_status"]["usability"]["status"], "not_run")
            self.assertIn("No conclusion", report["executive_summary"])
            llm.assert_not_awaited()

    def test_legacy_empty_report_is_not_confused_with_missing_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            _write_report(trace_dir, "functional", [])

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(),
            ) as llm:
                report_path = asyncio.run(run_ai_reviewer([trace_dir]))[0]

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["review_status"], "completed")
            self.assertEqual(report["detector_status"]["functional"]["status"], "completed")
            self.assertEqual(report["detector_status"]["functional"]["issue_count"], 0)
            self.assertEqual(report["detector_status"]["usability"]["status"], "unknown")
            self.assertEqual(report["detector_status"]["accessibility"]["status"], "unknown")
            self.assertEqual(report["prioritized_findings"], [])
            llm.assert_not_awaited()

    def test_analysis_verification_and_decision_preserve_evidence_and_merge_duplicates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "raw_html").mkdir()
            (trace_dir / "memory_trace.json").write_text("[]", encoding="utf-8")
            (trace_dir / "raw_html" / "raw_html_0.html").write_text(
                "<html><body></body></html>",
                encoding="utf-8",
            )
            initialize_detector_status([trace_dir])
            usability_issue = _issue(
                "usability",
                "sample-USABILITY-001",
                "memory_trace.json",
            )
            accessibility_issue = _issue(
                "accessibility",
                "sample-ACCESSIBILITY-001",
                "raw_html/raw_html_0.html",
            )
            _write_report(trace_dir, "usability", [usability_issue])
            _write_report(trace_dir, "accessibility", [accessibility_issue])
            update_detector_status(
                trace_dir,
                "usability",
                "completed",
                report_file="usability_issues.json",
                issue_count=1,
            )
            update_detector_status(
                trace_dir,
                "accessibility",
                "completed",
                report_file="accessibility_issues.json",
                issue_count=1,
            )
            update_detector_status(
                trace_dir,
                "functional",
                "failed",
                error="RuntimeError: test failure",
            )
            usability_key = "sample-USABILITY-001"
            accessibility_key = "sample-ACCESSIBILITY-001"
            issue_refs = [
                {"source_key": usability_key, "evidence_index": 0},
                {"source_key": accessibility_key, "evidence_index": 0},
            ]
            llm_responses = [
                {
                    "candidate_groups": [
                        {
                            "issue_ids": [usability_key, accessibility_key],
                            "relationship_hypothesis": "duplicate",
                            "rationale": "Both reports describe the same unlabeled control.",
                            "evidence_refs": issue_refs,
                        }
                    ]
                },
                {
                    "issue_assessments": [
                        {
                            "source_key": usability_key,
                            "support_status": "supported",
                            "rationale": "The trace contains a concrete control observation.",
                            "evidence_refs": [issue_refs[0]],
                        },
                        {
                            "source_key": accessibility_key,
                            "support_status": "supported",
                            "rationale": "The saved HTML supports the missing-label finding.",
                            "evidence_refs": [issue_refs[1]],
                        },
                    ],
                    "group_assessments": [
                        {
                            "issue_ids": [usability_key, accessibility_key],
                            "relationship": "duplicate",
                            "rationale": "Both findings concern the same control and defect.",
                            "evidence_refs": issue_refs,
                        }
                    ],
                },
                {
                    "executive_summary": "One supported form-label issue needs correction.",
                    "decisions": [
                        {
                            "group_id": "group-001",
                            "severity": "high",
                            "severity_rationale": "The missing name prevents identifying the control.",
                            "priority_rationale": "The problem directly blocks form use.",
                            "action": "fix",
                            "recommendation": "Add a visible label associated with the control.",
                        }
                    ],
                },
            ]

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(side_effect=llm_responses),
            ) as llm:
                report_path = asyncio.run(run_ai_reviewer([trace_dir]))[0]

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(llm.await_count, 3)
            self.assertEqual(report["detector_status"]["functional"]["status"], "failed")
            self.assertEqual(len(report["source_findings"]), 2)
            self.assertEqual(len(report["prioritized_findings"]), 1)
            finding = report["prioritized_findings"][0]
            self.assertEqual(finding["source_keys"], [usability_key, accessibility_key])
            self.assertEqual(finding["verification_status"], "supported")
            self.assertEqual(finding["severity"], "high")
            self.assertEqual(len(finding["evidence_refs"]), 2)
            self.assertTrue(
                all(
                    item["available"]
                    for item in report["process"]["inventory"]["evidence_sources"]
                )
            )

    def test_hallucinated_issue_reference_fails_without_writing_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "memory_trace.json").write_text("[]", encoding="utf-8")
            initialize_detector_status([trace_dir])
            _write_report(
                trace_dir,
                "usability",
                [_issue("usability", "known-issue", "memory_trace.json")],
            )
            update_detector_status(
                trace_dir,
                "usability",
                "completed",
                report_file="usability_issues.json",
                issue_count=1,
            )

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(
                    return_value={
                        "candidate_groups": [
                            {
                                "issue_ids": ["invented-issue"],
                                "relationship_hypothesis": "single",
                                "rationale": "Unsupported model output.",
                                "evidence_refs": [],
                            }
                        ]
                    }
                ),
            ):
                with self.assertRaisesRegex(ValueError, "invented issue IDs"):
                    asyncio.run(run_ai_reviewer([trace_dir]))

            self.assertFalse((trace_dir / "ai_review.json").exists())

    def test_unavailable_evidence_cannot_be_confirmed_or_fixed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            initialize_detector_status([trace_dir])
            issue = _issue("usability", "unverified", "missing_trace.json")
            _write_report(trace_dir, "usability", [issue])
            update_detector_status(
                trace_dir,
                "usability",
                "completed",
                report_file="usability_issues.json",
                issue_count=1,
            )
            source_key = "unverified"
            evidence_ref = {"source_key": source_key, "evidence_index": 0}
            llm_responses = [
                {
                    "candidate_groups": [
                        {
                            "issue_ids": [source_key],
                            "relationship_hypothesis": "single",
                            "rationale": "One detector finding requires review.",
                            "evidence_refs": [evidence_ref],
                        }
                    ]
                },
                {
                    "issue_assessments": [
                        {
                            "source_key": source_key,
                            "support_status": "unsupported",
                            "rationale": "The original evidence file is unavailable.",
                            "evidence_refs": [],
                        }
                    ],
                    "group_assessments": [
                        {
                            "issue_ids": [source_key],
                            "relationship": "single",
                            "rationale": "No duplicate relation was assessed.",
                            "evidence_refs": [],
                        }
                    ],
                },
                {
                    "executive_summary": "The finding needs source evidence before action.",
                    "decisions": [
                        {
                            "group_id": "group-001",
                            "severity": "low",
                            "severity_rationale": "Impact cannot be established from the missing trace.",
                            "priority_rationale": "Evidence must be recovered first.",
                            "action": "investigate",
                            "recommendation": "Recover the trace and verify the control label.",
                        }
                    ],
                },
            ]

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(side_effect=llm_responses),
            ):
                report_path = asyncio.run(run_ai_reviewer([trace_dir]))[0]

            report = json.loads(report_path.read_text(encoding="utf-8"))
            finding = report["prioritized_findings"][0]
            self.assertEqual(finding["verification_status"], "unsupported")
            self.assertEqual(finding["evidence_refs"], [])
            self.assertEqual(finding["action"], "investigate")
            evidence_entry = report["process"]["inventory"]["evidence_sources"][0]
            self.assertFalse(evidence_entry["available"])

    def test_decision_response_order_becomes_final_priority_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_dir = Path(temp_dir)
            (trace_dir / "memory_trace.json").write_text("[]", encoding="utf-8")
            initialize_detector_status([trace_dir])
            first = _issue("usability", "first", "memory_trace.json")
            second = _issue("usability", "second", "memory_trace.json")
            _write_report(trace_dir, "usability", [first, second])
            update_detector_status(
                trace_dir,
                "usability",
                "completed",
                report_file="usability_issues.json",
                issue_count=2,
            )
            first_key = "first"
            second_key = "second"
            llm_responses = [
                {
                    "candidate_groups": [
                        {
                            "issue_ids": [first_key],
                            "relationship_hypothesis": "single",
                            "rationale": "First issue candidate.",
                            "evidence_refs": [
                                {"source_key": first_key, "evidence_index": 0}
                            ],
                        },
                        {
                            "issue_ids": [second_key],
                            "relationship_hypothesis": "single",
                            "rationale": "Second issue candidate.",
                            "evidence_refs": [
                                {"source_key": second_key, "evidence_index": 0}
                            ],
                        },
                    ]
                },
                {
                    "issue_assessments": [
                        {
                            "source_key": first_key,
                            "support_status": "supported",
                            "rationale": "First issue has evidence.",
                            "evidence_refs": [
                                {"source_key": first_key, "evidence_index": 0}
                            ],
                        },
                        {
                            "source_key": second_key,
                            "support_status": "supported",
                            "rationale": "Second issue has evidence.",
                            "evidence_refs": [
                                {"source_key": second_key, "evidence_index": 0}
                            ],
                        },
                    ],
                    "group_assessments": [
                        {
                            "issue_ids": [first_key],
                            "relationship": "single",
                            "rationale": "First is distinct.",
                            "evidence_refs": [
                                {"source_key": first_key, "evidence_index": 0}
                            ],
                        },
                        {
                            "issue_ids": [second_key],
                            "relationship": "single",
                            "rationale": "Second is distinct.",
                            "evidence_refs": [
                                {"source_key": second_key, "evidence_index": 0}
                            ],
                        },
                    ],
                },
                {
                    "executive_summary": "The second issue has the highest priority.",
                    "decisions": [
                        {
                            "group_id": "group-002",
                            "severity": "high",
                            "severity_rationale": "High user impact.",
                            "priority_rationale": "This blocks the task.",
                            "action": "fix",
                            "recommendation": "Fix the second issue.",
                        },
                        {
                            "group_id": "group-001",
                            "severity": "low",
                            "severity_rationale": "Low impact.",
                            "priority_rationale": "Workaround exists.",
                            "action": "fix",
                            "recommendation": "Fix the first issue.",
                        },
                    ],
                },
            ]

            with patch(
                "src.simulated_web_agent.reviewer.detector._call_llm",
                new=AsyncMock(side_effect=llm_responses),
            ):
                report_path = asyncio.run(run_ai_reviewer([trace_dir]))[0]

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                report["prioritized_findings"][0]["source_keys"],
                [second_key],
            )
            self.assertEqual(report["prioritized_findings"][0]["rank"], 1)
