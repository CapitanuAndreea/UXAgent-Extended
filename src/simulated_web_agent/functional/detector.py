import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from ..findings.models import DetectionReport, Evidence, Issue

logger = logging.getLogger(__name__)


def _load_action_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    results = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Could not parse action result trace %s line %d: %s",
                path,
                line_number,
                exc,
            )
            continue
        if isinstance(result, dict):
            results.append(result)
    return results


def _normalize_action(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            action = json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
        if isinstance(action, dict):
            return action
    return {}


def _describe_failure(action: dict[str, Any]) -> tuple[str, str, str]:
    action_name = str(action.get("action") or "unknown")
    target = str(action.get("target") or action.get("url") or "")
    target_description = f" on target '{target}'" if target else ""

    if action_name in {"goto_url", "back", "forward", "new_tab"}:
        return (
            "navigation",
            f"Navigation interaction failed: {action_name}",
            f"Review the target and destination, and ensure the navigation action "
            f"works reliably{target_description}.",
        )
    if action_name in {"type", "raw_type", "select", "clear", "key_press"}:
        return (
            "form_interaction",
            f"Form interaction failed: {action_name}",
            f"Check that the control accepts the requested interaction and provides "
            f"clear validation feedback{target_description}.",
        )
    return (
        "interaction_execution",
        f"Interface action failed: {action_name}",
        f"Review the interface target and the expected interaction state"
        f"{target_description}.",
    )


def run_functional_detection(trace_dirs: list[Path]) -> list[Path]:
    report_paths = []

    for trace_dir in trace_dirs:
        if not isinstance(trace_dir, (str, Path)):
            continue
        trace_dir = Path(trace_dir)
        if not trace_dir.is_dir():
            continue

        try:
            basic_info = json.loads(
                (trace_dir / "basic_info.json").read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            basic_info = {}
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Could not load basic run info from %s: %s",
                trace_dir / "basic_info.json",
                exc,
            )
            basic_info = {}
        if not isinstance(basic_info, dict):
            basic_info = {}

        action_result_path = trace_dir / "action_result_trace.jsonl"
        if not action_result_path.exists():
            logger.warning(
                "Functional detection skipped for %s: action result trace is missing.",
                trace_dir,
            )
            continue

        issues = []
        action_results = _load_action_results(action_result_path)
        for result in action_results:
            error = result.get("error")
            if not isinstance(error, str) or not error.strip():
                continue

            action = _normalize_action(result.get("action"))
            category, title, remediation = _describe_failure(action)
            step = result.get("step")
            step_number = step if isinstance(step, int) else len(issues) + 1
            issue_id = f"{trace_dir.name}-FUNCTIONAL-{step_number:03}"
            page_url = str(result.get("page_url") or "")
            action_name = str(action.get("action") or "unknown")
            issues.append(
                Issue(
                    id=issue_id,
                    title=title,
                    description=(
                        f"The simulator recorded an execution error for the "
                        f"'{action_name}' action. This confirms that the interaction "
                        "failed during this run, but does not by itself establish "
                        "whether the root cause is the website, the selected target, "
                        "or the browser environment."
                    ),
                    category=category,
                    page_url=page_url,
                    evidence=[
                        Evidence(
                            type="action_execution_error",
                            source="action_result_trace.jsonl",
                            step=step_number,
                            page_url=page_url or None,
                            content=error,
                            data={"action": action},
                        )
                    ],
                    severity="medium",
                    remediation=remediation,
                    evidence_status="weakly_supported",
                    confidence=0.65,
                    source_detector="functional",
                )
            )

        report = DetectionReport(
            schema_version="1.1",
            run_id=trace_dir.name,
            generated_at=datetime.now().astimezone().isoformat(),
            start_url=str(
                basic_info.get("start_url")
                or next(
                    (
                        result.get("page_url")
                        for result in action_results
                        if result.get("page_url")
                    ),
                    "",
                )
            ),
            persona=basic_info,
            intent=str(basic_info.get("intent") or ""),
            issues=issues,
            metadata={
                "issue_count": len(issues),
                "detector": "functional_trace_v1",
                "action_count": len(action_results),
                "failed_action_count": len(issues),
            },
        )
        output_path = trace_dir / "functional_issues.json"
        output_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report_paths.append(output_path)

    return report_paths
