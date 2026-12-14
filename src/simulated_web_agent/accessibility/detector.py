import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from ..findings.evidence import get_active_url, load_json, load_observation_trace
from ..findings.models import DetectionReport, Evidence, Issue
from .rules import collect_static_violations

logger = logging.getLogger(__name__)


def _step_number(path: Path) -> int | None:
    match = re.search(r"raw_html_(\d+)$", path.stem)
    return int(match.group(1)) if match else None


def run_accessibility_detection(trace_dirs: list[Path]) -> list[Path]:
    report_paths = []

    for trace_dir in trace_dirs:
        if not isinstance(trace_dir, (str, Path)):
            continue
        trace_dir = Path(trace_dir)
        if not trace_dir.is_dir():
            continue

        html_paths = sorted(
            trace_dir.glob("raw_html/raw_html_*.html"),
            key=lambda path: _step_number(path) or 0,
        )
        if not html_paths:
            logger.warning(
                "Accessibility detection skipped for %s: raw HTML snapshots are missing.",
                trace_dir,
            )
            continue

        basic_info = load_json(trace_dir / "basic_info.json", {})
        if not isinstance(basic_info, dict):
            basic_info = {}
        observations = load_observation_trace(
            trace_dir / "observation_trace.jsonl"
        )
        url_by_step = {
            index: get_active_url(observation)
            for index, observation in enumerate(observations)
        }

        grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
        for html_path in html_paths:
            step = _step_number(html_path)
            try:
                html = html_path.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("Could not read HTML snapshot %s: %s", html_path, exc)
                continue

            page_url = url_by_step.get(step, "") if step is not None else ""
            for violation in collect_static_violations(html):
                key = (
                    violation["rule_id"],
                    page_url,
                    violation["target"],
                )
                if key not in grouped:
                    grouped[key] = {
                        "violation": violation,
                        "evidence": [],
                    }
                grouped[key]["evidence"].append(
                    Evidence(
                        type=violation["rule_id"],
                        source=str(html_path.relative_to(trace_dir)),
                        step=step,
                        page_url=page_url or None,
                        content=violation["description"],
                        data={
                            "wcag": violation["wcag"],
                            "target": violation["target"],
                            "tag": violation["tag"],
                        },
                    )
                )

        issues = []
        for index, grouped_item in enumerate(grouped.values(), 1):
            violation = grouped_item["violation"]
            issues.append(
                Issue(
                    id=f"{trace_dir.name}-ACCESSIBILITY-{index:03}",
                    title=violation["title"],
                    description=violation["description"],
                    category=violation["category"],
                    page_url=grouped_item["evidence"][0].page_url or "",
                    evidence=grouped_item["evidence"],
                    severity=violation["severity"],
                    remediation=violation["remediation"],
                    evidence_status="confirmed",
                    confidence=0.9,
                    source_detector="accessibility",
                )
            )

        start_url = str(basic_info.get("start_url") or "")
        if not start_url and observations:
            start_url = get_active_url(observations[0])

        report = DetectionReport(
            schema_version="1.1",
            run_id=trace_dir.name,
            generated_at=datetime.now().astimezone().isoformat(),
            start_url=start_url,
            persona=basic_info,
            intent=str(basic_info.get("intent") or ""),
            issues=issues,
            metadata={
                "issue_count": len(issues),
                "detector": "static_html_a11y_v1",
                "snapshot_count": len(html_paths),
                "method": "static_html_rules",
            },
        )
        output_path = trace_dir / "accessibility_issues.json"
        output_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report_paths.append(output_path)

    return report_paths
