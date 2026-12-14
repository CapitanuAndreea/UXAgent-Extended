import json
from datetime import datetime
from pathlib import Path

from .evidence import load_json, load_observation_trace
from ..findings.models import DetectionReport as UsabilityReport
from .rules import apply_rules


def run_usability_detection(trace_dirs: list[Path]) -> list[Path]:
    reports = []

    for trace_dir in trace_dirs:
        if not isinstance(trace_dir, (str, Path)):
            continue
        if not isinstance(trace_dir, Path):
            trace_dir = Path(trace_dir)
        if not trace_dir.exists():
            continue

        basic_info = load_json(trace_dir / "basic_info.json", {})
        memory = load_json(trace_dir / "memory_trace.json", [])
        observations = load_observation_trace(trace_dir / "observation_trace.jsonl")

        if not isinstance(basic_info, dict):
            basic_info = {}
        if not isinstance(memory, list):
            memory = []

        issues = apply_rules(
            trace_dir=trace_dir,
            basic_info=basic_info,
            memory=memory,
            observations=observations,
        )

        start_url = ""
        for observation in observations:
            tabs = observation.get("tabs")
            if isinstance(tabs, list):
                for tab in tabs:
                    if isinstance(tab, dict) and tab.get("url"):
                        start_url = str(tab["url"])
                        break
            if start_url:
                break

        report = UsabilityReport(
            schema_version="1.1",
            run_id=trace_dir.name,
            generated_at=datetime.now().astimezone().isoformat(),
            start_url=start_url,
            persona=basic_info,
            intent=str(basic_info.get("intent") or ""),
            issues=issues,
            metadata={
                "issue_count": len(issues),
                "detector": "deterministic_v1",
            },
        )

        output_path = trace_dir / "usability_issues.json"
        output_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        reports.append(output_path)

    return reports
