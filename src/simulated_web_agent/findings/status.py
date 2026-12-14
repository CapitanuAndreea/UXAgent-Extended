import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

DETECTOR_REPORTS = {
    "usability": "usability_issues.json",
    "functional": "functional_issues.json",
    "accessibility": "accessibility_issues.json",
}


def _new_status(trace_dir: Path) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": trace_dir.name,
        "detectors": {
            name: {
                "status": "not_run",
                "report_file": None,
                "issue_count": None,
                "reason": None,
                "error": None,
                "updated_at": None,
            }
            for name in DETECTOR_REPORTS
        },
    }


def _write_status(trace_dir: Path, status: dict) -> None:
    status_path = trace_dir / "detector_status.json"
    temporary_path = status_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(status_path)


def initialize_detector_status(trace_dirs: list[Path]) -> None:
    for trace_dir in trace_dirs:
        trace_dir = Path(trace_dir)
        if trace_dir.is_dir():
            _write_status(trace_dir, _new_status(trace_dir))


def update_detector_status(
    trace_dir: Path,
    detector: str,
    status_name: str,
    report_file: str | None = None,
    issue_count: int | None = None,
    reason: str | None = None,
    error: str | None = None,
) -> None:
    if detector not in DETECTOR_REPORTS:
        raise ValueError(f"Unknown detector: {detector}")

    status_path = trace_dir / "detector_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    else:
        status = _new_status(trace_dir)

    status["detectors"][detector] = {
        "status": status_name,
        "report_file": report_file,
        "issue_count": issue_count,
        "reason": reason,
        "error": error,
        "updated_at": datetime.now().astimezone().isoformat(),
    }
    _write_status(trace_dir, status)


def run_detector_for_traces(
    detector: str,
    detect: Callable[[list[Path]], list[Path]],
    trace_dirs: list[Path],
    missing_input: Callable[[Path], str | None] | None = None,
) -> list[Path]:
    if detector not in DETECTOR_REPORTS:
        raise ValueError(f"Unknown detector: {detector}")

    expected_report = DETECTOR_REPORTS[detector]
    failures = []
    for trace_dir in trace_dirs:
        trace_dir = Path(trace_dir)
        if not trace_dir.is_dir():
            continue

        reason = missing_input(trace_dir) if missing_input else None
        if reason:
            update_detector_status(
                trace_dir,
                detector,
                "skipped",
                reason=reason,
            )
            continue

        update_detector_status(trace_dir, detector, "running")
        try:
            generated_reports = detect([trace_dir])
            report_path = next(
                (
                    Path(path)
                    for path in generated_reports
                    if Path(path).name == expected_report
                    and Path(path).parent == trace_dir
                ),
                None,
            )
            if report_path is None:
                update_detector_status(
                    trace_dir,
                    detector,
                    "skipped",
                    reason="Detector completed without producing a report.",
                )
                continue

            payload = json.loads(report_path.read_text(encoding="utf-8"))
            issues = payload.get("issues") if isinstance(payload, dict) else None
            if not isinstance(issues, list):
                raise ValueError("Detector report must contain an issues array.")
            if any(not isinstance(issue, dict) for issue in issues):
                raise ValueError("Detector report issues must be JSON objects.")

            update_detector_status(
                trace_dir,
                detector,
                "completed",
                report_file=expected_report,
                issue_count=len(issues),
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            update_detector_status(
                trace_dir,
                detector,
                "failed",
                report_file=expected_report
                if (trace_dir / expected_report).exists()
                else None,
                error=error,
            )
            logger.exception(
                "%s detector failed for run %s",
                detector,
                trace_dir.name,
            )
            failures.append(trace_dir)

    return failures


def load_detector_status(trace_dir: Path) -> dict | None:
    status_path = trace_dir / "detector_status.json"
    if not status_path.exists():
        return None

    status = json.loads(status_path.read_text(encoding="utf-8"))
    if not isinstance(status, dict) or not isinstance(status.get("detectors"), dict):
        raise ValueError(f"Invalid detector status manifest: {status_path}")
    return status
