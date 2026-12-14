import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from .evidence import (
    extract_page_count,
    extract_result_count,
    get_active_url,
)
from ..findings.models import Evidence, Issue as UsabilityIssue

logger = logging.getLogger(__name__)


def _parse_actions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    actions = []
    for index, item in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(item, str):
            continue
        try:
            action = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(action, dict):
            action["_trace_index"] = index
            actions.append(action)
    return actions


def _parse_survey(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _mentions_catalog_friction(value: Any) -> bool:
    text = str(value).lower()
    context_terms = (
        "book",
        "catalog",
        "result",
        "page",
        "browse",
        "search",
        "filter",
        "navigation",
    )
    friction_terms = (
        "overwhelm",
        "too many",
        "difficult",
        "hard to",
        "slow",
        "inefficient",
        "no easy",
        "large volume",
    )
    return any(term in text for term in context_terms) and any(
        term in text for term in friction_terms
    )


def _evidence_status(evidence_types: set[str]) -> tuple[str, float]:
    distinct = len(evidence_types)
    if distinct >= 3:
        return "confirmed", 0.90
    if distinct >= 2:
        return "supported", 0.75
    if distinct == 1:
        return "weakly_supported", 0.55
    return "hypothesis", 0.30


def apply_rules(
    trace_dir: Path,
    basic_info: dict[str, Any],
    memory: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> list[UsabilityIssue]:
    issues: list[UsabilityIssue] = []
    actions = _parse_actions(trace_dir / "action_trace.json")
    survey = _parse_survey(trace_dir / "survey_result.json")
    run_id = trace_dir.name

    targets = [
        str(action.get("target"))
        for action in actions
        if action.get("target")
    ]
    repeated_targets = [
        target for target, count in Counter(targets).items() if count > 1
    ]
    if repeated_targets:
        evidence = [
            Evidence(
                type="repeated_action",
                source="action_trace.json",
                step=index,
                content=f"Repeated target: {target}",
                data={"target": target, "count": count},
            )
            for target in repeated_targets
            for index, count in [(targets.index(target), targets.count(target))]
        ]
        status, confidence = _evidence_status({"action_trace"})
        issues.append(
            UsabilityIssue(
                id=f"{run_id}-USABILITY-001",
                title="Repeated interaction with the same target",
                description=(
                    "The agent selected the same interface target more than once "
                    "during a short run."
                ),
                category="interaction_efficiency",
                page_url=get_active_url(observations[0]) if observations else "",
                evidence=evidence,
                severity="medium",
                remediation=(
                    "Check whether the target provides clear feedback and reconsider "
                    "its labeling or interaction state."
                ),
                evidence_status=status,
                confidence=confidence,
            )
        )

    large_catalog_observations = []
    for step, observation in enumerate(observations):
        result_count = extract_result_count(observation)
        page_count = extract_page_count(observation)
        if (result_count and result_count >= 100) or (page_count and page_count >= 10):
            large_catalog_observations.append((step, observation, result_count, page_count))

    if large_catalog_observations:
        memory_mentions = [
            item for item in memory
            if isinstance(item, dict)
            and item.get("kind") in {"reflection", "thought", "plan"}
            and _mentions_catalog_friction(item.get("content", ""))
        ]
        survey_feedback = [
            answer for answer in survey.get("answers", [])
            if isinstance(answer, dict)
            and (
                str(answer.get("value", "")).strip() in {"1", "2"}
                or _mentions_catalog_friction(answer.get("reason", ""))
            )
        ]
        evidence_types = {"observation"}
        evidence = []
        for step, observation, result_count, page_count in large_catalog_observations:
            evidence.append(
                Evidence(
                    type="large_result_set",
                    source="observation_trace.jsonl",
                    step=step,
                    page_url=get_active_url(observation),
                    content=(
                        f"{result_count or 'unknown'} results, "
                        f"{page_count or 'unknown'} pages"
                    ),
                    data={
                        "result_count": result_count,
                        "page_count": page_count,
                        "input_element_count": len(
                            observation.get("input_elements") or []
                        ),
                        "clickable_element_count": len(
                            observation.get("clickable_elements") or []
                        ),
                    },
                )
            )
        if memory_mentions:
            evidence_types.add("user_feedback")
            evidence.extend(
                Evidence(
                    type="agent_search_concern",
                    source="memory_trace.json",
                    step=item.get("timestamp"),
                    content=str(item.get("content", "")),
                    data={"kind": item.get("kind"), "importance": item.get("importance")},
                )
                for item in memory_mentions[:5]
            )
        if survey_feedback:
            evidence_types.add("user_feedback")
            evidence.extend(
                Evidence(
                    type="survey_experience_report",
                    source="survey_result.json",
                    content=answer.get("reason"),
                    data={
                        "question_id": answer.get("question_id"),
                        "value": answer.get("value"),
                    },
                )
                for answer in survey_feedback
            )

        status, confidence = _evidence_status(evidence_types)
        page_url = get_active_url(large_catalog_observations[0][1])
        severity = (
            "medium"
            if any(
                str(answer.get("value", "")).strip() in {"1", "2"}
                for answer in survey_feedback
            )
            else "low"
        )
        issues.append(
            UsabilityIssue(
                id=f"{run_id}-USABILITY-002",
                title="Large catalog may increase browsing effort",
                description=(
                    "The page exposes a large result set or many pages. This may "
                    "increase browsing effort, particularly when the simulated user "
                    "reports feeling overwhelmed."
                ),
                category="search_and_filtering",
                page_url=page_url,
                evidence=evidence,
                severity=severity,
                remediation=(
                    "Consider adding prominent search and sorting controls; keep "
                    "existing category navigation visible and easy to use."
                ),
                evidence_status=status,
                confidence=confidence,
            )
        )

    terminated = any(
        observation.get("terminated") is True for observation in observations
    )
    if observations and not terminated and not actions:
        evidence_types = {"observation"}
        evidence = [
            Evidence(
                type="missing_termination",
                source="observation_trace.jsonl",
                step=len(observations) - 1,
                page_url=get_active_url(observations[-1]),
                content="The run ended without a terminate action or terminated state.",
            )
        ]
        status, confidence = _evidence_status(evidence_types)
        issues.append(
            UsabilityIssue(
                id=f"{run_id}-USABILITY-003",
                title="Task could not be completed",
                description=(
                    "The simulation stopped without reaching a terminated state or "
                    "a terminal action."
                ),
                category="task_completion",
                page_url=get_active_url(observations[-1]),
                evidence=evidence,
                severity="high",
                remediation=(
                    "Review the affected page flow, missing controls and error states "
                    "that may prevent users from completing the intended task."
                ),
                evidence_status=status,
                confidence=confidence,
            )
        )

    return issues
