from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Evidence:
    type: str
    source: str
    step: int | None = None
    page_url: str | None = None
    content: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Issue:
    id: str
    title: str
    description: str
    category: str
    page_url: str
    evidence: list[Evidence]
    severity: str
    remediation: str
    evidence_status: str
    confidence: float
    source_detector: str = "usability"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionReport:
    schema_version: str
    run_id: str
    generated_at: str
    start_url: str
    persona: dict[str, Any]
    intent: str
    issues: list[Issue]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
