import re
from pathlib import Path
from typing import Any

from ..findings.evidence import get_active_url, load_json, load_observation_trace


def extract_result_count(observation: dict[str, Any]) -> int | None:
    html = str(observation.get("html") or "")
    match = re.search(r"<strong[^>]*>(\d+)</strong>", html)
    if not match:
        match = re.search(r"\b(\d{2,})\s+results?\b", html, re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def extract_page_count(observation: dict[str, Any]) -> int | None:
    html = str(observation.get("html") or "")
    match = re.search(r"Page\s+\d+\s+of\s+(\d+)", html, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None
