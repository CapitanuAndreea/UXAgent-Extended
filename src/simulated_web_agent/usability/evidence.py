import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not load JSON trace %s: %s", path, exc)
        return default


def load_observation_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    observations = []
    position = 0

    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse observation trace %s: %s", path, exc)
            break
        if isinstance(value, dict):
            observations.append(value)
        elif isinstance(value, list):
            observations.extend(item for item in value if isinstance(item, dict))

    if not observations:
        try:
            value = json.loads(text)
            if isinstance(value, list):
                observations = [item for item in value if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

    return observations


def get_active_url(observation: dict[str, Any]) -> str:
    tabs = observation.get("tabs")
    if isinstance(tabs, list):
        for tab in tabs:
            if isinstance(tab, dict) and tab.get("is_active"):
                return str(tab.get("url") or "")
    if isinstance(tabs, list):
        for tab in tabs:
            if isinstance(tab, dict) and tab.get("url"):
                return str(tab["url"])
    return ""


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
