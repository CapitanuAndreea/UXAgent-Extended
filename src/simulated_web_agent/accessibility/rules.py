from collections import defaultdict
from typing import Any, Optional

from bs4 import BeautifulSoup, Tag


def _is_hidden(element: Tag) -> bool:
    for candidate in (element, *element.parents):
        if not isinstance(candidate, Tag):
            continue
        if candidate.has_attr("hidden"):
            return True
        if str(candidate.get("aria-hidden", "")).lower() == "true":
            return True
        style = str(candidate.get("style", "")).lower()
        declarations = {
            key.strip(): value.strip()
            for declaration in style.split(";")
            if ":" in declaration
            for key, value in [declaration.split(":", 1)]
        }
        if (
            declarations.get("display") == "none"
            or declarations.get("visibility") == "hidden"
            or declarations.get("content-visibility") == "hidden"
        ):
            return True
    return False


def _has_programmatic_name(element: Tag, soup: BeautifulSoup) -> bool:
    for attribute in ("aria-label", "title"):
        if str(element.get(attribute, "")).strip():
            return True

    labelled_by = str(element.get("aria-labelledby", "")).split()
    if labelled_by:
        referenced_text = " ".join(
            str(target.get("aria-label") or target.get("title") or "")
            or target.get_text(" ", strip=True)
            for element_id in labelled_by
            if (target := soup.find(id=element_id)) is not None
        )
        if referenced_text.strip():
            return True
    return False


def _has_accessible_name(element: Tag, soup: BeautifulSoup) -> bool:
    if _has_programmatic_name(element, soup):
        return True
    if element.get_text(" ", strip=True):
        return True

    return any(str(image.get("alt", "")).strip() for image in element.find_all("img"))


def _has_label(control: Tag, soup: BeautifulSoup) -> bool:
    if _has_programmatic_name(control, soup):
        return True

    if (
        control.name == "input"
        and str(control.get("type", "")).lower() == "image"
        and str(control.get("alt", "")).strip()
    ):
        return True

    control_id = control.get("id")
    if control_id:
        label = soup.find("label", attrs={"for": control_id})
        if label and label.get_text(" ", strip=True):
            return True

    parent_label = control.find_parent("label")
    return bool(parent_label and parent_label.get_text(" ", strip=True))


def _target(element: Tag, soup: BeautifulSoup) -> str:
    if element.name == "[document]":
        return "html"

    segments = []
    current: Optional[Tag] = element
    while current is not None and current.name != "[document]":
        parent = current.parent
        siblings = (
            parent.find_all(current.name, recursive=False)
            if isinstance(parent, Tag)
            else [current]
        )
        segments.append(f"{current.name}:nth-of-type({siblings.index(current) + 1})")
        current = parent if isinstance(parent, Tag) else None
    return " > ".join(reversed(segments))


def collect_static_violations(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    violations: list[dict[str, Any]] = []

    def add(
        element: Tag,
        rule_id: str,
        title: str,
        description: str,
        category: str,
        severity: str,
        remediation: str,
        wcag: str,
    ):
        violations.append(
            {
                "rule_id": rule_id,
                "title": title,
                "description": description,
                "category": category,
                "severity": severity,
                "remediation": remediation,
                "wcag": wcag,
                "target": _target(element, soup),
                "tag": element.name,
            }
        )

    html_element = soup.find("html")
    if html_element is None or not str(html_element.get("lang", "")).strip():
        add(
            html_element or soup,
            "html-lang",
            "Document language is not declared",
            "The HTML document has no non-empty lang attribute.",
            "document_metadata",
            "medium",
            "Set the html lang attribute to the primary language of the page.",
            "3.1.1",
        )

    title = soup.find("title")
    if title is None or not title.get_text(" ", strip=True):
        add(
            html_element or soup,
            "document-title",
            "Document title is missing",
            "The page has no non-empty title element.",
            "document_metadata",
            "medium",
            "Provide a concise, descriptive title for the page.",
            "2.4.2",
        )

    for element in soup.find_all("img"):
        if _is_hidden(element):
            continue
        if element.has_attr("alt") or _has_accessible_name(element, soup):
            continue
        add(
            element,
            "image-alt",
            "Image has no text alternative",
            "A visible image has neither an alt attribute nor another accessible name.",
            "text_alternatives",
            "high",
            "Add concise alternative text, or use alt=\"\" when the image is decorative.",
            "1.1.1",
        )

    for element in soup.find_all(["a", "button"]):
        if element.name == "a" and not element.has_attr("href"):
            continue
        if _is_hidden(element) or _has_accessible_name(element, soup):
            continue
        add(
            element,
            f"{element.name}-name",
            f"{element.name.capitalize()} has no accessible name",
            f"A visible {element.name} has no text or programmatic accessible name.",
            "navigation" if element.name == "a" else "controls",
            "high",
            f"Give the {element.name} concise text or an accessible name.",
            "4.1.2",
        )

    for element in soup.find_all(attrs={"role": ["link", "button"]}):
        if element.name in {"a", "button"} or _is_hidden(element):
            continue
        if _has_accessible_name(element, soup):
            continue
        role = str(element.get("role"))
        add(
            element,
            f"{role}-name",
            f"Control with role={role} has no accessible name",
            f"A visible element with role={role} has no text or programmatic name.",
            "navigation" if role == "link" else "controls",
            "high",
            "Give the control concise text or an accessible name.",
            "4.1.2",
        )

    for control in soup.find_all(["input", "select", "textarea"]):
        if _is_hidden(control):
            continue
        input_type = str(control.get("type", "text")).lower()
        if control.name == "input" and input_type in {
            "hidden",
            "submit",
            "reset",
            "button",
        }:
            continue
        if _has_label(control, soup):
            continue
        add(
            control,
            "control-label",
            "Form control has no accessible label",
            f"A visible {control.name} control has no associated label or accessible name.",
            "forms",
            "high",
            "Associate a visible label with the control or provide an accessible name.",
            "1.3.1, 3.3.2, 4.1.2",
        )

    for iframe in soup.find_all("iframe"):
        if _is_hidden(iframe):
            continue
        if _has_programmatic_name(iframe, soup):
            continue
        add(
            iframe,
            "iframe-title",
            "Embedded frame has no accessible title",
            "A visible iframe has no title or other accessible name.",
            "embedded_content",
            "medium",
            "Add a concise title describing the embedded content.",
            "4.1.2",
        )

    referenced_ids = {
        element_id
        for element in soup.find_all(True)
        for attribute in (
            "for",
            "aria-labelledby",
            "aria-describedby",
            "aria-controls",
            "aria-owns",
        )
        for element_id in str(element.get(attribute, "")).split()
    }
    id_elements: dict[str, list[Tag]] = defaultdict(list)
    for element in soup.find_all(attrs={"id": True}):
        element_id = str(element.get("id", "")).strip()
        if element_id:
            id_elements[element_id].append(element)
    for element_id, elements in id_elements.items():
        if len(elements) < 2 or element_id not in referenced_ids:
            continue
        element = elements[0]
        add(
            element,
            "duplicate-referenced-id",
            "Referenced ID is duplicated",
            f"The id '{element_id}' is referenced but is used by {len(elements)} elements.",
            "semantic_structure",
            "medium",
            "Make each id unique so labels and ARIA references resolve unambiguously.",
            "4.1.2",
        )

    return violations
