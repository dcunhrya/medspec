"""Report parsing helpers for MIMIC-CXR free-text reports."""

from __future__ import annotations

import re
from dataclasses import dataclass

SECTION_HEADER_RE = re.compile(
    r"^\s*(?:(?P<header>[A-Z][A-Z /_-]{2,40})\s*:\s*(?P<inline>.*)|(?P<header_only>[A-Z][A-Z /_-]{2,40})\s*)$",
    flags=re.MULTILINE | re.IGNORECASE,
)

FINDINGS_HEADERS = {"FINDINGS", "FINDING"}
IMPRESSION_HEADERS = {"IMPRESSION", "IMPRESSIONS"}
INDICATION_HEADERS = {"INDICATION", "HISTORY", "CLINICAL HISTORY", "REASON FOR EXAM"}
COMBINED_HEADERS = {
    "FINDINGS AND IMPRESSION",
    "FINDINGS/IMPRESSION",
    "FINDINGS IMPRESSION",
}
METADATA_HEADERS = {
    "FINAL REPORT",
    "EXAMINATION",
    "INDICATION",
    "TECHNIQUE",
    "COMPARISON",
    "HISTORY",
}


@dataclass(frozen=True, slots=True)
class ReportSections:
    raw_report: str
    clinical_indication: str
    findings: str
    impression: str
    report: str


def extract_report_sections(text: str, min_words: int = 20) -> ReportSections | None:
    """Extract findings/impression text and reject unusable reports."""
    cleaned = _clean_report_text(text)
    if not cleaned:
        return None

    sections = _split_sections(cleaned)
    clinical_indication = _normalize_whitespace(
        _first_section(sections, INDICATION_HEADERS)
    )
    findings = _normalize_whitespace(_first_section(sections, FINDINGS_HEADERS))
    impression = _normalize_whitespace(_first_section(sections, IMPRESSION_HEADERS))
    combined = _normalize_whitespace(_first_section(sections, COMBINED_HEADERS))

    if combined and not (findings or impression):
        findings = combined

    if findings or impression:
        report = _combine_report(findings, impression)
    else:
        report = _normalize_whitespace(cleaned)

    if not is_usable_report(report, min_words=min_words):
        return None
    if not _has_diagnostic_content(findings) and not _has_diagnostic_content(impression):
        return None

    return ReportSections(
        raw_report=text,
        clinical_indication=clinical_indication,
        findings=findings,
        impression=impression,
        report=report,
    )


def is_usable_report(text: str, min_words: int = 4) -> bool:
    report = _normalize_whitespace(text)
    if len(report) < 20:
        return False
    if len(re.findall(r"[A-Za-z]+", report)) < min_words:
        return False

    upper = report.upper().strip(" :")
    if upper in METADATA_HEADERS:
        return False
    placeholder_terms = ("XXXX", "___", "NOT AVAILABLE", "NO REPORT")
    return not any(term in upper for term in placeholder_terms)


def report_word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+", text))


def _clean_report_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    final_report_index = text.upper().find("FINAL REPORT")
    if final_report_index >= 0:
        text = text[final_report_index + len("FINAL REPORT") :]
    return text.strip()


def _split_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_HEADER_RE.finditer(text))
    sections: dict[str, str] = {}
    if not matches:
        return sections

    for index, match in enumerate(matches):
        header = _normalize_header(match.group("header") or match.group("header_only"))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        inline = (match.group("inline") or "").strip()
        body = "\n".join(part for part in (inline, text[start:end]) if part).strip(" \n:")
        if body:
            sections[header] = body
    return sections


def _first_section(sections: dict[str, str], headers: set[str]) -> str:
    for header in headers:
        if header in sections:
            return sections[header]
    return ""


def _normalize_header(header: str) -> str:
    return re.sub(r"\s+", " ", header.replace("_", " ").strip().upper())


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _combine_report(findings: str, impression: str) -> str:
    parts: list[str] = []
    if findings:
        parts.append(f"Findings: {findings}")
    if impression:
        parts.append(f"Impression: {impression}")
    return "\n\n".join(parts)


def parse_markdown_report_sections(text: str) -> tuple[str | None, str | None]:
    """Parse ``**Findings:**`` and ``**Impression:**`` sections from model output."""
    if not text or not text.strip():
        return None, None

    findings = _extract_markdown_section(text, "Findings")
    impression = _extract_markdown_section(text, "Impression")
    if findings is None and impression is None:
        return None, None
    return findings, impression


def _extract_markdown_section(text: str, header: str) -> str | None:
    pattern = re.compile(
        rf"\*\*{re.escape(header)}:\*\*\s*(.*?)(?=\n\s*\*\*[A-Za-z ]+:\*\*|\Z)",
        flags=re.DOTALL | re.IGNORECASE,
    )
    match = pattern.search(text)
    if not match:
        return None
    cleaned = _normalize_whitespace(match.group(1))
    return cleaned or None


def _has_diagnostic_content(text: str) -> bool:
    upper = text.upper().strip()
    if not upper:
        return False
    metadata_words = {"TECHNIQUE", "COMPARISON", "EXAMINATION", "PORTABLE CHEST"}
    if upper.strip(" :.") in metadata_words:
        return False
    return report_word_count(text) >= 3
