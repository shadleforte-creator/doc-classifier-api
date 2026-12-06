"""Rule based information extraction: parties, dates and money amounts.

Regular expressions are used on purpose. They are fast, explainable and easy to test.
The trade off is that they only find patterns they were written for, which is why the
extractor is measured against labelled data in evaluate.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
)

DATE_PATTERNS = [
    rf"\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",             # March 5, 2024
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTH},?\s+\d{{4}}\b",  # 5 March 2024
    r"\b\d{4}-\d{2}-\d{2}\b",                                              # 2024-03-05
    r"\b\d{1,2}/\d{1,2}/\d{4}\b",                                          # 03/05/2024
]

_NUM = r"\d[\d,]*(?:\.\d{1,2})?"
MONEY_PATTERN = (
    rf"(?:USD|EUR|GBP|CAD|CHF)\s?{_NUM}"
    rf"|[$€£]\s?{_NUM}"
    rf"|\b{_NUM}\s?(?:dollars|euros|pounds|USD|EUR|GBP|CAD|CHF)\b"
)

_COMPANY_SUFFIX = r"(?:Inc\.|LLC|Ltd\.|Limited|Corp\.|Corporation|LLP|PLC|Co\.)"
# Names never cross a line break and only end in a period when it is part of a company suffix.
_TOKEN = r"(?:[A-Z][A-Za-z'’&-]*|&)"
_NAME = rf"[A-Z][A-Za-z'’&-]+(?:[ \t]+{_TOKEN}){{0,3}}(?:[ \t]+{_COMPANY_SUFFIX})?"
COMPANY_PATTERN = rf"\b(?:{_TOKEN}[ \t]+){{1,4}}{_COMPANY_SUFFIX}"

# "Label: Name" and "Label Name" style cues that introduce a person or company.
ROLE_WORDS = (
    r"Landlord|Tenant|Employee|Employer|Plaintiff|Defendant|Buyer|Seller|Client|Provider|Vendor|Customer"
    r"|Disclosing Party|Receiving Party|Bill To|From|Dear|Judge|Petitioner|Respondent"
)
ROLE_PATTERN = rf"\b(?:{ROLE_WORDS})\s*:?\s+({_NAME})"
BETWEEN_PATTERN = rf"\bbetween\s+({_NAME})(?:\s*\([^)]*\))?\s*,?\s+and\s+({_NAME})"
FAVOR_PATTERN = rf"in favor of\s+({_NAME})\s+against\s+({_NAME})"
VERSUS_PATTERN = rf"({_NAME})\s*,?\s*(?:Plaintiff,?\s*)?\n?\s*\bv(?:s)?\.?\s*\n?\s*({_NAME})"

_STOP_FIRST_WORDS = {"Defendant", "Plaintiff", "Seller", "Buyer", "Client", "Provider", "Vendor", "Customer",
                     "Landlord", "Tenant", "Employer", "Employee", "Judge", "Honorable", "Receiving", "Disclosing",
                     "Party", "Bill", "Petitioner", "Respondent", "The", "This", "That", "These", "Dear", "To", "From", "And", "Between", "By", "Hi", "Hello",
                     "Date", "Dated", "Subject", "Case", "Notice", "Court", "Order", "Invoice", "Page", "Please"}
_NOT_NAMES = {"Plaintiff", "Defendant", "Client", "Provider", "Employer", "Employee", "Buyer", "Seller", "Landlord",
              "Tenant", "Agreement", "Court", "Signature", "Date", "Dated", "Issued", "Items", "Terms", "Total",
              "Description", "Payment", "Services", "Counsel", "Ingredients", "Attendees", "Confidential"}


@dataclass
class Extraction:
    """Everything found in one document."""

    parties: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[str]]:
        return {"parties": self.parties, "dates": self.dates, "amounts": self.amounts}


def _unique(items: list[str]) -> list[str]:
    """Remove duplicates but keep the order of first appearance."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _clean_name(raw: str) -> str:
    """Trim stray punctuation and leading filler words from a candidate name."""
    words = raw.strip(" ,;:()\"'").split()
    while words and words[0].rstrip(".,") in _STOP_FIRST_WORDS:
        words = words[1:]
    name = " ".join(words).strip(" ,;:")
    # A trailing period belongs to the name only for company suffixes like Inc. or Ltd.
    if name.endswith(".") and not re.search(_COMPANY_SUFFIX + r"$", name):
        name = name.rstrip(".")
    return name


def _is_valid_name(name: str) -> bool:
    if not name or name in _NOT_NAMES:
        return False
    return len(name.replace(".", "")) >= 3


def extract_dates(text: str) -> list[str]:
    """Find calendar dates in the common written and numeric formats."""
    found: list[tuple[int, str]] = []
    for pattern in DATE_PATTERNS:
        found += [(m.start(), m.group(0)) for m in re.finditer(pattern, text)]
    found.sort()
    return _unique([d for _, d in found])


def extract_amounts(text: str) -> list[str]:
    """Find money amounts such as $5,000.00, USD 4,200 or 3,000 dollars."""
    found = [m.group(0).strip().rstrip(",.") for m in re.finditer(MONEY_PATTERN, text)]
    return _unique(found)


def extract_parties(text: str) -> list[str]:
    """Find company and person names using suffixes and role cues."""
    found: list[tuple[int, str]] = []
    for m in re.finditer(COMPANY_PATTERN, text):
        found.append((m.start(), _clean_name(m.group(0))))
    for m in re.finditer(BETWEEN_PATTERN, text):
        for i in (1, 2):
            found.append((m.start(i), _clean_name(m.group(i))))
    for m in re.finditer(ROLE_PATTERN, text):
        found.append((m.start(1), _clean_name(m.group(1))))
    for pattern in (VERSUS_PATTERN, FAVOR_PATTERN):
        for m in re.finditer(pattern, text):
            for i in (1, 2):
                found.append((m.start(i), _clean_name(m.group(i))))
    found.sort()
    names = [n for _, n in found if _is_valid_name(n)]
    # Drop a name that is only part of a longer name already found (e.g. a person inside a company).
    longest = [n for n in names if not any(n != o and n in o for o in names)]
    return _unique(longest)


def extract(text: str) -> Extraction:
    """Run all extractors on a document."""
    return Extraction(parties=extract_parties(text), dates=extract_dates(text), amounts=extract_amounts(text))
