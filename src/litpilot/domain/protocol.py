"""Review protocol: the research question as structured, reproducible data.

A protocol is a set of concepts combined with AND; the terms inside one concept are
combined with OR. Each concept carries free-text terms (searched in title/abstract) and
optional controlled-vocabulary headings (MeSH for PubMed/Cochrane, Emtree for Embase).
"""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ProtocolError(ValueError):
    """Raised when a protocol, concept, term or limit is invalid."""


class Framework(StrEnum):
    PICO = "PICO"
    PICOC = "PICOC"  # PICO plus Context, used for software-engineering reviews
    PCC = "PCC"
    SPIDER = "SPIDER"


FRAMEWORK_ELEMENTS: dict[Framework, tuple[str, ...]] = {
    Framework.PICO: ("Population", "Intervention", "Comparator", "Outcome"),
    Framework.PICOC: ("Population", "Intervention", "Comparison", "Outcome", "Context"),
    Framework.PCC: ("Population", "Concept", "Context"),
    Framework.SPIDER: (
        "Sample",
        "Phenomenon of Interest",
        "Design",
        "Evaluation",
        "Research type",
    ),
}

# Characters that are syntax in at least one target database (quotes delimit phrases,
# brackets/braces group or tag fields, ':' starts Embase/Cochrane field labels, '?' is a
# wildcard PubMed does not support).
_FORBIDDEN_CHARS = re.compile(r"[\"'()\[\]{}:?]")
_OPERATOR_WORDS = frozenset({"and", "or", "not", "near", "next", "adj", "w", "pre"})
# PubMed, the strictest target, requires at least 4 characters before a truncation '*'.
_MIN_TRUNCATION_ROOT = 4


def _normalise(text: str) -> str:
    return " ".join(text.split())


def _check_common(term: str, what: str) -> str:
    cleaned = _normalise(term)
    if not cleaned:
        raise ProtocolError(f"{what} must not be empty")
    if _FORBIDDEN_CHARS.search(cleaned):
        raise ProtocolError(f"{what} {cleaned!r} contains a reserved character: \"'()[]{{}}:?")
    return cleaned


def _check_operators(cleaned: str) -> None:
    # Free-text terms can end up unquoted (OpenAlex/Europe PMC AND groups, Cochrane NEXT),
    # where an operator word would change the query. Headings are always quoted.
    operators = [w for w in cleaned.split() if w.lower() in _OPERATOR_WORDS]
    if operators:
        raise ProtocolError(
            f"Free-text term {cleaned!r} contains the search operator {operators[0]!r}; "
            "split it into separate terms"
        )


def validate_free_text(term: str) -> str:
    """Return the normalised free-text term, or raise ProtocolError.

    Truncation is allowed only as a trailing '*' on a word with a root of at least
    4 characters, because that is the subset every target database supports.
    """
    cleaned = _check_common(term, "Free-text term")
    _check_operators(cleaned)
    for word in cleaned.split():
        if "*" not in word:
            continue
        root = word[:-1]
        if "*" in root or not word.endswith("*"):
            raise ProtocolError(f"Free-text term {cleaned!r}: '*' is only allowed at a word end")
        if len(root) < _MIN_TRUNCATION_ROOT:
            raise ProtocolError(
                f"Free-text term {cleaned!r}: truncated root {root!r} is shorter than "
                f"{_MIN_TRUNCATION_ROOT} characters"
            )
    return cleaned


def validate_heading(heading: str) -> str:
    """Return the normalised controlled-vocabulary heading, or raise ProtocolError."""
    cleaned = _check_common(heading, "Heading")
    if "*" in cleaned:
        raise ProtocolError(f"Heading {cleaned!r} must not contain truncation '*'")
    return cleaned


@dataclass(frozen=True)
class Concept:
    """One block of the search: synonyms combined with OR."""

    element: str
    label: str
    free_text: tuple[str, ...]
    mesh: tuple[str, ...] = ()
    emtree: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        label = _normalise(self.label)
        if not label:
            raise ProtocolError("Concept label must not be empty")
        if not self.free_text:
            raise ProtocolError(f"Concept {label!r} needs at least one free-text term")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "free_text", tuple(validate_free_text(t) for t in self.free_text))
        object.__setattr__(self, "mesh", tuple(validate_heading(h) for h in self.mesh))
        object.__setattr__(self, "emtree", tuple(validate_heading(h) for h in self.emtree))


@dataclass(frozen=True)
class Limits:
    """Publication year range (inclusive) and languages."""

    year_from: int | None = None
    year_to: int | None = None
    languages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ProtocolError(f"year_from {self.year_from} is after year_to {self.year_to}")
        languages = tuple(_normalise(lang).lower() for lang in self.languages)
        for lang in languages:
            if not lang.isalpha():
                raise ProtocolError(f"Language {lang!r} must be a single word, e.g. 'english'")
        object.__setattr__(self, "languages", languages)


@dataclass(frozen=True)
class Protocol:
    title: str
    framework: Framework
    concepts: tuple[Concept, ...]
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self) -> None:
        title = _normalise(self.title)
        if not title:
            raise ProtocolError("Protocol title must not be empty")
        if not self.concepts:
            raise ProtocolError("Protocol needs at least one concept")
        allowed = FRAMEWORK_ELEMENTS[self.framework]
        for concept in self.concepts:
            if concept.element not in allowed:
                raise ProtocolError(
                    f"Element {concept.element!r} is not part of {self.framework}; "
                    f"expected one of {', '.join(allowed)}"
                )
        object.__setattr__(self, "title", title)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation (the saved, reproducible artefact)."""
        return {
            "title": self.title,
            "framework": self.framework.value,
            "concepts": [
                {
                    "element": c.element,
                    "label": c.label,
                    "free_text": list(c.free_text),
                    "mesh": list(c.mesh),
                    "emtree": list(c.emtree),
                }
                for c in self.concepts
            ],
            "limits": {
                "year_from": self.limits.year_from,
                "year_to": self.limits.year_to,
                "languages": list(self.limits.languages),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Protocol":
        """Build a protocol from `to_dict` output; raise ProtocolError on bad input."""
        try:
            limits_data: dict[str, Any] = data.get("limits") or {}
            return cls(
                title=data["title"],
                framework=Framework(data["framework"]),
                concepts=tuple(
                    Concept(
                        element=c["element"],
                        label=c["label"],
                        free_text=tuple(c["free_text"]),
                        mesh=tuple(c.get("mesh", ())),
                        emtree=tuple(c.get("emtree", ())),
                    )
                    for c in data["concepts"]
                ),
                limits=Limits(
                    year_from=limits_data.get("year_from"),
                    year_to=limits_data.get("year_to"),
                    languages=tuple(limits_data.get("languages", ())),
                ),
            )
        except ProtocolError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ProtocolError(f"Invalid protocol data: {exc!r}") from exc
