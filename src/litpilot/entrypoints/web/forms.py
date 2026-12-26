"""Convert between the HTML protocol form and Protocol, and decode uploaded files.

Form fields: title, framework, year_from, year_to, languages, and for each concept i:
c{i}_element, c{i}_label, c{i}_free_text, c{i}_mesh, c{i}_emtree (textareas take one
term per line). Concepts left entirely blank are ignored.
"""

import codecs
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from litpilot.domain.protocol import FRAMEWORK_ELEMENTS, Framework, Protocol, ProtocolError

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_CONCEPT_KEY = re.compile(r"^c(\d+)_label$")
_CONCEPT_FIELDS = ("label", "free_text", "mesh", "emtree")


@dataclass(frozen=True)
class ConceptFields:
    element: str = ""
    label: str = ""
    free_text: str = ""
    mesh: str = ""
    emtree: str = ""

    @property
    def blank(self) -> bool:
        return not any(getattr(self, name).strip() for name in _CONCEPT_FIELDS)


@dataclass(frozen=True)
class ProtocolFields:
    """What the form shows: raw strings, so invalid input can be redisplayed as typed."""

    framework: str = Framework.PICO.value
    title: str = ""
    year_from: str = ""
    year_to: str = ""
    languages: str = ""
    concepts: tuple[ConceptFields, ...] = field(default_factory=tuple)
    reason: str = ""  # why an existing review's protocol is changed

    @property
    def elements(self) -> tuple[str, ...]:
        if self.framework in Framework:
            return FRAMEWORK_ELEMENTS[Framework(self.framework)]
        return FRAMEWORK_ELEMENTS[Framework.PICO]

    @classmethod
    def blank_for(cls, framework: str = Framework.PICO.value) -> "ProtocolFields":
        elements = cls(framework=framework).elements
        return cls(
            framework=framework, concepts=tuple(ConceptFields(element=e) for e in elements[:2])
        )

    @classmethod
    def from_form(cls, form: Mapping[str, str]) -> "ProtocolFields":
        indices = sorted({int(m.group(1)) for key in form if (m := _CONCEPT_KEY.match(key))})
        concepts = tuple(
            ConceptFields(
                element=form.get(f"c{i}_element", ""),
                label=form.get(f"c{i}_label", ""),
                free_text=form.get(f"c{i}_free_text", ""),
                mesh=form.get(f"c{i}_mesh", ""),
                emtree=form.get(f"c{i}_emtree", ""),
            )
            for i in indices
        )
        return cls(
            framework=form.get("framework", Framework.PICO.value),
            title=form.get("title", ""),
            year_from=form.get("year_from", ""),
            year_to=form.get("year_to", ""),
            languages=form.get("languages", ""),
            concepts=concepts,
            reason=form.get("reason", ""),
        )

    @classmethod
    def from_protocol(cls, protocol: Protocol) -> "ProtocolFields":
        limits = protocol.limits
        return cls(
            framework=protocol.framework.value,
            title=protocol.title,
            year_from="" if limits.year_from is None else str(limits.year_from),
            year_to="" if limits.year_to is None else str(limits.year_to),
            languages=", ".join(limits.languages),
            concepts=tuple(
                ConceptFields(
                    element=c.element,
                    label=c.label,
                    free_text="\n".join(c.free_text),
                    mesh="\n".join(c.mesh),
                    emtree="\n".join(c.emtree),
                )
                for c in protocol.concepts
            ),
        )

    def with_concept_added(self) -> "ProtocolFields":
        used = {c.element for c in self.concepts}
        element = next((e for e in self.elements if e not in used), self.elements[0])
        return replace(self, concepts=(*self.concepts, ConceptFields(element=element)))

    def with_concept_removed(self, index: int) -> "ProtocolFields":
        kept = tuple(c for i, c in enumerate(self.concepts) if i != index)
        return replace(self, concepts=kept)


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _year(value: str, label: str) -> int | None:
    value = value.strip()
    if not value:
        return None
    if not value.isdigit():
        raise ProtocolError(f"{label} must be a year such as 2010, not {value!r}")
    return int(value)


def protocol_from_fields(fields: ProtocolFields) -> Protocol:
    """Validate the form; raise ProtocolError with a message fit for the user."""
    if fields.framework not in Framework:
        raise ProtocolError("Choose a framework: PICO, PICOC, PCC or SPIDER")
    concepts = [
        {
            "element": c.element,
            "label": c.label,
            "free_text": _lines(c.free_text),
            "mesh": _lines(c.mesh),
            "emtree": _lines(c.emtree),
        }
        for c in fields.concepts
        if not c.blank
    ]
    limits = {
        "year_from": _year(fields.year_from, "First year"),
        "year_to": _year(fields.year_to, "Last year"),
        "languages": [w for w in re.split(r"[,;\s]+", fields.languages) if w],
    }
    data = {
        "title": fields.title,
        "framework": fields.framework,
        "concepts": concepts,
        "limits": limits,
    }
    return Protocol.from_dict(data)


def decode_upload(data: bytes) -> str:
    """Decode an export file: UTF-16 if it has a UTF-16 BOM, else UTF-8, else Windows-1252."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")
