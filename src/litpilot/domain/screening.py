"""Screening by two independent passes: agreement, Cohen's kappa and final verdicts.

Two reviewers (two people, or two independent model runs) screen the same records without
seeing each other's decisions. Their agreement is reported as Cohen's kappa; a third
reviewer settles the records they disagree on. Records are identified by a key string
chosen by the caller; this module never sees the records themselves.
"""

import hashlib
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum


class Verdict(StrEnum):
    INCLUDE = "include"
    EXCLUDE = "exclude"


def cohen_kappa(pairs: Sequence[tuple[Verdict, Verdict]]) -> float | None:
    """Kappa of two reviewers' verdicts on the same records; None when undefined (no
    records, or both reviewers gave one and the same verdict to every record)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    chance = sum(
        (sum(1 for a, _ in pairs if a == v) / n) * (sum(1 for _, b in pairs if b == v) / n)
        for v in Verdict
    )
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


@dataclass(frozen=True)
class Agreement:
    compared: int  # records decided by both reviewers
    agreed: int
    kappa: float | None
    disagreements: tuple[str, ...]  # keys, in the first reviewer's order

    @property
    def percent(self) -> float | None:
        return 100 * self.agreed / self.compared if self.compared else None


def agreement(first: Mapping[str, Verdict], second: Mapping[str, Verdict]) -> Agreement:
    common = [key for key in first if key in second]
    pairs = [(first[key], second[key]) for key in common]
    disagreements = tuple(key for key in common if first[key] != second[key])
    return Agreement(
        len(common), len(common) - len(disagreements), cohen_kappa(pairs), disagreements
    )


def final_verdicts(
    first: Mapping[str, Verdict],
    second: Mapping[str, Verdict],
    resolver: Mapping[str, Verdict],
) -> dict[str, Verdict]:
    """Agreed verdicts, plus the resolver's verdict where the two passes disagree. Records
    not yet decided by both passes, or disagreed and unresolved, have no final verdict."""
    final: dict[str, Verdict] = {}
    for key in first:
        if key not in second:
            continue
        if first[key] == second[key]:
            final[key] = first[key]
        elif key in resolver:
            final[key] = resolver[key]
    return final


def audit_sample(keys: Iterable[str], size: int, seed: str) -> list[str]:
    """A reproducible random sample of keys for a human audit: the same keys and seed
    always give the same sample, whatever the order the keys come in."""
    if size < 1:
        raise ValueError("An audit sample needs at least one record")
    ordered = sorted(set(keys))
    # S311 warns against `random` for security; this is reproducible sampling, not crypto.
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))  # noqa: S311
    return rng.sample(ordered, min(size, len(ordered)))
