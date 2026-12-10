"""Check on a record's own text that a protocol's terms occur as they are written.

Some sources cannot search a truncated phrase ("spontaneous thought*"): Europe PMC finds
nothing with '*' inside quotes, so it is asked for all the words instead, which also
matches "spontaneous activity is thought to". This module gives the protocol's meaning
back, on the title and abstract each record comes with: the words of a term follow each
other, in order; a word ending in '*' takes any ending; case, accents and punctuation
are ignored ("off-task" is "off task"). No word form is invented: the text decides.
"""

import re
from collections.abc import Sequence
from functools import cache

from litpilot.domain.record import Record, fold


@cache
def _pattern(term: str) -> re.Pattern[str] | None:
    words = [(fold(word.rstrip("*")), word.endswith("*")) for word in term.split()]
    parts = [
        r"\s+".join(map(re.escape, folded.split())) + (r"\w*" if truncated else r"\b")
        for folded, truncated in words
        if folded
    ]
    return re.compile(r"\b" + r"\s+".join(parts)) if parts else None


def mentions_any(text: str, terms: Sequence[str]) -> bool:
    """Whether the text contains at least one of the terms, as written (see above)."""
    folded = fold(text)
    return any((p := _pattern(term)) is not None and p.search(folded) for term in terms)


def passes_checks(record: Record, checks: Sequence[Sequence[str]]) -> bool:
    """Whether every group of terms (a concept's terms) occurs in the record's title or
    in its abstract, each read on its own so that a phrase never spans the two; a record
    without an abstract is checked on its title."""
    parts = [part for part in (record.title, record.abstract) if part]
    return all(any(mentions_any(part, terms) for part in parts) for terms in checks)
