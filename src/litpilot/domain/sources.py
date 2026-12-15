"""Results of searching one source directly, as needed for the PRISMA-S search log."""

from dataclasses import dataclass

from litpilot.domain.record import Record


@dataclass(frozen=True)
class SourceResult:
    source: str  # "openalex", "pubmed", "europepmc"
    query: str  # exactly what was sent (never includes API keys)
    total: int  # hits reported by the source
    records: tuple[Record, ...]
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()  # parts of the query the source could not search


class SourceError(RuntimeError):
    """A source could not be searched (HTTP error, invalid query, missing API key...)."""


class TooManyResultsError(SourceError):
    def __init__(self, source: str, total: int, limit: int) -> None:
        super().__init__(
            f"{source}: {total} results exceed the limit of {limit}; narrow the search "
            "or raise the limit"
        )
        self.source = source
        self.total = total
        self.limit = limit
