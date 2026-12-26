"""How the MCP tools present the review's objects: plain dicts for the tools' results."""

from typing import Any

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.export import screening_id
from litpilot.domain.screening import Agreement
from litpilot.services.citations import RoundFlow, convergence, stopping_verdict
from litpilot.services.review import Review, ScreeningRun, stale_sources


def convergence_summary(review: Review) -> list[dict[str, Any]]:
    """Per citation round, how many of the studies it reached were already known."""
    return [
        {
            "round": c.number,
            "reached": c.reached,
            "already_known": c.known,
            "included": c.included,
            "included_already_known": c.included_known,
            "new_included": c.new_included,
            "saturation": c.saturation,
            "to_judge": c.to_judge,
            "without_full_text": c.without_text,
        }
        for c in convergence(review)
    ]


def stopping_summary(review: Review) -> dict[str, Any]:
    """The review's stopping rule and its verdict on the last citation round."""
    verdict = stopping_verdict(review)
    return {
        "last_below": review.stopping_rule.last_below,
        "max_rounds": review.stopping_rule.max_rounds,
        "due": verdict.due,
        "verdict": verdict.text,
    }


def protocol_summary(review: Review) -> dict[str, Any]:
    """The protocol version in force and the results of earlier versions."""
    stale = stale_sources(review)
    return {
        "version": review.protocol_version,
        "stale_searches": list(stale.searches),
        "stale_imports": list(stale.imports),
    }


def agreement_summary(agreement: Agreement) -> dict[str, Any]:
    return {
        "compared": agreement.compared,
        "agreed": agreement.agreed,
        "percent": agreement.percent,
        "kappa": agreement.kappa,
        "disagreements": list(agreement.disagreements),
    }


def round_summary(flow: RoundFlow) -> dict[str, Any]:
    search, found = flow.search, flow.found
    result = search.result
    return {
        "round": flow.number,
        "status": search.status.value,
        "searched_on": search.finished_at.date().isoformat() if search.finished_at else None,
        "seeds_given": search.seeds.count,
        "seeds_found": len(result.seeds) if result else 0,
        "cited_by_included": len(result.backward) if result else 0,
        "citing_included": len(result.forward) if result else 0,
        "new_records": len(found.records) if found else 0,
        "title_abstract": flow.title_abstract._asdict(),
        "full_text": flow.full_text._asdict(),
        "error": search.error,
    }


def job_errors_summary(review: Review) -> dict[str, dict[str, str]]:
    """The errors that escaped the review's background jobs, by step."""
    return {
        step: {"at": e.at.isoformat(), "error": e.error} for step, e in review.job_errors.items()
    }


def run_summary(run: ScreeningRun) -> dict[str, Any]:
    return {
        "status": run.status.value,
        "model": run.model,
        "prompt_version": run.prompt_version,
        "batches": run.batches,
        "decided": run.decided,
        "omitted": run.omitted,
        "requoted": run.requoted,
        "api_equivalent_usd": run.api_equivalent_usd,
        "error": run.error,
    }


def output_summary(review: Review) -> dict[str, Any]:
    output = review.output_folder
    if output is None:
        return {}
    return {
        "path": output.path,
        "refreshed_at": output.refreshed_at.isoformat() if output.refreshed_at else None,
        "step": output.step,
        "error": output.error,
    }


def screening_record(merged: MergedRecord) -> dict[str, Any]:
    r = merged.record
    return {
        "record_id": merged.members[0],
        "title": r.title,
        "abstract": r.abstract,
        "year": r.year,
        "journal": r.journal,
        "keywords": list(r.keywords),
        "doi": r.doi,
        "sources": list(merged.sources),
    }


def record_summary(merged: MergedRecord, position: int) -> dict[str, Any]:
    r = merged.record
    return {
        "id": screening_id(position),
        "title": r.title,
        "year": r.year,
        "doi": r.doi,
        "sources": list(merged.sources),
    }
