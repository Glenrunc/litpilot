# litpilot

**Exhaustive, reproducible literature reviews, from the search to data charting.**

The search phase of a systematic review usually takes one to two weeks: translating the
question into each database's syntax, running the searches, merging the exports,
removing duplicates, chasing citations and documenting everything for PRISMA.
litpilot automates that phase and keeps a complete audit trail. Through its MCP server,
Claude can also screen the records, retrieve the open-access full texts and chart the
included studies, each step logged for the methods section.

| On 16 Cochrane reviews ([benchmark](benchmarks/recall/README.md), 15 December 2026) | |
|---|---:|
| Included studies found by a quick protocol written from the review title | **95%** (471/496) |
| ... after citation searching | **97%** (483/496) |
| Sources searched directly | 6 (PubMed, Europe PMC, OpenAlex, Semantic Scholar, arXiv, ClinicalTrials.gov) |
| Databases given a ready-to-run search string | 6 (PubMed, Embase, Scopus, Web of Science, Cochrane, IEEE Xplore) |

> **Status: early development.** The MCP server covers every step and saves reviews on
> your computer; the local web interface covers the search phase only and keeps reviews
> in memory. The search strings for licensed databases have not yet been run in those
> databases ([validation protocol](benchmarks/search_strings/README.md)): check them
> before using them in a published review.

## Contents

- [Quick start](#quick-start)
- [What it does](#what-it-does)
- [Using it with Claude (MCP)](#using-it-with-claude-mcp)
- [How each source is searched](#how-each-source-is-searched)
- [Web interface](#web-interface)
- [Python API](#python-api)
- [Roadmap](#roadmap)
- [Development](#development)

## Quick start

litpilot is proprietary: use it only with written permission (see [License](#license)).
With [uv](https://docs.astral.sh/uv/) and [Claude Code](https://claude.com/claude-code):

```bash
git clone https://github.com/Glenrunc/litpilot.git
cd litpilot && uv sync
claude mcp add litpilot -- uv --directory "$PWD" run litpilot-mcp
```

Then, in Claude Code: *"Build a PICO search for exercise in adults with type 2 diabetes,
search the open sources, deduplicate and export the records to ~/review/records.ris."*

A free [OpenAlex key](https://openalex.org/settings/api) is worth getting first: without
it, OpenAlex stops at 100 results (see [settings](#settings-and-api-keys)).

## What it does

Each step is separate, so a review uses only what it needs: the search alone (then screen
in Rayyan, Covidence or Zotero), the rest after screening elsewhere, or everything.

| Step | What litpilot does |
|---|---|
| 1. Question | PICO, PICOC, PCC or SPIDER concepts with free-text synonyms and MeSH / Emtree headings, year range and languages, saved as JSON. MeSH headings and their official synonyms are suggested from the NLM; nothing is added until you accept it. |
| 2. Search strings | One string per database, in its exact syntax. Licensed databases cannot be queried on your behalf: you run the string there and export the results. What a database cannot express is left out with a note. |
| 3. Direct searches | PubMed, Europe PMC, OpenAlex, Semantic Scholar, arXiv and the ClinicalTrials.gov registry, in the background; an author search (ORCIDs or OpenAlex ids) adds every work of given authors. |
| 4. Imports | RIS, BibTeX (ACM Digital Library, dblp), PubMed MEDLINE, Web of Science tab-delimited, Scopus CSV. |
| 5. Deduplication | Across all sources, with a log of every merge; versions of one work (preprint, paper, repository deposits) are linked and counted once; errata, corrections, retractions and data or code deposits are attached to the article they cite and not screened as new studies. |
| 6. Citation searching | Backward and forward from the included studies (OpenAlex), in rounds; earlier rounds and their decisions are kept. |
| 7. Screening | Two blinded passes, a resolver and a human audit, on title and abstract, then on full text; automated passes run in isolated model sessions. |
| 8. Full texts | Open-access PDFs (OpenAlex, arXiv, repositories, Europe PMC), the registry record of a ClinicalTrials.gov trial, or PDFs you add one by one or by folder; a list of the PDFs still to obtain. |
| 9. Data charting | An extractor and a verifier fill in the protocol's charting form; every value quotes the article. |
| 10. Reporting | PRISMA-S search report (16 items), PRISMA 2020 flow diagram, RIS / CSV exports, and a folder kept up to date with all of it. |

## Using it with Claude (MCP)

The `litpilot-mcp` command is an MCP server exposing every step of a review as tools.
It runs on your own computer, with your own API keys.

### Install

**Claude Code**, for all your projects:

```bash
claude mcp add litpilot -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

To pass your OpenAlex key in the registration instead of `.env` (it is stored in your own
Claude Code settings):

```bash
claude mcp add litpilot -e OPENALEX_API_KEY=your-key -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

To keep a project's reviews inside the project, in a folder git ignores (add it to the
project's `.gitignore`), register the server for that project only, from its folder:

```bash
claude mcp add -s local litpilot -e LITPILOT_REVIEWS_DIR=/absolute/path/to/project/.litpilot -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

**Claude Desktop**: add to `claude_desktop_config.json` (use the absolute path of `uv` if
Claude Desktop does not find it, e.g. from `which uv`):

```json
{
  "mcpServers": {
    "litpilot": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/litpilot", "run", "litpilot-mcp"]
    }
  }
}
```

### Tools, by step

| Step | Tools |
|---|---|
| Question and search strings | `suggest_terms`, `create_review`, `update_protocol`, `list_reviews` |
| Search | `search_sources`, `search_status`, `search_authors`, `import_export`, `deduplicate`, `check_known_studies` |
| Citation searching | `chase_citations`, `chase_next_round`, `drop_last_citation_round`, `set_stopping_rule` |
| Screening | `screening_batch`, `record_screening`, `run_screening_pass`, `run_abstract_pass`, `screening_status`, `screening_audit`, `amend_criteria`, `import_included` |
| Full texts | `retrieve_full_texts`, `missing_full_texts`, `add_full_text`, `add_full_text_folder` |
| Data charting | `set_extraction_form`, `run_extraction`, `extraction_status`, `export_extraction` |
| Outputs | `export_records`, `prisma_report`, `set_output_folder`, `refresh_output_folder` |

Searches run in the background: `search_sources` returns after at most 2 minutes and
`search_status` reports progress, so a slow source never blocks the conversation. A
failed source can be rerun alone; the other results are kept. Tools return summaries;
full record lists go to files you name (absolute paths).

To correct the protocol of a review (a term a source refuses, a synonym the search
missed), call `update_protocol` with the whole new protocol and the reason, rather than
creating a new review. It returns the new search strings, as `create_review` does.

- The new protocol becomes the review's next version. Earlier versions are kept, with
  their date and reason, and the PRISMA report and `STATUS.md` list them.
- Results searched or imported under an earlier version stay in the review, and are
  screened, until replaced. `search_status` and `screening_status` list them as stale.
  An author search uses only the protocol's limits, so it goes stale only when they
  change.
- To replace them, run `search_sources` (and `search_authors`) again, and run the new
  strings in the other databases and import each new export with
  `import_export(replaces=...)`, naming the earlier file. The replaced file's records
  leave the review; a record keeps its screening decisions only when the new export
  gives it the same exported id (a numbered record, `#1`, is never matched by its
  number). In the PRISMA report, each strategy names the version it ran.
- Screening decisions follow their records.
- The change is refused while a search, a citation search, a screening pass or data
  charting is running.

### Where your data goes

- **Reviews** are saved under `$XDG_DATA_HOME/litpilot/reviews` (default
  `~/.local/share/litpilot/reviews`), or in the folder `LITPILOT_REVIEWS_DIR` names: one
  folder per review, so reviews survive restarts and `list_reviews` finds them again.
  Each saved review carries a format version: a newer litpilot reads older reviews, and
  an older one refuses a review saved by a newer version instead of misreading it.
  Use a reviews folder from one server at a time: a server never saves a review over a
  file another server changed since it read it (the step fails with a message instead),
  and its next call loads the review as saved, once no background job of it runs.
- **Exports** (`export_records`, `export_extraction`, `prisma_report`) are snapshots
  written where you say.
- **The output folder** (`set_output_folder`) is kept up to date instead: after every
  step that changes the review, litpilot rewrites, each file atomically and under fixed
  names, `STATUS.md` (the review's figures), the search, citation and included records
  (CSV), the full texts still to obtain (`missing_full_texts.csv`), the charting table,
  the PRISMA report and flow diagram, and the full text of each study included on full
  text in `fulltext/`. `MANIFEST.json` gives the folder's
  format version, each CSV's columns and which file holds which study's text; the
  version only changes when a file or column is removed, renamed or changes meaning.
  litpilot removes the texts it no longer lists from `fulltext/` and touches nothing
  else in the folder. Full texts are copyrighted: keep the folder out of any public
  repository. The folder is created if its parent exists; it must be writable and
  outside litpilot's own data folder (`LITPILOT_REVIEWS_DIR` when set), which is refused.
- **API keys** never appear in request URLs or logs: OpenAlex gets its key in a header,
  and HTTP request logging is off because NCBI only accepts its key in the URL.

### Screening in two independent passes

Claude (or a person) screens the records in two blinded passes, `reviewer="first"` and
`reviewer="second"`, ideally in separate subagents: `screening_batch` gives each pass only
the records it has not decided and never the other pass's decisions, and
`record_screening` stores each include/exclude decision with its reason.

- `screening_status` reports agreement and Cohen's kappa; a `resolver` pass settles the
  disagreements, seeing both decisions.
- Versions of one work that deduplication keeps apart (a preprint and its paper with two
  DOIs, several repository deposits) are linked when their titles are identical once
  normalised and they share an author name. Studies are counted by work, and a work whose
  versions got contradictory verdicts has no final verdict until the resolver settles it
  once for all its versions.
- `screening_audit` draws a reproducible random sample for a human check
  (`reviewer="human"`), whose agreement with the final verdicts is reported too. Calling
  it again draws a new round of records audited in no earlier round.
- The same steps run on full text (`stage="full_text"`) for the records included on title
  and abstract. Decisions are saved with the review and follow their records through a
  new deduplication.
- **Amending the criteria** (a protocol amendment): `amend_criteria` records the stage's
  new criteria as its next version, with the reason. The three passes, run with the new
  criteria, judge again the records the stage included or had judged without a final
  verdict yet (the excluded ones keep their verdict, since stricter criteria cannot bring
  them back), and any record not decided yet. Earlier decisions and passes are kept;
  every decision and pass names the version it applied, and an audit decision on a
  record judged again no longer counts. A record is then included only if included
  under the new version; those it excludes are reported as "excluded after the criteria
  amendment", with their reasons, in STATUS.md and the PRISMA report.

### Automated passes

`run_screening_pass` runs a whole pass in the background. Each batch of records goes to a
fresh `claude -p` session with no tools, no settings files, no memory and no saved
session, run from an empty folder, so the passes never see each other or the calling
conversation. It uses your Claude Code login.

- Each reply must hold one valid decision with a reason per record. Records a reply leaves
  out are asked again, up to three times; anything else invalid stops the pass, and
  running it again resumes.
- Both passes and the resolver must use the same eligibility criteria. The method, model,
  prompt version and criteria hash of each pass go into the PRISMA report.
- By default both passes use `sonnet`, since they judge every record, and the resolver
  `opus`, since it only settles disagreements. Two runs of the same model are consistent
  rather than independent judges, so the kappa is likely optimistic: give the second pass
  another model (`model=...`) for two different judges, and keep the human audit.
- `api_equivalent_usd` is what a run's calls would cost at API prices; with a Claude
  subscription nothing is billed, the calls count against your plan's usage limits.
- On full text, each article is judged alone from its text, and every decision must quote
  at least 20 characters of it. The quote is checked against the extracted text
  (ignoring case, punctuation and PDF line breaks); a quote that is not there stops the
  pass, so a decision cannot rest on an invented passage.

### Full texts

`retrieve_full_texts` seeks the open-access PDF of every record included on title and
abstract. OpenAlex gives the open-access links by DOI (or, for a record found through
OpenAlex without a DOI, by its OpenAlex id), and an arXiv DOI gives the arXiv PDF;
Unpaywall is not used, since it needs an email address with every request. A link counts
only if it really returns a PDF, read with pypdf. When no PDF can be read, Europe PMC's
open-access subset gives the article as JATS XML.

A record with neither a DOI nor an OpenAlex id is not given up on:

1. With a PMID, or a PMCID (a Europe PMC record of its PMC collection, `PMC:PMC123`), it
   goes straight to Europe PMC; a PMCID needs no search.
2. A record found through Semantic Scholar is looked up there by its paper id, for its
   DOI, PMID, PMCID, Microsoft Academic Graph id (which OpenAlex resolves) and
   open-access PDF link. `SEMANTIC_SCHOLAR_API_KEY` is used when set; without it,
   Semantic Scholar often refuses at busy times, and the title lookup below still runs.
3. Otherwise it is looked up in OpenAlex by its title, folded (case, accents and
   punctuation ignored), among the works found for it within a year of its year (at
   most 25: a title found more often, such as "Editorial", is refused, since a work
   left out could be the one). A work is accepted only if it has exactly the same
   folded title, the same first author's surname and a year at most one apart (the
   author or the year is not compared when the record lacks it, but it needs one of
   them). A surname still matches when a source drops its particles or first surname
   (`van der Berg, A.` and `A. van der Berg`; `García López, M.` and `María García
   López`) or writes it with or without a hyphen (`Heydari-nasab`, `Heydarinasab`).
   Several such works make the match ambiguous: the record fails with the candidates
   named, never a guess. A work with the same title but another first author or year
   is refused and named too.

A text found through an id looked up this way keeps how it was found (`found_by` in
`review.json`, e.g. `OpenAlex title lookup: W2625729250 (same title, year 2015, first
author roberts)`), so the match can be audited; a failure after the lookup names it in
its reason.

- The link and SHA-256 of what was downloaded are kept with the review; `retry=True` seeks
  failed records again.
- Six records are sought at the same time, while each host keeps its own rate: one
  request every 3 s to arXiv, 10 a second to OpenAlex, 5 a second to Europe PMC, one
  every 1.1 s to Semantic Scholar, one every 1.3 s to ClinicalTrials.gov and one a second
  to any other host (publishers, repositories). A host that is slow or down costs a record seconds, not minutes: 10 s to
  connect, 20 s for each read, and one retry of an API request (searches keep 60 s and
  three retries). A server's Retry-After pauses every worker asking that host, not
  only the request that got it. The review is saved after each record, by one writer,
  with outcomes in screening order whatever order they finish in; an interrupted run
  resumes with the records not saved yet. `retrieve_full_texts` and `screening_status`
  show the counts as they grow.
- A ClinicalTrials.gov record has no article: its whole registry record (API v2) is its
  text, kept as a registry text rather than an article: titles, conditions, summary,
  design, arms and interventions, enrolment, eligibility, outcomes and, when posted, the
  results (participant flow, baseline characteristics, outcome values). PRISMA 2020
  counts registry records as reports, so it counts as retrieved. Registry records sought
  before this existed failed; `retry=True` seeks them again.
- Records without a full text are reported as "not retrieved" in the PRISMA flow diagram.
  `missing_full_texts` lists them, as does `missing_full_texts.csv` in the output folder
  (STATUS.md says how many): record id, title, first author, year, journal, DOI and its
  doi.org link, PMID, why the retrieval failed, whether there is an abstract, and the
  verdict given on the abstract, if any. That is the list to request from a library or
  the authors.
- A PDF obtained another way is added with `add_full_text`, or a folder of them (a
  reference manager's export) with `add_full_text_folder`, matched only by a DOI the PDF
  states in its metadata or on its first page. A text already screened on is never
  replaced.

#### Judging on the abstract when a full text cannot be obtained

Off by default. When some full texts cannot be obtained, `run_abstract_pass` (first,
second, then resolver, with the full-text criteria) judges those records on their title
and abstract, quoting the abstract, alongside the records that have a text. Only records
whose retrieval was attempted and failed, and that have an abstract, are judged this way.
The model is told to include a record only when its abstract shows that it meets every
criterion, and otherwise to exclude it with "Not enough information in the abstract".

- Each such decision is marked as made on the abstract (`basis="abstract"` in the review
  file) and never counts as a full-text decision: PRISMA reports these records apart
  ("assessed on abstract only, full text not obtained", with how many were included),
  their exclusion reasons are left out of the full-text ones, and each pass says how many
  of its decisions rest on an abstract. `included_full_text.csv` has a `basis` column.
- Records included on their abstract are never charted: data charting needs a full text.
- When the full text is added later (`add_full_text`, `add_full_text_folder`, or a
  retrieval that succeeds on `retry=True`), the decisions made on the abstract move to the
  screening history and the record is judged again on its text.
- Cohen's kappa at full text covers both kinds of decisions.

### Screening done in another tool

`import_included` takes a stage screened in Rayyan, Covidence or Zotero: give it that
tool's export of the records it included (RIS, BibTeX, MEDLINE, Web of Science or Scopus
CSV). Every record of the file must be in the review, matched by its key from
`export_records`, its DOI, its PMID or its title; otherwise the import is refused and the
unknown titles are listed. The stage's other records count as excluded. Exclusion reasons
and agreement are not known for that stage, and the PRISMA report says so. Full texts,
full-text screening and data charting then work as usual.

### Data charting

The models keep no memory between sessions, so what they read in the included studies is
written down as a charting table, which the synthesis then works from.

- `set_extraction_form` fixes the protocol's charting form before any study is read: each
  field has a name, a definition and, for categories, the allowed values.
- `run_extraction` with `role="extractor"` (default `sonnet`) fills in the form for each
  study included on full text, one study per fresh `claude -p` session. Every reported
  value must quote the article, checked as in full-text screening; a field the text does
  not report stays empty rather than guessed. `limit=5` charts a pilot of five studies;
  changing the form after that needs `replace=true`, which discards the old charting.
- `role="verifier"` (default `opus`) checks each charting against the same text and
  confirms or corrects every field. There is no automatic arbiter: a correction replaces
  the extractor's value and is flagged for a human to review.
- `export_extraction` writes the table as CSV: per study and field, the value, its quote
  and whether it was verified, corrected (with the verifier's note) or not checked yet.

## How each source is searched

| Source | How the protocol is searched |
|---|---|
| PubMed | The generated string, split by publication date beyond NCBI's 9,999-record limit. When PubMed cannot use part of a query (a MeSH heading it does not know, an ignored word), it searches without it and says nothing in the results: litpilot reports each such part as a warning of the search. |
| Europe PMC | A truncated phrase such as `spontaneous thought*` cannot be searched as such: Europe PMC is asked for all the words, then a record is kept only if its title or abstract has them in that order, with any ending where `*` is. A note gives both counts. |
| OpenAlex | Title, abstract and keywords, exact words. Without a free API key, searches stop at 100 results. |
| Semantic Scholar | Bulk search; without a key, requests share a pool with every user and are often refused at busy times. |
| arXiv | Matches word stems and cannot truncate reliably, so its notes ask you to add full word forms. |
| ClinicalTrials.gov | Registered trials, reported as a register (PRISMA-S item 3). |
| Author search | Every work of given ORCIDs or OpenAlex author ids, with the protocol's year and language limits; deduplicated and screened with the rest, reported in PRISMA-S. |
| Citation searching | OpenAlex references and citing works of the seeds: the review's included records, DOIs/PMIDs, or an export of the included studies. `chase_next_round` seeds only included studies never chased before; `drop_last_citation_round` removes a round nobody has screened yet. Each round's convergence (how many of the included studies it reached were already known) and the verdict of the stopping rule (`set_stopping_rule`: fewer than *K* new included studies ends chasing, at most *M* rounds) are in `screening_status`, STATUS.md and the PRISMA report; the verdict never blocks a round. |

## Web interface

```bash
uv sync
uv run python -m litpilot   # http://127.0.0.1:8000
```

It covers the search phase (protocol editor, search, import, deduplication, export) and
keeps reviews in memory only.

### Settings and API keys

Read from the environment or from a `.env` file in the litpilot folder (copy
`.env.example`; `.env` is never committed):

| Variable | Effect |
|---|---|
| `OPENALEX_API_KEY` | Free key from [openalex.org](https://openalex.org/settings/api). Without it, OpenAlex searches stop at 100 results. |
| `SEMANTIC_SCHOLAR_API_KEY` | Free key from [semanticscholar.org](https://www.semanticscholar.org/product/api). Without it, requests are often refused at busy times. |
| `NCBI_API_KEY` | Raises the PubMed and MeSH rate limit from 3 to 10 requests per second. |
| `NCBI_EMAIL` | Contact address NCBI may use if your requests cause problems. Not sent unless set. |
| `LITPILOT_REVIEWS_DIR` | MCP server only: the folder reviews are saved in (absolute path). |

Each person uses their own free keys; nobody needs yours.

- **On your own computer**, put your key in `.env`. It stays on your machine.
- **In the web interface**, each user can paste their keys in the review page. They are
  kept in their browser only, sent with each search and never stored or logged on the
  server; when given, they replace the server's keys.
- **If you host the web interface for other people**, do not set these keys on the
  server: every user without their own key would otherwise spend your quota.

## Python API

```python
from litpilot.domain.protocol import Concept, Framework, Limits, Protocol
from litpilot.domain.query import Database, build_search

protocol = Protocol(
    title="Exercise for type 2 diabetes",
    framework=Framework.PICO,
    concepts=(
        Concept(
            "Population",
            "type 2 diabetes",
            ("type 2 diabetes", "T2DM"),
            mesh=("Diabetes Mellitus, Type 2",),
        ),
        Concept("Intervention", "exercise", ("exercise", "physical activit*"), mesh=("Exercise",)),
    ),
    limits=Limits(year_from=2010, year_to=2024, languages=("english",)),
)

print(build_search(protocol, Database.PUBMED).query)
```

| Database | Generated string |
|---|---|
| PubMed | `("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab]) AND ("Exercise"[Mesh] OR exercise[tiab] OR "physical activit*"[tiab]) AND 2010:2024[dp] AND english[la]` |
| Scopus | `TITLE-ABS-KEY("type 2 diabetes" OR T2DM) AND TITLE-ABS-KEY(exercise OR "physical activit*") AND PUBYEAR > 2009 AND PUBYEAR < 2025 AND LANGUAGE(english)` |
| Web of Science | `TS=("type 2 diabetes" OR T2DM) AND TS=(exercise OR "physical activit*") AND PY=(2010-2024) AND LA=(English)` |
| Cochrane | `([mh "Diabetes Mellitus, Type 2"] OR ("type 2 diabetes" OR T2DM):ti,ab,kw) AND ([mh "Exercise"] OR (exercise OR physical NEXT activit*):ti,ab,kw)` |

When a database cannot express part of the protocol (MeSH headings in Scopus, year limits
in the Cochrane or IEEE Xplore query), the part is left out and a note says what to apply
by hand. IEEE Xplore accepts at most 10 wildcards per search; each truncated term counts
three times (title, abstract, index terms), and a note warns when a string goes over.

## Roadmap

| Step | Status |
|---|---|
| Protocol, MeSH suggestions, search strings for six databases | Done; PubMed strings checked against PubMed, licensed databases pending ([protocol](benchmarks/search_strings/README.md)) |
| Direct search of six sources, author search, iterative citation searching | Done |
| Imports (RIS, BibTeX, MEDLINE, WoS, Scopus CSV, litpilot's own RIS/CSV) | Done; checks against real exports pending ([what is needed](tests/fixtures/REAL_EXPORTS.md)) |
| Deduplication with merge log, versions of one work linked | Done |
| Screening: two passes, resolver, automated passes, human audit, imports from other tools | Done |
| Full texts: open access, registry records, added PDFs, list of PDFs to obtain, optional judging on the abstract | Done |
| Data charting (extractor and verifier, quoted values) | Done; not yet run on a real review |
| PRISMA-S report, PRISMA 2020 flow diagram, exports, output folder with manifest | Done |
| MCP server, reviews saved on disk | Done |
| Web interface | In-memory MVP, search phase only |
| Recall benchmark against Cochrane reviews | Done; rerun after each search change |
| Accounts, several users on one review | Planned |

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run pre-commit install
uv run pytest
```

Every change goes through a pull request whose CI runs ruff, pyright in strict mode, the
architecture contracts (import-linter), a check for tests that cannot fail, the tests, a
dependency audit, a secret scan and mutation testing. Contributor
conventions (architecture, testing and commit rules) are in [CLAUDE.md](CLAUDE.md).

## License

Proprietary, all rights reserved: the source is public for reference only and may not be
used, copied or modified without written permission. See [LICENSE](LICENSE). Versions up
to commit 2851922 were published under the MIT License.
