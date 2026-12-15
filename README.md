# litpilot

**Exhaustive, reproducible literature reviews, from the search to data charting.**

The search phase of a systematic review usually takes one to two weeks: translating the
question into each database's syntax, running the searches, merging the exports,
removing duplicates, chasing citations and documenting everything for PRISMA.
litpilot automates that phase and keeps a complete audit trail. Through its MCP
server, Claude can also screen the records, retrieve the open-access full texts and chart
the included studies, each step logged for the methods section.

Each step is separate, so a review uses only what it needs:

| Use | Steps | Then |
|---|---|---|
| Search only (rapid review, or screening in another tool) | search, import, deduplicate, export | screen in Rayyan, Covidence or Zotero |
| Screened elsewhere, the rest here | `import_included` with the other tool's export of the included records | full texts, data charting, PRISMA report |
| Whole review here | every step | charting table (CSV) for the synthesis |

> **Status: early development.** The local web interface covers the search phase only,
> and keeps reviews in memory; the MCP server covers every step and saves reviews on your
> computer. The generated strings have not yet been validated by running them in every
> live database: do not use them for a published review without checking them first.

## How it works

1. **Describe the question once**: PICO, PCC or SPIDER concepts with free-text synonyms
   and MeSH / Emtree headings, year range and languages. The protocol is saved as JSON,
   which makes the search reproducible. For each concept, the tool suggests MeSH headings
   and their official synonyms from the NLM's MeSH database; nothing is added until you
   click it.
2. **Get a search string for each database**, in that database's exact syntax.
   Licensed databases (Embase, Scopus, Web of Science, Cochrane, IEEE Xplore) cannot be
   queried on your behalf: you paste the string, run it and export the results.
3. **Search open sources directly**: OpenAlex, PubMed, Europe PMC, Semantic Scholar, arXiv
   (preprints in physics, computer science, quantitative biology and related fields) and
   the ClinicalTrials.gov trial registry (unpublished trials, PRISMA-S item 3).
   PubMed searches beyond NCBI's 9,999-record limit are split by publication date.
   When PubMed cannot use part of a query (a MeSH heading it does not know, an ignored
   word), it searches without it and says nothing in the results; litpilot reports each
   such part as a warning of the search.
   Europe PMC cannot search a truncated phrase such as `spontaneous thought*`: it is asked
   for all the words, then each record is kept only if its title or abstract has the words
   in that order, with any ending where `*` is; a note gives both counts.
   An author search (`search_authors`, ORCIDs or OpenAlex author ids) adds every work of
   given authors, such as a consortium's output, as one more source, deduplicated and
   screened with the rest and reported in PRISMA-S.
   arXiv matches word stems and cannot truncate reliably, so its notes ask you to add
   full word forms.
4. **Import the exports**: RIS, BibTeX (ACM Digital Library, dblp), PubMed MEDLINE, Web of
   Science tab-delimited, Scopus CSV.
5. **Remove duplicates** across all sources, with a log of every merge.
6. **Chase citations** backwards and forwards from the included studies (OpenAlex), keeping
   only records not already in the review. The seeds can be the review's own included
   records (`from_stage`), DOIs/PMIDs, or an export of the included studies, litpilot's
   own RIS or CSV included. Chasing can be iterative: each call is a round, earlier rounds
   and their decisions are kept, `chase_next_round` seeds a round only with included studies
   never chased before, `drop_last_citation_round` removes a round nobody has screened
   yet, and the PRISMA-S report gives each round's figures.
7. **Report and export**: a PRISMA-S search log, the identification part of the
   PRISMA 2020 flow diagram, and RIS / CSV files for your screening tool.

## Roadmap

| Step | Status |
|---|---|
| Review protocol (PICO / PCC / SPIDER, limits, JSON) | Done |
| MeSH heading and synonym suggestions (NLM) | Done |
| Search strings: PubMed, Embase, Scopus, Web of Science, Cochrane, IEEE Xplore | Done; PubMed checked against PubMed, licensed databases pending ([protocol](benchmarks/search_strings/README.md)) |
| Import of database exports (RIS, BibTeX, PubMed MEDLINE, WoS, Scopus CSV, litpilot's own RIS/CSV) | Done, real-export validation pending |
| Deduplication with merge log | Done |
| Versions of one work (preprint, paper, deposits) linked and counted once | Done |
| Direct search of OpenAlex, PubMed, Europe PMC | Done |
| Direct search of Semantic Scholar and arXiv | Done |
| Search of the ClinicalTrials.gov trial registry | Done |
| Author search (ORCID or OpenAlex id), e.g. a consortium's output | Done, live validation with a key pending |
| Citation searching (backward and forward, via OpenAlex), iterative rounds | Done |
| RIS / CSV export for screening tools | Done |
| PRISMA-S search report (16 items) and PRISMA 2020 flow diagram | Done |
| Web interface (protocol editor, search, import, deduplication, export) | Done, in-memory MVP, search phase only |
| MCP server for Claude Code and Claude Desktop, reviews saved on disk | Done |
| Automated screening (two passes, resolver, full text with checked quotes) | Done |
| Human audit of the screening, in rounds of records not yet audited | Done |
| Full texts: open access (OpenAlex, arXiv, repositories, Europe PMC), PDFs added one by one or by folder | Done |
| Data charting of included studies (extractor and verifier, quoted values, CSV) | Done, not yet run on a real review |
| Output folder kept up to date with the review's files and status | Done |
| Recall benchmark against Cochrane reviews | Done; rerun after each search change |
| Accounts, several users on one review | Planned |

## Run the web interface

```bash
uv sync
uv run python -m litpilot   # http://127.0.0.1:8000
```

Optional settings, read from the environment or from a `.env` file in the project
directory (copy `.env.example`; `.env` is never committed):

| Variable | Effect |
|---|---|
| `OPENALEX_API_KEY` | Free key from [openalex.org](https://openalex.org/settings/api). Without it, OpenAlex searches stop at 100 results. |
| `SEMANTIC_SCHOLAR_API_KEY` | Free key from [semanticscholar.org](https://www.semanticscholar.org/product/api). Without it, requests share a pool with every user without a key and are often refused at busy times. |
| `NCBI_API_KEY` | Raises the PubMed and MeSH rate limit from 3 to 10 requests per second. |
| `NCBI_EMAIL` | Contact address NCBI may use if your requests cause problems. Not sent unless set. |

### API keys are personal

Each person uses their own free OpenAlex and Semantic Scholar keys; nobody needs yours.

- **On your own computer**, put your key in `.env`. It stays on your machine.
- **In the web interface**, each user can paste their keys in the review page. They are
  kept in their browser only, sent with each search and never stored or logged on the
  server. When given, they replace the server's `OPENALEX_API_KEY` and
  `SEMANTIC_SCHOLAR_API_KEY`.
- **If you host the web interface for other people**, do not set these keys (or
  `NCBI_API_KEY`) on the server: every user without their own key would otherwise use
  yours and spend its quota.

## Use it from Claude Code or Claude Desktop (MCP)

The `litpilot-mcp` command is an MCP server exposing every step of a review as tools:
`list_reviews`, `suggest_terms`, `create_review`, `search_sources`, `search_status`, `search_authors`,
`import_export`, `deduplicate`, `export_records`, `chase_citations`, `chase_next_round`, `drop_last_citation_round`, `screening_batch`,
`record_screening`, `screening_status`, `screening_audit`, `run_screening_pass`,
`retrieve_full_texts`, `add_full_text`, `add_full_text_folder`, `import_included`, `set_extraction_form`, `run_extraction`, `extraction_status`,
`export_extraction`, `set_output_folder`, `refresh_output_folder`, `prisma_report` and `check_known_studies`. Reviews are saved under `$XDG_DATA_HOME/litpilot/reviews`
(default `~/.local/share/litpilot/reviews`, or the folder `LITPILOT_REVIEWS_DIR` names), one folder per review with its
`protocol.json`, so they survive restarts; `list_reviews` finds them again. Each saved
review carries a format version: a newer litpilot reads older reviews, and an older one
refuses a review saved by a newer version instead of misreading it. Searches run in the background: `search_sources` returns after at
most 2 minutes and `search_status` reports progress, so a slow source never blocks the
conversation. A failed source can be rerun alone; the other results are kept. Tools return summaries;
full record lists are written to the files you name (absolute paths). Exports are snapshots;
`set_output_folder` instead keeps a folder of your choice up to date: `STATUS.md` (the
review's figures), the search, citation and included records, the charting table and the
PRISMA report are rewritten under fixed names after every step that changes the review,
each atomically, with the full text of each study included on full text in `fulltext/`
(copyrighted: keep the folder out of any public repository). `MANIFEST.json` gives the
folder's format version, each CSV's columns and which file holds which study's text; the
version only changes when a file or column is removed, renamed or changes meaning.
litpilot removes the texts it no longer lists from `fulltext/` and touches nothing else
in the folder. The server runs on
each user's own computer with their own keys, read from the environment or the project's
`.env`, and never appear in request URLs or logs (OpenAlex gets its
key in a header; HTTP request logging is off because NCBI only accepts its key in the URL).

**Screening in two independent passes.** Claude (or a person) screens the records in two
blinded passes, `reviewer="first"` and `reviewer="second"`, ideally run in separate
subagents: `screening_batch` gives each pass only the records it has not decided and
never the other pass's decisions, and `record_screening` stores each include/exclude
decision with its reason. `screening_status` reports agreement and Cohen's kappa; a
`resolver` pass settles the disagreements, seeing both decisions. Versions of one work
that deduplication keeps apart (a preprint and its paper with two DOIs, several repository
deposits) are linked when their titles are identical once normalised and they share an
author name; `screening_status` counts studies by work and lists those links, and a work
whose versions got contradictory verdicts has no final verdict until the resolver settles
it once for all its versions. `screening_audit` draws
a reproducible random sample for a human check (`reviewer="human"`), whose agreement with
the final verdicts is reported too. Calling it again draws a new round of records audited
in no earlier round; earlier rounds are kept, and agreement is reported per round. The same steps run on full text (`stage="full_text"`)
for the records included on title and abstract, and `export_records` with
`which="included_full_text"` gives the included studies. Decisions are saved with the
review and follow their records through a new deduplication.

**Automated passes.** `run_screening_pass` runs a whole title/abstract pass in the
background: each batch of records goes to a fresh `claude -p` session with no tools, no
settings files, no memory and no saved session, run from an empty folder, so the passes
never see each other or the calling conversation. The reply must hold one valid decision
with a reason per record; records a reply leaves out are asked again, up to three times, and
anything else invalid stops the pass (running it again resumes). Both passes and the
resolver must use the same eligibility criteria; the method, model, prompt version and
criteria hash of each pass go into the PRISMA report. It uses your Claude Code login. By
default both passes use `sonnet`, since they judge every record, and the resolver `opus`,
since it only settles disagreements: this keeps usage down. Two runs of the same model are
consistent rather than truly independent judges, so the kappa is likely optimistic; for two
different judges give the second pass another model (`model=...`). A high kappa is still not
proof of validity: keep the human audit. The `api_equivalent_usd` of a run is what its calls
would cost at API prices; with a Claude subscription nothing is billed, the calls count
against your plan's usage limits.

**Full texts.** `retrieve_full_texts` seeks the open-access PDF of every record included on
title and abstract: OpenAlex gives the open-access links by DOI (or, for a record found
through OpenAlex without a DOI, by its OpenAlex id), and an arXiv DOI gives the arXiv PDF
(Unpaywall is not used: it needs an email address with every request). A link counts only
if it really returns a PDF, which is then read with pypdf. When no PDF can be read, Europe
PMC's open-access subset gives the article as JATS XML (title, abstract and body). The
link and SHA-256 of what was downloaded are kept with the review and the text is stored
next to it; `retry=True` seeks failed records again. Records without an
open-access PDF are reported as "not retrieved" in the PRISMA flow diagram rather than
judged on their abstract. A PDF obtained another way (library access, the authors) is
added with `add_full_text`, or a whole folder of them (a reference manager's export) with
`add_full_text_folder`, matched only by a DOI the PDF states in its metadata or on its first
page; its link is kept as `file:<name>`, and a text already screened on is never replaced. `run_screening_pass` with `stage="full_text"` then judges each
retrieved article alone from its full text, and every decision must quote at least 20
characters of the article: the quote is checked against the extracted text (ignoring case,
punctuation and PDF line breaks) and a quote that is not there stops the pass, so a
decision cannot rest on an invented passage.

**Screening done in another tool.** `import_included` takes a stage screened in Rayyan,
Covidence or Zotero: give it that tool's export of the records it included (RIS, BibTeX,
MEDLINE, Web of Science or Scopus CSV). Every record of the file must be in the review,
matched by its key from `export_records`, its DOI, its PMID or its title; otherwise the
import is refused and the unknown titles are listed. The stage's other records count as
excluded. Exclusion reasons and agreement between reviewers are not known for that
stage, and the PRISMA report says so rather than describing passes that did not run here.
Full texts, full-text screening and data charting then work as usual. A stage imported
this way takes no decisions made here, and the reverse.

**Data charting.** The models keep no memory between sessions, so what they read in the
included studies is written down as a charting table, which the synthesis then works from.
`set_extraction_form` fixes the protocol's charting form before any study is read: each
field has a name, a definition and, for categories, the allowed values (one or several).
`run_extraction` with `role="extractor"` (default `sonnet`) fills in the form for each
study included on full text, from its full text, one study per fresh `claude -p` session;
every reported value must quote the article, and the quote is checked against the text as
in full-text screening. A field the text does not report stays empty rather than guessed.
`limit=5` charts only the first five studies, for the pilot that tests the form; changing
the form after that needs `replace=true`, which discards the charting done with the old
one. `role="verifier"` (default `opus`) then checks each charting against the same text
and confirms or corrects every field, a correction being quoted like an extraction.
`export_extraction` writes the table as CSV: per study and field, the value, its quote and
whether it was verified, corrected (with the verifier's note) or not checked yet. There is
no automatic arbiter: a correction replaces the extractor's value and is flagged, so a
human can review the corrected fields. The form's hash, the prompt version and the models
are kept with each run.

**Claude Code:**

```bash
claude mcp add litpilot -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

To pass your key in the registration instead of `.env` (it is stored in your own Claude
Code settings):

```bash
claude mcp add -e OPENALEX_API_KEY=your-key litpilot -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

To keep a project's reviews inside the project, in a folder git ignores (add it to
the project's `.gitignore`), register the server for that project only, from its folder:

```bash
claude mcp add -s local litpilot -e LITPILOT_REVIEWS_DIR=/absolute/path/to/project/.litpilot -- uv --directory /absolute/path/to/litpilot run litpilot-mcp
```

**Claude Desktop:** add to `claude_desktop_config.json` (use the absolute path of `uv`
if Claude Desktop does not find it, e.g. from `which uv`):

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

Then ask Claude, for example: "Build a PICO search for exercise in adults with type 2
diabetes, search the open sources, deduplicate and export the records to
~/review/records.ris".

## Example (Python API)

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

When a database cannot express part of the protocol (MeSH headings in Scopus, year
limits in the Cochrane or IEEE Xplore query), the part is left out and a note tells you
what to apply by hand. IEEE Xplore accepts at most 10 wildcards per search; each
truncated term counts three times (title, abstract, index terms), and a note warns when a
string goes over the limit.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run pre-commit install
uv run pytest
```

Contributor conventions (architecture, testing and commit rules) are in
[CLAUDE.md](CLAUDE.md).

## License

Proprietary, all rights reserved: the source is public for reference only and may not be
used, copied or modified without written permission. See [LICENSE](LICENSE). Versions up
to commit 2851922 were published under the MIT License.
