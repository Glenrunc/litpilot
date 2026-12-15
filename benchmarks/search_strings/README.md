# Search string validation

**Question:** does each database accept the search string litpilot writes for it, and
does it search what the protocol says? A string can fail in two ways: the database
refuses it (syntax error), or it accepts it but ignores or misreads part of it (a MeSH
heading that does not exist, a truncation it does not support, a field tag it reads
differently). The second kind is silent, so a hit count alone does not reveal it.

## Test protocols

The 18 protocols of the recall benchmark (`benchmarks/recall/protocols.json`). They
cover truncated words and phrases (`corticosteroid*`, `inhaled corticosteroid*`),
hyphenated terms, MeSH headings, several concepts and synonyms. Optionally, add one
protocol with year and language limits and Emtree headings, since the benchmark
protocols have none.

For each protocol, `create_review` (MCP) or the review page (web interface) gives the
strings for PubMed, Embase, Scopus, Web of Science, Cochrane and IEEE Xplore.

## PubMed: automatic

```bash
uv run python tools/check_search_strings.py
```

It sends each PubMed string to E-utilities `esearch` (no record downloaded) and writes
`results/<date>-pubmed.md`: the hit count, and every error or warning PubMed returned
(for example `quotedphrasesnotfound` for a MeSH heading PubMed does not know, which it
then leaves out of the search).

## Licensed databases: by hand

For each database and protocol, paste the string as litpilot wrote it, without editing,
into the platform's advanced search, run it, and record:

| Field | What to write |
|---|---|
| Date | the day it was run |
| Platform | e.g. embase.com, Ovid, Scopus, Web of Science Core Collection, Cochrane Library, IEEE Xplore |
| Accepted | yes, or the exact error message |
| Hits | the count shown |
| Changed by the platform | anything the platform rewrote, flagged or ignored: a field tag it did not know, a MeSH/Emtree heading it mapped to another, a truncation it refused, a warning |
| Notes from litpilot | the notes litpilot gave with the string (what it left out or adapted), and whether they were right |

Then copy the results into a dated file, `results/<date>-<database>.md`, using this
table:

| Review | Database | Platform | Date | Accepted | Hits | Changed by the platform | litpilot notes right? |
|---|---|---|---|---|---:|---|---|
| CD000996 | Embase | embase.com | | | | | |

Do the 18 protocols in at least PubMed (automatic), Embase, Scopus and Web of Science;
Cochrane and IEEE Xplore on a few protocols are enough to check the syntax.

## What counts as a failure

- The platform refuses the string: a bug in litpilot's syntax for that database.
- The platform accepts it but ignores or rewrites a part: a bug if litpilot gave no note
  about it; a protocol error if the protocol itself is wrong (a MeSH heading that does
  not exist), which litpilot should still detect and report.
- A hit count far from what the same concepts give in PubMed, without a note
  explaining why: to investigate.

## Results so far

- [`results/2026-12-15-pubmed.md`](results/2026-12-15-pubmed.md): all 18 PubMed strings
  accepted, but 2 contain a MeSH heading PubMed does not recognise and silently leaves
  out of the search: `"Protective Gloves"[Mesh]` (CD004414) and
  `"Pain, Postoperative"[Mesh]` (CD009642). These are protocol errors, not syntax errors,
  but litpilot does not report them yet: its PubMed search ignores the warnings PubMed
  returns.
- Licensed databases: not run yet.
