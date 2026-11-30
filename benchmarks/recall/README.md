# Recall benchmark

**Question:** starting from a review question, how many of the studies that a published
Cochrane review finally included does sysrev-search retrieve, and how many records does
the reviewer have to screen to get them?

## Method

1. **Gold standard** (`gold.json`): 18 Cochrane intervention reviews from the CLEF eHealth
   2019 Technology Assisted Reviews collection, with the PubMed IDs of the studies each
   review finally included (content-level relevance judgements), 510 studies in total.
   Two reviews of the collection have no included study with a PubMed ID and are absent.
2. **Protocols** (`protocols.json`): one per review, written **from the review title
   only**, before any search was run and without looking at the Cochrane search strategy
   or the included studies: two or three concepts, a few synonyms and MeSH headings, no
   date, language or study-design limit. This imitates a researcher writing a first
   search quickly; an information specialist would do better.
3. **Search:** each protocol runs through the same code as the web interface (PubMed,
   Europe PMC and OpenAlex). Recall is measured per source and for all sources together,
   counting a study as retrieved when deduplication matches it to a retrieved record
   (DOI, PMID or near-identical title). "To screen" is the number of unique records after
   deduplication.
4. **Citation searching:** the included studies found by the search are used as seeds
   (simulating perfect screening), their references and citing works are retrieved from
   OpenAlex, and recall is measured again.

Run it with `uv run python tools/recall_benchmark.py` (`--count-only` for hit counts,
`--budget` for the remaining OpenAlex budget). Results are written to `results/`, one
review at a time, so an interrupted run resumes where it stopped.

## Limitations

- The gold standard only contains included studies indexed in PubMed: studies that
  Cochrane found only in Embase, CENTRAL, trial registers or by hand are not counted.
  Recall is therefore measured on the PubMed-indexed part of each review.
- Results depend on the protocols. They were written once, quickly, by the tool's
  developer, and not tuned afterwards.
- Reviews whose protocol returned more than 30,000 OpenAlex records (CD009069, CD010038)
  were not run: no reviewer would screen that volume without narrowing the search first.
- The protocols use no study-design filter, unlike most Cochrane strategies, so they
  retrieve more records to screen.

## Data source and licence

`gold.json` is derived from the CLEF eHealth Technology Assisted Reviews collection,
<https://github.com/CLEF-TAR/tar>, used under the MIT License:

> Copyright (c) 2017 Leif Azzopardi
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify,
> merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following
> conditions:
>
> The above copyright notice and this permission notice shall be included in all copies
> or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
> PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
> CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
> OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
