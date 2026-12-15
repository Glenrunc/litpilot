# Recall benchmark

**Question:** starting from a review question, how many of the studies that a published
Cochrane review finally included does litpilot retrieve, and how many records does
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

## Results (15 December 2026)

Full table: [`results/2026-12-15.md`](results/2026-12-15.md) (raw data in the `.json`).
16 reviews, 496 included studies with a PubMed record, the same 16 as on 1 December
(CD009069 and CD010038, over 30,000 OpenAlex records each, are still left out). Europe
PMC failed with a transient HTTP 503 on CD012069; its other sources were measured.

| | Recall, all included studies | Mean recall per review | Records to screen |
|---|---:|---:|---:|
| PubMed only | 95% (470/496) | 95% | 59,547 |
| PubMed + Europe PMC + OpenAlex | 95% (471/496) | 95% | 118,444 |
| + citation searching | 97% (483/496) | 98% | + 22,841 |

What this shows:

- **A quick protocol written from the title finds about 95% of the studies Cochrane
  included.** 12 of 16 reviews reach at least 95%, 9 reach 100%.
- **The one clear failure is the protocol, not the code:** for blue-light filtering
  intraocular lenses (CD011977, 70%), the studies still missed never mention blue light
  in their title or abstract. They compare intraocular lens models, and are included
  because one arm used a blue-light filtering lens, named only by product: AcrySof
  Natural (SN60AT) or AcrySof IQ (SN60WF). Only a searcher who knows these product names
  finds them, a case for domain synonym help and for an expert check of the protocol.
- **PubMed does better than Europe PMC and OpenAlex** where MeSH headings catch studies
  the free text misses (CD011768: 100% versus 80% and 84%). On this gold standard, which
  only contains PubMed-indexed studies, the two extra sources add one study; their value
  for studies outside PubMed is not measured here.
- **Volume is the cost.** The Cochrane experts' MEDLINE strategies returned 28,730
  candidate records for these reviews (and found 100% of the gold standard, by
  construction). The quick PubMed protocols return 59,547 (2.1 times more) for 95%
  recall; adding Europe PMC and OpenAlex brings 118,444 unique records (4.1 times).
  The protocols use no study-design filter.
- **Citation searching adds 2 points of recall (12 studies) for 22,841 more records**,
  about 1,900 records per study found. It needs prioritisation (for example ranking
  records cited by several included studies first) before it is worth the screening.

### Compared with 1 December

[`results/2026-12-01.md`](results/2026-12-01.md) was measured before two changes:
Europe PMC now searches a truncated phrase wide and keeps only the records whose title or
abstract has the phrase as written, and a DOI given as a resolver prefix alone no longer
stops an OpenAlex search.

- **6,533 fewer records to screen** (118,444 instead of 124,977), mostly from Europe PMC,
  which returns 38,542 records instead of 44,048.
- **Recall is unchanged overall (471 instead of 472 studies, search only; 483 with
  citations) but lower on two reviews:** CD007867 89% to 78% and CD010753 95% to 90%
  (and 100% to 95% with citations).
  - Europe PMC loses a study on CD006468, CD007867 and CD010753, presumably studies that
    do not write a truncated phrase of the protocol ("trophic feed*", "sleep disorder*")
    as written: the expected cost of the phrase check.
  - OpenAlex loses a study on CD007867 and CD010753 and finds more on CD004414,
    CD011768 and CD012069. The lost records were updated by OpenAlex on 11 and
    13 December, and the code of 1 December and the current code turn the same OpenAlex
    results into the same records (checked on CD007867). So the OpenAlex changes come
    from its data, not from litpilot; this is inferred, since the records as they were
    on 1 December are not available.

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
