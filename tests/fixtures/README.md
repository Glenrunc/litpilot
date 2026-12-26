# Test fixtures

| File | Origin |
|---|---|
| `pubmed_2records.nbib` | Real PubMed MEDLINE export (efetch, PMIDs 31978945 and 32109013), trimmed: AD, CIN, PHST, IR, FIR and MH lines removed. |
| `api/pubmed_esearch_warnings.json` | Real PubMed ESearch reply (15 December 2026) for `("Protective Gloves"[Mesh] OR glove*[tiab]) AND dermatitis[tiab]`: PubMed does not know the heading and returns it as a warning. The opaque `webenv` value was replaced by `MCID_test_webenv`. |
| `crossref_1record.ris` | Real RIS from doi.org content negotiation for 10.1056/NEJMoa2001017. |
| `embase_2records.ris` | Hand-written in Embase RIS style (T1/A1/Y1/N2/JF tags). Not a real export. |
| `scopus_3records.csv` | Hand-written in Scopus CSV style. Not a real export; EIDs are made up. |
| `api/clinicaltrials_page1.json`, `api/clinicaltrials_page2.json` | Real ClinicalTrials.gov API v2 pages (2 studies each). The opaque `nextPageToken` values were replaced by `token-page-2` and `token-page-3`, because the secret scanner flags them as API keys. |
| `api/clinicaltrials_study_NCT00886483.json` | Real ClinicalTrials.gov API v2 record of one study with posted results (`GET /api/v2/studies/NCT00886483`, 26 December 2026), the format `registry_text` reads. The results point of contact's email and phone were replaced by `contact@example.org` and `000-000-0000`. |
| `api/europepmc_fulltext_PMC11861986.xml` | Real Europe PMC full text (`GET /PMC11861986/fullTextXML`, 26 December 2026; CC BY 4.0): a congress abstract, the record that failed with "no DOI or OpenAlex id" although its PMCID was known. |
| `api/semanticscholar_paper_doi_pmc_pdf.json`, `api/semanticscholar_paper_mag_only.json`, `api/semanticscholar_paper_no_ids.json` | Real Semantic Scholar replies (`GET /graph/v1/paper/<id>?fields=externalIds,openAccessPdf`, 26 December 2026), unchanged: a paper with a DOI, PMID, PMCID and open-access PDF (asked by DOI 10.3389/fnagi.2017.00052), one with a MAG id only, one with no id. |
| `api/openalex_title_one_match.json`, `api/openalex_title_ambiguous.json`, `api/openalex_title_other_first_author.json` | Real OpenAlex title searches (`GET /works?filter=title.search:<folded title>,publication_year:<y-1>-<y+1>`, `select`, `per_page=25`, `sort=relevance_score:desc`, 26 December 2026), trimmed to `meta.count` and each work's id, DOI, title, year, ids and author names: one match, two works by the same first author with the same title a year apart, and the same title by another first author. |
| `crossref_acm_1record.bib` | Real BibTeX from doi.org content negotiation (Crossref) for the ACM paper 10.1145/3442188.3445922. |
| `datacite_arxiv_1record.bib` | Real BibTeX from doi.org content negotiation (DataCite) for arXiv 2307.06464. |
| `acm_dblp_3records.bib` | Hand-written in ACM Digital Library and dblp BibTeX styles, with LaTeX accents, an `@string` macro, a comment and a preamble. Not real exports; the DOI 10.1145/0000001.0000002 is made up. |
| `wos_2records.txt` | Hand-written in Web of Science tab-delimited style. Not a real export; UTs are made up. |

The hand-written files must be replaced by, or checked against, real exports before
the importers are relied on.

Which real exports to download, and how to trim them: [REAL_EXPORTS.md](REAL_EXPORTS.md).
