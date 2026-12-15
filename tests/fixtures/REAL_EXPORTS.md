# Real exports needed to replace the hand-written fixtures

Four fixtures in this folder are hand-written imitations of database exports. An
importer tested only against them may break on the real files (field order, encoding,
line endings, quoting, empty columns). Replace each with a trimmed real export.

## What to download

Use one search that every database can run, so the same paper appears in several
files: for example `"type 2 diabetes" AND "high-intensity interval training"`, limited to
2020-2023. Keep 3 to 5 records per file, including if possible one with no abstract, one
with several authors with accents, and one without a DOI.

| Replaces | Database (platform) | Export format and options |
|---|---|---|
| `embase_2records.ris` | Embase (embase.com, Elsevier) | Export > RIS format (Mendeley, EndNote). Fields: "Full record" (title, authors, source, abstract, index terms, DOI). Not the Ovid export, which is a different format. |
| `scopus_3records.csv` | Scopus | Export > CSV. Select "Citation information", "Bibliographical information" and "Abstract & keywords" (all fields of these three groups). |
| `wos_2records.txt` | Web of Science Core Collection | Export > Tab delimited file. Record content: "Full record" (not "Full record and cited references"). |
| `acm_dblp_3records.bib` | ACM Digital Library, and dblp | ACM: select records > Export citations > BibTeX. dblp: a record's "export record" menu > BibTeX. Put both in the file; they differ in style. |

Optional, for formats with no fixture yet:
- Embase via Ovid: Export > RIS, "Complete reference". Ovid's RIS differs from embase.com's.
- Cochrane Library (CENTRAL): Export selected citations > RIS, "Citation and abstract".
- IEEE Xplore: Export > Citations > RIS, "Citation and abstract".

## How to trim and anonymise

1. Keep the file's first lines (the header row for CSV and tab-delimited files) and
   whole records only: never cut inside a record.
2. Do not re-save the file in a spreadsheet or an editor that changes the encoding or
   line endings: trim it with a plain-text editor and check with `file <name>` that the
   encoding (UTF-8, or UTF-8 with BOM) and line endings (CRLF or LF) are unchanged.
3. The records are published articles: their authors and abstracts are public and may
   stay. Remove what identifies you or your institution, if the export added it
   (account name, institution name in a header, a search history block, an export
   date line), and record what you removed in `tests/fixtures/README.md`.
4. Nothing else is edited: the point is to keep the database's exact quirks.

Then give me the files: I will update the tests to the real records, document their
origin in `tests/fixtures/README.md`, and report any importer bug the real files reveal.
