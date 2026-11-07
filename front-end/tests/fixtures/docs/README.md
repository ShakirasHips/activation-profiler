Documents the regression tests (unit/docs-regression.test.mjs) make into every kind of file and check.

- `halcyon-review.md`: the user's Halcyon Q3 operations review (a fictional company), written in the layout schema by hand.
- `ledgerly-report.md`: a report using every block.
- `models/`: real replies, as written, of the 0.8B with the documents package (`pkg-`) and the 4B alone (`4b-`) to
  held-out requests (2026-11-07), quirks and all: the reader must keep forgiving them.
- `plain/`: Markdown without the schema (the path every other reply takes).
- `records/records.jsonl`: two DocLayNet v1.2 pages (CDLA-Permissive-1.0) and two Crello designs (CDLA-Permissive-2.0),
  as scripts/doc_data.mjs keeps them, for the converters of scripts/doc_schema.mjs.
- `teacher-raw.jsonl`: the teacher's documents as written, with the faults Claude's review found, for
  scripts/docschema_data.mjs's `tidy` and `judgeDoc`.

Snapshots of what each makes are in `../../__docsnap__/`; `UPDATE_DOCSNAP=1 npm run unit` writes them again after an
intended change (look at the diff before committing it).
