# Decisions

Decisions taken with Josh, or after the specification was written. Design decisions
taken while writing the specification are in its decision table
(`docs/design/spec.md`). Outcomes: **adopted**, **changed** (cite the commit or issue),
**deferred**, **revisit**, **proposed** (awaiting Josh; work proceeds on it).

| # | Date | Topic | Decision | Reason | Alternatives | Outcome |
|---|---|---|---|---|---|---|
| 1 | 2026-12-05 | Process | Adopt the process of telescopic as of 2026-12 (issue, branch, draft PR, gate, `/simplify` then `/code-review` sized by diff, merge commit; GitHub as the record; `notes/` for decisions, questions, experiments) | it is Josh's most recent standard, and telescopic is the closest analogue (a pure-Python statistics package); see `research_notes/process_*.md` | GSPICE's earlier variant (planning only in issues, no `notes/`); a single long branch without PRs (dropped by telescopic, DECISIONS #58 there) | proposed |
| 2 | 2026-12-05 | Process | Work follows phases (`docs/design/roadmap.md`): 0 scoping and inventory, 1 specification, 2 foundations, 3 core rebuild, 4 diagnostics and plots, 5 documentation and identity, 6 release; a research track runs beside 3 to 6 | the order "correctness, then API quality, then performance" needs a written requirement before code, as in GSPICE and telescopic | rebuild module by module without a spec | proposed |
| 3 | 2026-12-05 | Priorities | Correctness, then API quality, then performance; validity of coverage is the first test of correctness | the package's only reason to exist is its guarantee | — | proposed |
| 4 | 2026-12-05 | Records | Agent-briefs and research notes copied from telescopic and adapted; the six repositories' process reports kept in `research_notes/` as the evidence for #1 | one home for the evidence behind the process | re-derive per session | adopted |
