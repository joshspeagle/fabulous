# Working notes

The shared memory of the project between Josh and the agents, written so that a new
session can continue where the last one stopped. Not part of the documentation site.
The live position of the work is on GitHub (the phase's tracking issue); these files
hold what must outlive a session and does not belong to one issue.

| File | What it holds | How it changes |
|---|---|---|
| `DECISIONS.md` | Decisions #1 to #93, taken with Josh or after the spec was written, with reason and alternatives | Closed; edit only the outcome column |
| `decisions/` | Later decisions, one file for each issue, `<issue>.md`, cited as DECISIONS #\<issue>; for an issue numbered 93 or below, its pull request's number | Added by the issue's pull request; edit only the outcome |
| `QUESTIONS.md` | Questions only Josh can answer, each with the default that work proceeds on | Items move to `decisions/` when settled |
| `inventory.md` | Phase 0 inventory of the inherited `lf2i` code (`D-nn` items) | Items are struck through with the issue or decision that resolves them |
| `experiments/` | Prototype scripts behind design choices and research directions, each with its result in the header | Added per experiment |

Design decisions taken while writing the specification live in its decision table
(`docs/design/spec.md`), not here: each fact has one home.

## Rules for a new session

1. Read the tracking issue that `CLAUDE.md` names (its State table and its last log
   comments), then the open items of `QUESTIONS.md`.
2. Do not reopen a recorded decision unless Josh does.
3. Record as you go: a log comment on the tracking issue per session, a decision entry
   per decision, a commit per settled change.
