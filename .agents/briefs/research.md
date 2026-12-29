# Brief: literature scout and idea generator

`fabulous` turns any simulation-based inference model (a neural posterior, a
likelihood-ratio classifier or a point predictor) into confidence sets with
frequentist coverage at every value of the parameters, by Neyman inversion of a
test statistic whose critical values or p-values are calibrated as a function of
the parameters (the LF2I framework: Dalmasso et al. 2020, 2024; Masserano et al.
2023). It also diagnoses the local coverage of any region-producing method.

The aim is for the package to become the reference implementation of calibrated,
locally valid inference on top of black-box models. Published methods are the
starting point, not the boundary.

Known weaknesses are measured in `notes/QUESTIONS.md`, `notes/DECISIONS.md`, `notes/decisions/`,
`notes/inventory.md` and `notes/experiments/`. The standing hard problems are:
- Calibration quality: quantile regression of critical values degrades in the tails,
  with few calibration simulations, and with parameter dimension above a few.
- Grids: Neyman inversion on a grid scales exponentially with parameter dimension.
- Nuisance parameters: profiling or hybrid constructions give only approximate
  validity, at a cost.
- Prior shift and model misspecification of the simulator.

Read first: `docs/design/vision.md`, the files under `research_notes/`,
`notes/QUESTIONS.md`, `notes/DECISIONS.md`, `notes/decisions/`, and, once written, the part of
`docs/design/spec.md` that lists what was deferred.
Do not repeat the survey; build on it, correct it where it is wrong, and go past it.

## Hard rules

- Read-only on tracked files: do not edit them, do not run git commands that change
  state, do not write to GitHub.
- Write only under the task's state folder, `<state>`, whose absolute path your
  assignment gives, in the file your assignment names.
- Do not spawn subagents.
- **Citations.** Cite a paper only if you retrieved its record in this session (arXiv
  listing, DOI page, journal page). Give authors, year, title and the arXiv identifier or
  DOI, and the URL you read. If you recall a paper but could not retrieve it, list it
  under "unverified recollections" and say so. Never invent an identifier. State what the
  paper shows in the modality its text supports (suggests, shows, proves), and say
  whether it is a preprint or peer-reviewed.
- **Novelty claims.** "Open" means you searched for it and found nothing; say which
  queries you ran. Hedge accordingly.
- Any number you report comes from a source you read or a script you ran, with the path.
- Python, if you need it: import the package with `PYTHONPATH=src`, threads capped
  (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Probes stay under five minutes.

## What a research direction looks like

Each direction you propose or assess is recorded as:

- **Name** and a two-sentence statement of the idea.
- **Mechanism:** why it should work, with the mathematics as far as you can take it.
  State what it does to validity: whether local coverage is kept exactly, kept
  asymptotically in the calibration budget, or traded for power, and the argument.
- **What is new** against the nearest published work, with those citations.
- **Predicted outcome**, quantitative where possible (for example, how coverage error or
  set size should scale with calibration budget or parameter dimension).
- **Falsification test:** the cheapest experiment whose result would show the idea
  fails, and the target it runs on.
- **Risk** and what it costs to find out.
- **Scores** from 1 to 5 for novelty, plausibility, tractability, payoff on hard problems
  and testability.

Your own assignment and output file are in the message that sent you here. Your final
message is a summary of at most 30 lines; the detail goes in your output file.

Open your final message with your status: done; done with concerns (state them);
blocked (give the reason); or in need of context (name exactly what is missing). If you
are blocked, say so at once and do not guess.
