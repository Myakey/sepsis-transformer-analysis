# Final pass: is the paper feasible and defensible?

Written 2026-11-17, 16:00 (Jakarta), after re-reading every committed notebook output (`00`–`06`), `Docs/` and the four review files. This is the one page to read first; it tells you what to read next and what only you can decide.

## 1 · Verdict

**Feasible: yes.** Every confirmatory analysis has run, the reserved folds are closed, and nothing that remains needs new training of the main models. The must-do work is about 1–2 GPU-hours and a few days of writing.

**Defensible: yes, as a narrow paper.** One clean negative result with supporting findings holds up against the toughest reviewers I could simulate. The broad version ("the normaliser decides", "a fix for attention", "a competitive early-warning model") does not, and would be rejected.

**The paper in four sentences.** A Transformer that clearly uses its attention (removing it costs 0.13–0.16 AUROC) and scores 0.84 on an untouched fold does not attend to SOFA-severe hours more than networks that never learned sepsis. Interventions change attention directly but never redistribute it by severity, in either a softmax or a sigmoid version. Deleting the hours it attends to most raises the predicted risk on average, and none of three alternative explanation layers passed a pre-specified scorecard. An RWKV-style recurrent network without query–key attention predicts slightly better, so attention is neither needed for performance nor, in clinical terms, an explanation of it.

## 2 · What changed since this morning

1. **`06` ran in full. RWKV beats the Transformer** on validation data: 0.816 ± 0.002 over 3 seeds, paired difference +0.009 to +0.010 with every interval excluding zero, despite having 3 learning rates against the Transformer's 30 search trials. GRU-D (0.766) and the LSTM (0.774) are clearly behind; the KA architecture is level. RWKV is no better in ICU hours 1–6 (0.662 against 0.660).
2. **Correction to what I told you in chat.** I called RWKV "a model with no attention at all". That is wrong. Its time-mixing is a normalised weighted average over past hours, with weights set by each hour's key and how long ago it was, per channel, and no query (`sepsis_core/baselines.py`, `wkv`). The accurate phrase is "without query–key attention".
3. **Correction to the review files.** I had compared softmax raw attention (−0.16) with a random-deletion figure from VarTok's models (−0.03). The same-model numbers are −0.143 [−0.204, −0.090] for raw attention against −0.028 [−0.053, −0.007] for random hours (`05` Cell 8, `softmax_s42`). The "about five times" still holds; every file now uses the same-model pair.
4. **Housekeeping found.** Colab saved the full `06` run to the repository root as `Run notebook 6` (no extension); `Notebooks/v4/06_architecture_benchmark.ipynb` still holds the smoke run. The four review files are not committed yet.

## 3 · Decisions only you can make

| # | Decision | Why it can't wait | Where |
|---|---|---|---|
| 1 | Confirm every person who handles MIMIC-IV or PhysioNet rows (including anyone who receives the processed cohort) is a credentialed PhysioNet user | The only issue that blocks submission outright | GAP_PLAN P1 |
| 2 | Check whether `Myakey/sepsis-transformer-analysis` is public. If it is, make it private until decision 3 is settled. I could not check: this session has no access to the repository through GitHub | The v2, v3 and PhysioNet-EDA notebooks in git still hold the row-level outputs listed in `PHASE0_PLAN.md` | GAP_PLAN P2 |
| 3 | Clear those outputs (which breaks your "never overwrite v1–v3" rule) or remove the notebooks from the public history | Same | GAP_PLAN P2 |
| 4 | Accept the narrow scope: what is main text, appendix and cut | Every other step is sized to it | MEMO §1 |
| 5 | Whether to train more shuffled-label controls (G2), with a dated note in `DEVIATIONS.md` first | It goes beyond the pre-registration's "no new control training" | GAP_PLAN G2 |
| 6 | Whether to run the optional analyses (G11, G16) | About 1.5 GPU-hours; they strengthen, they don't rescue | GAP_PLAN |
| 7 | Venue, and whether a clinician can join as co-author | Reviewer 1 does not move far without one | GAP_PLAN §6 |
| 8 | Read the venue's policy on AI assistance and write the disclosure | Can block submission | GAP_PLAN G14.5 |

## 4 · Feasibility against your calendar

| Block | Contents | Effort |
|---|---|---|
| Housekeeping (today) | Decisions 1–3; move the `06` notebook into place; commit the review files | 1 hour |
| Must-do analyses | G1 pre-suspicion AUROC, G3 unsigned deletion, G4 S4/S6 (look in the choices file first), G9 VarTok bands, G10 extra tables | Mostly no GPU; ≤ 30 min if caches are missing |
| Should-do analyses | G2 control seeds, G5 interchange diagnostics, G6 signal injection, G7 septic screen, G8 bootstrap of E | About 1–1.5 GPU-hours |
| Optional | G11 model without measurement flags, G12 excursion count, G16 RWKV on PhysioNet and Integrated Gradients | About 1.5 GPU-hours |
| Writing | Cohort appendix, Table 1, deviations table, archive, related-work search, the paper | 1–2 weeks part-time |

Your group presentation is in the second week of December. The must-do block fits before it and gives the presentation its strongest slide (G3: "the heatmap points at the reassuring hours"). The CHIL 2026 deadline was 4 February; if 2027 is similar, the rest fits in December and January. **I could not verify any 2027 deadline.**

## 5 · What to read, in order

| Order | File | Read | Time |
|---|---|---|---|
| 1 | This file | All | 10 min |
| 2 | `DEFENSIBILITY_MEMO.pdf` | §1 (bottom line), §3 (must not claim), §2 Claims 2, 5, 8 | 30 min |
| 3 | `REVIEWER_SIMULATION.md` | The three reviews, then the "weak" table at the end | 30 min |
| 4 | `GAP_PLAN.md` | §1 and §4, then the spec of each analysis before you run it | 20 min, then as needed |
| 5 | `criticism_matrix.xlsx` | Sheet "Gap list" sorted by priority; open a row only when you work on it | as needed |
| 6 | `DEFENSIBILITY_MEMO.pdf` §6–7 | The Limitations and Threats-to-validity drafts, when you write the paper | when writing |

While reading, check three things against your own knowledge, because I could not: how the cohort's onset and suspicion columns were derived; whether the Unit1/Unit2 coding matches PhysioNet's (open item H1); and anything that comes from `reports/*.json`, which I never saw.

## 6 · Before you submit: the gate

- [ ] Decisions 1–3 settled and written down
- [ ] G1, G3, G4, G9, G10 done and in the paper
- [ ] Every null worded at its graded strength (memo §2, Claim 2; matrix T08)
- [ ] No sentence from the memo's must-not-claim list (§3), including "the Transformer is the best model"
- [ ] The RWKV result in the main performance table
- [ ] Deviations table, archive with commit hashes, AI-assistance disclosure, ethics and data-access statement
- [ ] Every citation either in `Resources/` and checked, or removed. Still missing from `Resources/`: TRIPOD+AI, Serrano & Smith, Jacovi & Goldberg, Ismail et al., Ghassemi et al., Johnson et al. 2018, PROBAST+AI, Moor et al. 2023, Peng et al. 2023 (RWKV) and the others listed on the matrix's "Sources" sheet
- [ ] A second person has read `correlational.py` and `causal.py` against PREREGISTRATION §5 and §7

## 7 · Commit

```
git mv -f "Run notebook 6" Notebooks/v4/06_architecture_benchmark.ipynb
git add Docs/criticism_matrix.xlsx Docs/DEFENSIBILITY_MEMO.md Docs/DEFENSIBILITY_MEMO.pdf Docs/REVIEWER_SIMULATION.md Docs/GAP_PLAN.md Docs/FINAL_PASS.md Docs/FINAL_PASS.pdf
git commit -m "Docs: defensibility review (matrix, memo, reviewer simulation, gap plan, final pass); move full 06 run into place"
```

Close Excel first and don't add `Docs/~$criticism_matrix.xlsx`; it is Excel's lock file. `-f` lets `git mv` replace the smoke-run notebook with the full run.
