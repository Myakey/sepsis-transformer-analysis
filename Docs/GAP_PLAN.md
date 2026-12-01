# Gap plan: what to do before submission

Written 2026-11-17. Companion to `criticism_matrix.xlsx` (row IDs such as A04), `DEFENSIBILITY_MEMO.md` and `REVIEWER_SIMULATION.md` (points such as R2.10).

**State of the project when this was written.** Run and committed: `00`–`05`, including `05` VAL and CONF-B and the single EXT pass of `04` (DECISIONS A29–A31). `06` ran in full later the same day; Colab saved it to the repository root as `Run notebook 6` (commit `ed806b0`) instead of over `Notebooks/v4/06_architecture_benchmark.ipynb`. **CONF-A, CONF-B and EXT are closed and must not be reopened.** Every analysis below uses FIT, VAL, LOC or files already saved on Drive.

**Rules this plan keeps.** Nothing here changes a pre-registered rule, moves a band, drops a control or re-picks heads. Every new analysis is exploratory, is labelled so wherever it is shown, and is reported beside the pre-registered result, never in place of it. Nothing here was implemented or run by me; notebooks, `sepsis_core`, the `v3_*` files and `PREREGISTRATION.md` were not touched.

**GPU-time basis.** From your logs: about 70 s per epoch for a full softmax model (`01` Cell 5), so 15–25 min per trained model; 46 s to capture attention for a trained model and about 20 s per control (`03`); 73–78 s per model per fold for the causal battery (`04`); about 95 s per model for the deletion explanations (`05`).

**Reference tags.** **[confirm: PDF not in Resources]** = I read it online; add the PDF and check before citing. **[confirm: not read]** = not read by me.

---

## 1 · Before anything else (no compute)

| # | Action | Why | Closes |
|---|---|---|---|
| P1 | **Confirm data credentialing.** Every person who handles row-level MIMIC-IV or PhysioNet data, or receives the processed cohort, must be a credentialed PhysioNet user under the data use agreement. Record names and dates in `Docs/` | Editors ask for this statement; without it the paper cannot be submitted | S15 |
| P2 | **Check the tracked v2, v3 and PhysioNet-EDA notebooks for row-level outputs.** `PHASE0_PLAN.md` identified three: the calibration cell's `head(8)` in v2 and in v3, and `df.head()` in cell 2 of the PhysioNet EDA. These notebooks are tracked in git. If the GitHub repository is public, make it private until this is resolved. Clearing those three outputs conflicts with your rule "never overwrite v1–v3 files", so it is your decision; the alternative is to remove those notebooks from the public history | Credentialed data must not be redistributed, even eight rows | S15 |
| P2b | **Move `Run notebook 6`** over `Notebooks/v4/06_architecture_benchmark.ipynb` (`git mv`), and commit the four `Docs/` files from this review | The real notebook name still holds the smoke run | O06 |
| P3 | **Decide the paper's scope** using section 1 of the memo: what is main text, what is appendix, what is cut | Everything below is sized to that scope | O02 |

## 2 · Cheap analyses worth doing

Ordered by how much reviewer risk each removes per hour of your time.

### G1 · Evaluation before clinical suspicion (closes S03; R1.2)

- **Question.** How much of the discrimination comes from hours after clinicians had already suspected infection?
- **Spec.** For the five softmax seeds, the five sigmoid seeds and LightGBM, take the saved VAL scores. Join the analysis-only column `HoursSinceSusp` for the same rows, through a reader like `correlational.load_severity` (it is a forbidden *input*, so it must never reach a model). First print the column's sign convention and its share of missing values. Define "pre-suspicion" rows as those with no suspicion time or with suspicion still ahead. Report: (a) share of all rows and of positive rows that are post-suspicion; (b) AUROC and AUPRC per horizon with stay-level bootstrap CIs on pre-suspicion rows, beside the all-rows values; (c) the same by ICU-hour bucket.
- **Note.** If the cohort defines onset as the earlier of suspicion and SOFA change, as PhysioNet 2019 does (Reyna et al., 2020), there may be almost no post-suspicion rows before onset. That is itself the result to report.
- **Where.** `01_lecturer_track`, new final cell. **GPU:** none. **DEVIATIONS entry:** no; PREREGISTRATION §12 lists a Kamran-style sensitivity as an optional performance analysis on FIT/VAL.

### G2 · Seed variance of the shuffled-label control (closes A04, part of T04; R2.3)

- **Question.** Does the control band, and with it the softmax null, depend on which seed the single label-shuffled network was trained with?
- **Spec.** Train four more `softmax_shuf_v3` and four more `sigmoid_shuf_v3` models with the v3 protocol unchanged (4 epochs, 30% of FIT, auxiliary head on), using seeds 1042, 2042, 3042, 4042 for both the initial weights and the label shuffle. Capture them on the same DISCOVERY and SCREEN stays. Report per arm: (a) the number of passing-and-confirmed heads in each control seed; (b) the band recomputed with each control seed in place of the original, and its range; (c) E per trained seed under each control seed; (d) the band with the shuffled control left out. The pre-registered band and verdict stay the primary result.
- **Where.** `02_arms_train` controls stage (new model names with a seed suffix), then a new exploratory cell at the end of `03_correlational_arms`. **GPU:** about 30 min (eight short trainings and captures).
- **DEVIATIONS entry:** **ask yourself first.** Section 13 item 11 of the pre-registration says one shuffled-label model per arm serves all seeds, "no new control training". Training more controls does not change the rule or the band, but it does go beyond that sentence. I recommend a dated note under "Not deviations" in `DEVIATIONS.md` before the run: post hoc robustness, primary band unchanged.

### G3 · Unsigned deletion effect (closes the new point R2.10; sharpens A02, X01)

- **Question.** The pre-registered faithfulness criterion is signed. In `softmax_s42`, deleting the most-attended hours changed the t+6 logit by −0.143 [−0.204, −0.090] on average, against −0.028 [−0.053, −0.007] for random hours of the same model (`05` Cell 8). Does attention mark hours that matter, without telling the direction?
- **Spec.** On the VAL readouts of `05` only (CONF-B is closed), for every model and method already in Cell 8, compute the mean **absolute** change in the t+6 logit when the top 20% of hours are set to "not measured", and the same for random order, with a subject-level paired bootstrap CI for the difference. Also report the share of readouts in which deleting the top-attended hours raises the logit. If per-readout values were saved in `reports/05_methods.json` or the explanation cache, this is a re-aggregation; otherwise re-run the VAL explanations.
- **Where.** `05_interpretable_fix`, new cell after Cell 8, VAL stage only. **GPU:** none if cached, otherwise about 25 min. **DEVIATIONS entry:** no. Item 3 stays as reported; this is shown beside it and labelled exploratory.
- **Why it matters.** If the unsigned effect of attention is clearly above random, the message becomes: attention marks influential hours, carries no sign, and does not follow severity. That is a stronger paper than "attention fails".

### G4 · Logit-level sites S4 and S6 (closes A11; R2.8)

- **Question.** Does the model's output depend on how attention is allocated (S4), and what does a pure gain change look like (S6)? Both are pre-registered (§7.2) and absent from the committed output.
- **Spec.** First open `reports/04_loc_choices.json` on Drive and look at its `logit_sites` entry: Cell 11 of `04` stores the S4/S6 results there when they were run in the LOC stage. If it is filled, report those numbers; no compute. If it is empty, run Cell 8 of `04` on LOC with `logit_sites = True`.
- **Hazard.** In stage `LOC`, Cell 11 rewrites `04_loc_choices.json` and `LOC_CHOICES.md`. Do **not** execute Cell 11 in that run; the committed choices file is the audit trail for CONF-A and EXT. Safer: copy Cells 1–6 and 8 into a scratch notebook.
- **Where.** `04_causal_battery`, stage LOC, Cell 8. **GPU:** none, or about 15 min. **DEVIATIONS entry:** none if reported as specified. If S4/S6 turn out never to have been run and you decide not to run them, that omission needs an entry.

### G5 · Diagnostics for the interchange analysis (closes A10; R2.7)

- **Question.** Can the match rule tell a correct "no structure" model from an incorrect one?
- **Spec.** From the cached LOC per-pair files only: (a) IIA of M0, both floors and the sham "no structure" rate, by size of the set S (5–9, 10–19, 20–49, 50 or more keys); (b) the same quantities for each model's `init.pt` and for the shuffled-label network, as the random-network baseline Sutter et al. (2025) call for; (c) per carried-forward head, the share of pairs in which the direct effect has the sign that the head's natural severity slope predicts, with a subject-level CI.
- **Where.** `04_causal_battery`, new cell reading the LOC cache. **GPU:** none (the control batteries are cached). **DEVIATIONS entry:** no; descriptive, decisions unchanged.
- **Use.** Whatever comes out, the paper reports the interchange analysis as inconclusive. This analysis lets you say why with numbers.

### G6 · Signal injection as a positive control (closes A12; R2.11, part of R3.3)

- **Question.** What size of severity effect would the screen have detected?
- **Spec.** On the captured logits of the five softmax models, pick one head per model by a rule fixed in advance (the layer ≥ 2 head with the median |b1|). Add β × (within-stay standardised severity of the key hour) to that head's logits, for β equal to 0.05, 0.1, 0.2, 0.3, 0.5 and 0.75 times that head's within-stay SD of the centred logit. Re-run the unchanged screen. Report, per β: the recovered pooled b1, whether the head passes on DISCOVERY and is confirmed on SCREEN, and the resulting E. State the smallest β detected in all five seeds, and what share of the within-row variance that corresponds to.
- **Where.** `03_correlational_arms`, new exploratory cell. **GPU:** none if logits are cached, otherwise about 20 min. **DEVIATIONS entry:** no.
- **Expectation.** Detection should start near the band (standardised 0.35). The value of the check is to show the estimator recovers a planted slope without bias and to put the band in plain terms.

### G7 · Septic-enriched screen (closes A15; R1.7)

- **Question.** Does the softmax null hold in stays that become septic?
- **Spec.** Take every septic VAL stay that meets the screen's rules (length ≥ 24 h after dropping post-onset rows). Report the count. Split by subject into discovery and screen halves with a fixed seed; draw a non-septic sample of equal size matched on stay-length tertile. Run the unchanged screen (five softmax seeds, same controls) on each sample and report E per seed. If fewer than about 200 septic stays qualify, report the result as underpowered and stop.
- **Where.** `03_correlational_arms`, new exploratory cell. **GPU:** about 30 min. **DEVIATIONS entry:** no.

### G8 · Stay-level bootstrap of E (closes T02; R3.2, R3.3)

- **Question.** How stable is E under resampling of the analysis stays?
- **Spec.** Keep the per-stay coefficients for trained models and all band members. Resample DISCOVERY stays and SCREEN stays with replacement (500 resamples, the same resample for every seed and control), recompute the pooled b1, intervals, band, counts and E for all five seeds jointly. Report per seed the distribution of E and, for the study, the share of resamples in which the ABSENT rule (E ≤ 0 in at least 4 of 5 seeds) holds. In the paper, describe 5-of-5 as a decision rule and drop the p-value.
- **Where.** `03_correlational_arms`, new exploratory cell. **GPU:** about 20 min to recapture if per-stay fits are not on disk; the bootstrap is CPU. **DEVIATIONS entry:** no; the rule is unchanged, only its description.

### G9 · Check the identical VarTok counts on two folds (closes R2.14)

- **Spec.** Compare, in `reports/05_val.json` and `reports/05_summary.json`, the band, threshold and per-network counts of the VarTok screen on VAL and on CONF-B. They must differ in the bands if the screens were computed separately. Put the two bands in the paper's table.
- **GPU:** none. **DEVIATIONS entry:** no.

### G10 · Additions from saved scores and saved reports (closes S07, S13, S14, R1.9; memo §5)

One new cell in `01_lecturer_track`, VAL only, no GPU:

1. AUPRC with a CI per horizon.
2. AUROC separately for stays ≤ 168 h and > 168 h.
3. AUROC by sex and by age tertile.
4. AUROC on the attention-analysis sample itself (DISCOVERY and SCREEN stays, query hours ≥ 8).
5. A calibration curve for the calibrated primary model.
6. Optional: alerts per 100 patient-days and median lead time at a fixed sensitivity.

And from the saved reports of the closed folds (`05_summary.json`, `04_ext_final.json`), **without reopening them**: base rate and AUROC per fold in one table (VAL, CONF-B, EXT), so the rise from 0.81 to 0.84 is at least described. Also correct "95.6%" to "96.0%" in the `01` header and note the discrepancy in `DECISIONS.md`.

### G11 · Model without measurement flags (closes S02; R1.2). Optional

- **Spec.** Retrain `softmax_s42` with the observed-mask set to 1 and the time-since-measurement set to 0 at data level, classes untouched. Report the paired AUROC difference on VAL. Check first in `dataset.py` that these channels can be neutralised without editing the verbatim classes; if not, skip this and state the limitation.
- **Where.** `01_lecturer_track` or `06`. **GPU:** about 25 min. **DEVIATIONS entry:** no.

### G12 · How often do natural one-hour excursions occur (closes A09; R1.8)

- **Spec.** On LOC, count hours whose severity class is "severe" while the previous and next hours are "routine", per 1,000 stay-hours and as a share of stays. This is the plausibility check the methodology document asks for.
- **Where.** `04_causal_battery`, new cell on LOC (not Cell 11). **GPU:** none. **DEVIATIONS entry:** no.

### G13 · Notebook 06 · DONE (closes S11; opens S17)

Ran on core commit `b9cc9b5`, VAL only, 3 seeds per baseline. Mean of horizons, each model minus our Transformer (0.806), primary seed: GRU-D −0.038, LSTM −0.027, KA +0.001 (no clear difference), **RWKV +0.010 [+0.005, +0.017]**; RWKV is ahead in all three seed pairs. Re-run `00` once on `b9cc9b5` so the test record covers the code that produced the benchmark.

### G16 · RWKV follow-ups (S17; R1.12, R2.16). Optional

The by-ICU-hour comparison is already in `06` Cell 7 (RWKV 0.662 in hours 1–6, the Transformer 0.660). Two more analyses, both exploratory, both on data that is not reserved:

1. **PhysioNet transfer.** Train a reduced-feature RWKV (33 features, chosen learning rate, seed 42) on MIMIC FIT exactly as `01b` trains `r33_softmax_s42`, and score sets A and B on the matched stratum. This is the only untouched-data comparison of the two models still available. About 20 min.
2. **Integrated Gradients deletion test.** Run the `05` deletion procedure with Integrated Gradients on `b6_rwkv_lr0.0003_s{42,1042,2042}` and the softmax models of the same seeds, on the `05` VAL readouts. About 10 min.

Where: a new `07_rwkv_followup.ipynb` (FIT, VAL, PhysioNet only). DEVIATIONS entry: no; PREREGISTRATION §12 covers optional performance analyses. Do not go further (for example interpreting RWKV's decay weights): that is a second paper.

## 3 · Documentation work (no compute)

### G14 · Reporting and provenance

1. **`Docs/COHORT.md`**: how the cohort was built: inclusion rules, hourly binning, how `SuspInfection` and `SepsisOnsetHour` are derived (tables, time windows, SOFA baseline), calendar period. This closes S01 and five TRIPOD+AI items.
2. **Table 1 and a flow diagram** from FIT/VAL aggregates (age, sex, unit, stay length, septic stays and events per fold).
3. **Deviations table** for the supplement: D1, P1, P2, each with the date and what had been seen.
4. **Archive the repository with its history** (for example Zenodo or OSF) and cite commit hashes for the freeze and for each result. Describe the plan as "pre-specified and frozen in a version-controlled repository; not registered externally".
5. **AI-assistance disclosure** and an **independent human review** of the pooling code (`correlational.py`) and the effect and decision code (`causal.py`) against PREREGISTRATION §5 and §7. Read the target venue's policy on generative AI before writing the paragraph.
6. **Re-run `00`** on the final commit; its saved output predates decision C25.
7. **TRIPOD+AI checklist** [confirm: PDF not in Resources] filled from the "TRIPOD+AI" sheet: funding, conflicts, registration status, patient involvement, ethics.
8. **Ethics and data-access statement** (after P1).

### G15 · Related work

Before any "to our knowledge" sentence: search for (a) attention-based sepsis and ICU models that present attention as explanation, (b) saliency and attribution benchmarks for clinical time series, (c) randomisation tests applied to clinical models. Starting points, none of which I have verified beyond what the tag says: Ismail et al. 2020 [confirm: PDF not in Resources]; Tonekaboni et al. 2020, Choi et al. 2016 (RETAIN), Rosnati & Fortuin 2021 [confirm: not read]. Add every paper from my earlier list that you intend to cite to `Resources/`.

## 4 · Suggested order and total cost

| Step | Items | GPU |
|---|---|---|
| 1 | P1, P2, P3 | none |
| 2 | G1, G4 (look in the choices file), G9, G10, G12 | none |
| 3 | G3, G5, G6, G8 | none to about 1 h |
| 4 | G2, G7 | about 1 h |
| 5 | G16, G11 if wanted (G13 is done) | about 1 h |
| 6 | G14, G15, then the paper | none |

Total new compute: roughly 3–4 GPU-hours, all optional beyond G1–G9.

## 5 · Gaps that must be stated as limitations

These cannot be closed cheaply. The memo's draft Limitations section already words most of them.

| Limitation | Rows |
|---|---|
| The label is one operational implementation of Sepsis-3 and depends on clinician actions and on SOFA | S01, A13 |
| One centre; no transport to PhysioNet 2019; the attention replication there is exploratory, one seed, proxy severity | S05, S10 |
| No clinical utility, alert burden, lead time or prospective evaluation; no clinician involvement | S09, X06 |
| Weak discrimination in the first 12 ICU hours, where most onsets are | S04 |
| The attention analysis covers stays ≥ 24 h and hours ≥ 8; it mostly describes non-septic stays (unless G7 changes that) | A15 |
| Rung 0 is a plausibility test; SOFA is the only severity construct | A03, A13 |
| The control band rests mainly on one control network per arm (range to be added from G2) | A04 |
| The sigmoid arm was trained without the recommended stabilisers and barely uses its attention pattern; its screening variable differs from softmax's | A05, A07 |
| The four-outcome cell follows from definitions that differ by arm; no mechanism contrast is claimed | A08 |
| Spliced hours are matched, not natural; the splice changes predicted risk little | A09, A14 |
| The interchange analysis is inconclusive; the subspace search did not run | A10 |
| The EXT replication is same-sign only, with no control band; comparison models were not scored on EXT | R2.13, S12 |
| The deletion criterion is signed and favours signed methods | R2.10 |
| No candidate explanation layer passed the scorecard; VarTok is additive in its readout only and cost about 0.01 AUROC on CONF-B | X01, X02 |
| The plan was not registered externally; some thresholds were inherited from an earlier screen; three deviations | T03 |
| No multiplicity control across outcomes; thresholds are conventions | T01, T09 |
| The seed rule is a decision rule without a p-value; several analyses use one seed | T02, T04 |
| No subgroup analysis by sociodemographic group (unless G10.3 is run) | S14 |
| A full-history variant (336 h) performed worse for reasons not established | S13 |
| An RWKV-style network is more accurate; the comparison exists on validation data only | S17 |
| Code and plan were drafted with an AI assistant | O01 |

## 6 · Venues

Dates below are what I could verify on 2026-11-17. **None of the 2027 calls was found; check each site before planning around a date.**

### Option 1 · CHIL 2027 (Conference on Health, Inference, and Learning)

- **Verified.** CHIL is run by the Association for Health Learning and Inference. CHIL 2026 had a submission deadline of 4 February 2026 and took place at the end of June 2026 in Seattle; its proceedings are PMLR volume 333. Sources: AHLI's announcement of the 2026 call; PMLR v333.
- **Not verified.** The 2027 deadline and track structure. A deadline aggregator describes three 2026 tracks (models and methods; applications; impact and society); treat that as unconfirmed.
- **Why it fits.** A machine-learning-for-health audience that values careful evaluation, honest negative results and external validation. A February deadline would follow your December presentation with time for section 2.
- **What it will expect.** A clear statement of what is and is not claimed clinically; external validation (you have it); code; a limitations section of substance; double-blind formatting, so the repository link has to be anonymised.

### Option 2 · MLHC 2027 (Machine Learning for Healthcare)

- **Verified for 2026.** Paper deadline 17 April 2026; conference 12–14 August 2026 in Baltimore. Two tracks: a Research Track of archival 10–15 page papers published in PMLR, and a non-archival Clinical Abstracts Track of about two pages. Review is double-blind. The call asks for generalisable insights about machine learning in healthcare. Sources: the MLHC 2026 call as posted by Utrecht University and on the ML-news list.
- **Not verified.** 2027 dates.
- **Why it fits.** The longer format suits a paper with a negative main result, interventions and a hold-out structure. The later deadline leaves room for all of section 2.
- **What it will expect.** An explicit statement of the generalisable insight (here: test attention maps against randomised networks before showing them; a pooled association does not license a per-patient reading). Clinical relevance argued by, or with, a clinician. If nobody clinical can join, say so.

### Option 3 · A journal with rolling submission

- **Transactions on Machine Learning Research (TMLR)** is the natural machine-learning choice for a carefully supported negative result. I have **not** verified its current acceptance criteria or length rules; read them on the TMLR site before choosing. **[to confirm on the venue site]**
- A clinical-informatics journal is the alternative if you want the clinical audience. It will require TRIPOD+AI [confirm: PDF not in Resources] in full, an ethics statement and usually a clinical co-author. I have not verified any specific journal's requirements.

### My recommendation

Aim at CHIL 2027 if its deadline is again in early February, with MLHC 2027 as the fallback if section 2 or the writing slips. Whichever you choose, P1 (credentialing) and G14.5 (AI-assistance policy) come first, because either can block submission outright.
