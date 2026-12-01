# Reviewer simulation: three hostile reviews and the responses the evidence allows

Written 2026-11-17. Based on the committed outputs of notebooks 00–05 (including `05` VAL and CONF-B, and the single EXT pass of `04`, all run on 2026-11-17), `Docs/DECISIONS.md` up to A32, and the papers in `Resources/`. Notebook `06` ran in full later the same day (saved as `Run notebook 6`, commit `ed806b0`); points R1.12 and R2.16 were added for it.

**How to read this file**

- Each review is written as the toughest plausible version of that reviewer. Scores use a 1–5 scale (1 strong reject, 3 borderline, 5 strong accept).
- Each response uses only evidence that exists today. **⚠ WEAK** marks a response that would not satisfy the reviewer as it stands; the fix is in `GAP_PLAN.md` under the ID given (G1, G2, …).
- IDs such as A04 or T02 are rows of `criticism_matrix.xlsx`.
- Reference tags: no tag = PDF is in `Resources/` and the relevant passage was read. **[confirm: PDF not in Resources]** = I read it online (the Sources sheet says how much); add the PDF and check the sentence before it goes into the paper. **[confirm: not read]** = I have not read it; do not cite until you have.

---

## Reviewer 1 · Clinical intensivist

**Summary of the submission.** The authors train a Transformer on MIMIC-IV to predict Sepsis-3 onset within six hours and then ask whether its attention weights follow SOFA. They report that they do not, beyond control networks.

**Score: 2 / 5 (reject). Confidence: 4 / 5.**

**Major concerns**

- **R1.1 The label is a black box.** "Sepsis-3 onset" depends on how suspicion of infection is timed from cultures and antibiotics and on the SOFA baseline. None of that is described. Two thirds of the septic stays have their onset within 12 hours of ICU admission, which usually means the patient arrived septic.
- **R1.2 The model may be reading the clinicians.** It receives measured/not-measured flags and time since last measurement. A lactate or blood gas being ordered is a clinician's suspicion, not physiology. Kamran et al. (2024) showed the Epic model fell from an AUROC of 0.62 to 0.47 once predictions made after clinical recognition were excluded. Where is that analysis here?
- **R1.3 This is recognition, not prediction.** AUROC is 0.66 in the first six hours, where most of the cases are.
- **R1.4 No clinical utility.** At 6–9% precision and 10–21% sensitivity this model would bury a unit in false alerts. Wong et al. (2021) is the cautionary tale. No alert burden, lead time or net-benefit analysis is offered.
- **R1.5 It does not work elsewhere.** 0.69 on Emory data. Why should I care how a non-transportable model distributes attention?
- **R1.6 SOFA per hour is not "severity" as a clinician understands it.** It is forward-filled, it is computed from the same variables the model sees, and it is part of the outcome definition. The question is circular.
- **R1.7 The attention analysis is not about septic patients.** Stays of at least 24 hours, hours from 8 onward, and 39 septic stays out of 800.
- **R1.8 The "intervention" is not physiology.** An hour from another patient spliced into a stay is a chimera. An "arousal index" of heart rate plus respiratory rate ignores sedation, beta-blockade and ventilation.
- **R1.9 Performance drifts across folds without explanation.** 0.81 on validation, 0.83 on CONF-B, 0.84 on EXT. What changed in the patients?
- **R1.10 Reporting.** No Table 1, no flow diagram, no ethics or data-access statement, no subgroup performance. TRIPOD+AI is not followed [confirm: PDF not in Resources].
- **R1.12 You studied the wrong model.** Your own benchmark shows a recurrent RWKV network is more accurate. Why should a clinician care about the attention of the second-best model?
- **R1.11 The proposed fix fixes nothing.** By the authors' own scorecard no alternative passes. What does a clinician take away?

**Minor.** Accuracy is reported although it is meaningless at 1% prevalence. No clinician among the authors.

### Response to Reviewer 1

- **R1.1 ⚠ WEAK.** The rule that turns onset into the label is documented (label = 1 iff onset is 0–6 h ahead; rows after onset dropped; PREREGISTRATION §3), and the timing columns are provably never inputs (00 test 7). The derivation of the onset time itself is not written down anywhere in the repository. We report the early-onset share openly (65.3% within 12 h; 51.3% within 4 h; `01` Cell 3, `01b` Cell 6). *Fix: G14 (cohort appendix).*
- **R1.2 ⚠ WEAK.** No treatments or orders are inputs. Measurement density alone gives an AUROC of 0.544 and the ICU hour alone 0.479 on MIMIC validation data (`01b` Cell 9), so the crude shortcuts are small. We have not run the pre-recognition evaluation, although the cohort contains the hours-since-suspicion column, and we have not trained a model without the measurement flags. *Fix: G1 (no GPU), G11.*
- **R1.3 Agreed, and reported.** The by-hour table and the recognition-versus-prediction split are in `01` Cell 9 (0.66, 0.67, 0.73, 0.77, 0.87, 0.94 by ICU-hour bucket). We do not present the pooled number as early prediction.
- **R1.4 Agreed.** We make no claim of clinical utility. The threshold table is reported for transparency (`01` Cell 8). This is a limitation we state, not a gap we can close.
- **R1.5 Partly agreed.** The drop is measured and reported in three directions (`01b` Cells 8–11). Set A, from the same hospital as MIMIC, falls as much as set B, and the ICU hour alone predicts the PhysioNet label (AUROC 0.66–0.69) because of that Challenge's exclusions, so we attribute most of the loss to cohort and label construction. The interpretability question is about the model, and a model in this performance range is what gets deployed: the Epic model scored 0.63 externally (Wong et al., 2021).
- **R1.6 Agreed in substance; this is the point of the paper.** Because SOFA is a function of the inputs, any network will covary with it. That is why the test is against untrained and label-shuffled networks and not against zero. Each SOFA component and the change in SOFA were tested as alternatives (`03` Cell 11). We do not claim SOFA is the only notion of severity.
- **R1.7 ⚠ WEAK.** True, and pre-specified (PREREGISTRATION §4). An exploratory comparison found different severity slopes in septic stays for 21 of 32 heads (`03` Cell 10), so the pooled null may not hold for septic patients. *Fix: G7 (septic-enriched screen).*
- **R1.8 Partly.** Donors are matched on ICU hour, number of measurements, unit and the previous hour's vitals, and every effect is the difference from a sham splice of the same kind (PREREGISTRATION §7.1). Loosely and tightly matched donors agree (r = +0.979, `04` Cell 7). We agree the counterfactual is not physiological and say so. On the arousal index: we found no support for arousal-gated sharpening, untrained networks showed as many passing heads as trained ones, and we recommend moving that analysis out of the main text. **⚠ WEAK** on how often such one-hour excursions occur naturally: not yet counted. *Fix: G12.*
- **R1.9 ⚠ WEAK.** The folds are chronological, so later folds are later patients. We have not characterised what differs. The direction is at least reassuring about over-fitting to the validation fold: the untouched folds score higher (EXT 0.838–0.846 for softmax, calibration slope 1.06–1.09; `04` Cell 19). *Fix: G10 (base rates and by-hour composition per fold from saved reports; the folds cannot be reopened).*
- **R1.10 ⚠ WEAK.** Correct today. Of the 52 TRIPOD+AI sub-items, the material for 10 exists, 22 are partial and 16 are missing (sheet "TRIPOD+AI"). *Fix: G14.*
- **R1.12 Partly.** The RWKV lead is real on validation data (+0.009 to +0.010 in each of three seeds, every interval excluding zero; `06` Cell 6) and will be in the main table. We studied the Transformer because its attention is offered as an explanation; RWKV has no query–key attention to show a clinician. RWKV is no better in the first six ICU hours (0.662 against 0.660; `06` Cell 7). **⚠ WEAK** on one point: the comparison exists on validation data only, because the untouched folds are closed. *Fix: G16 (RWKV on PhysioNet).*
- **R1.11 Agreed, and we report it as a result.** No candidate passed the pre-specified scorecard on both folds (`05` Cell 11; DECISIONS A29). The takeaway for a clinician is negative and useful: an hour-level attention heatmap from this kind of model should not be read as "the model is looking at the sick hours", and making the readout exactly additive did not rescue it.

---

## Reviewer 2 · Interpretability researcher

**Summary.** A randomisation-control study of attention in a clinical time-series Transformer, a matched sigmoid-attention arm, input-splice interventions, a causal-abstraction analysis with three hand-written high-level models, and a scorecard for alternative explanation layers.

**Score: 2 / 5 (weak reject). Confidence: 5 / 5.**

**Major concerns**

- **R2.1 Novelty.** That attention need not explain has been argued since Jain and Wallace (2019) and Serrano and Smith (2019) [confirm: PDF not in Resources]. What is new?
- **R2.2 Plausibility is sold as faithfulness.** Whether attention aligns with SOFA is a plausibility question in the sense of Jacovi and Goldberg (2020) [confirm: PDF not in Resources]. A null there says nothing about whether attention is a faithful account of the computation.
- **R2.3 The null is manufactured by one control.** The band is the same number, 0.3458, in four of five seeds: it is set by a single label-shuffled network trained for four epochs on 30% of the data, and that network has more "severity heads" than any trained model. One seed of one control decides the headline.
- **R2.4 Apples and oranges across arms.** Softmax is screened on centred logits and sigmoid on uncentred log-weights. On the common variable the sigmoid "effect" is seed-dependent.
- **R2.5 The four-outcome table is rigged by definition.** A negative common shift counts as a "pattern" only in the sigmoid arm, yet softmax shows it in more heads.
- **R2.6 The sigmoid arm is a strawman.** Ramapuram et al. (2025) use LayerScale by default; you did not. Your own uniform-row knockout shows the model hardly uses where it attends.
- **R2.7 The causal-abstraction section does not survive scrutiny.** The match rule for a constant-prediction model was invented, its floor was changed after the plan was frozen, the null model M0 fails its own test, there is no random-network baseline (Sutter et al., 2025), and DAS never ran because a model that loses to M0 by 0.29 happened to beat its floor.
- **R2.8 Interventions.** Splices are off-manifold. Zero-ablation is known to exaggerate dependence (Hase et al., 2021 [confirm: not read]). The pre-registered logit-level sites S4 and S6 are not reported.
- **R2.9 The manipulation is irrelevant to the task.** The predicted risk moves by −0.08 SD. You are measuring how attention reacts to something the model does not care about.
- **R2.10 Your own deletion experiment contradicts your story.** Deleting the hours softmax attends to changes the logit by −0.14, about five times the change from deleting random hours of the same model (−0.03). Attention is finding the influential hours. Your metric is signed and attention is not, so you scored it as a failure. That is a flaw in the metric, not in attention.
- **R2.11 No positive control.** Nothing shows the screen can detect a severity-tracking head of any given size.
- **R2.12 Wrong literature.** Hour tokens mix 36 variables. The time-series saliency literature (Ismail et al., 2020 [confirm: PDF not in Resources]) is the relevant precedent and is absent.
- **R2.13 The EXT "replication" has no control band.** Same sign with an interval excluding zero is a much lower bar than the confirmation rule.
- **R2.14 VarTok has the same E per seed on VAL and on CONF-B** (1, 0, −1, 2, 1). Coincidence or cache?
- **R2.16 Attention is unnecessary anyway.** An RWKV network without query–key attention beats your model. Doesn't that make the whole question moot?
- **R2.15 The cognitive-psychology framing** (arousal-biased competition) is decoration.

### Response to Reviewer 2

- **R2.1 ⚠ WEAK.** What we believe is new: randomisation controls with a frozen plan in a clinical time-series Transformer; controls that share the trained model's initial weights; a normaliser contrast matched at step 0; interventions with exact identities that hold to 0.0. We have not done the literature search that would let us write "to our knowledge". *Fix: G15.*
- **R2.2 Agreed; framing changed.** Rung 0 is a plausibility test and will be called one. Faithfulness-type evidence is separate: knockouts (`03` Cell 9) and deletion tests (`05`).
- **R2.3 ⚠ WEAK.** Correct on the facts (`03` Cell 5), and stated as a limitation before any v4 result (PREREGISTRATION §5.4, §13 item 11). The verdict is unchanged when the budget-matched control (0 passing heads) or the auxiliary-task-free control (4) replaces it (`03` Cell 6), and the kernel arm, whose rows are also softmax-normalised, gave the same verdict on CONF-B with a freshly drawn sample and band (E = −7, −8, −8, −8, −8; `05` Cell 11). The softmax screen itself was not re-run there. The claim we make is the narrow, pre-specified one: sepsis labels add nothing detectable beyond what a network that only forecasts physiology shows. The seed variance of the control is unknown. *Fix: G2.*
- **R2.4 Agreed.** Both variables were pre-specified and both are reported (`03` Cell 6): log a gives E = 3, 2, 5, 4, 7; the row-centred logit gives −4, −3, −1, 3, 4. We withdraw any statement that the normalisers differ in severity tracking among hours. The sigmoid screen also replicated on CONF-B on log a (E = 2, 3, 7, 3, 6; `05` Cell 11), which shows the log a result is stable, not that it means allocation.
- **R2.5 Agreed.** The definitions come from the methodology document written before the data, and DECISIONS A26 records the caveat. We will present direct effect, common shift, selectivity slope and compensation for both arms in one table and drop "the normaliser decides". The honest summary is that the arms behave alike on logits.
- **R2.6 Partly.** The matching rule forbade arm-specific stabilisers, the arm passed the same performance gate, and a LayerScale fallback was pre-registered and not triggered. We report the uniform-row result (0.01–0.02 AUROC in four of five seeds) beside every sigmoid statement. We cannot rule out that a well-tuned sigmoid model behaves differently. **⚠ WEAK** as a claim about sigmoid attention in general; acceptable as a description of this arm.
- **R2.7 ⚠ WEAK; we concede most of it.** The floor change (P1) corrected an error and was logged before the confirmatory fold was opened, and both floors give the same decisions (DECISIONS A20, A24). But a "no structure" match occurs in only 35–40% of sham splices, so a correct M0 could not have scored well, and no random-network value is reported. We will present the interchange analysis as inconclusive and rest the inference on the selectivity slope (zero heads in all ten models; sigmoid equivalent to zero, softmax underpowered). *Fix: G5.*
- **R2.8 Partly.** Sham subtraction and donor matching are described under R1.8. On ablation, the pre-registration concedes the off-distribution problem (§6.2) and reports a uniform-row knockout beside it, which costs more than zeroing in softmax. **⚠ WEAK** on S4 and S6: they are not in the committed output. They may be stored with the LOC choices file. *Fix: G4.*
- **R2.9 Agreed and reported** (`04` Cell 7; direction agreement 0.31, Cell 14). We will say in Results that the interventions describe how attention is allocated, not how the prediction is formed.
- **R2.10 ⚠ WEAK, and the reviewer is right about the metric.** The pre-specified criterion is signed. On it, raw attention is below random order in the softmax, kernel and sigmoid models, and Integrated Gradients is the only method above zero in those three (`05` Cell 8). But the size of the change when attended hours are deleted (`softmax_s42`: −0.143 [−0.204, −0.090] against −0.028 [−0.053, −0.007] for random hours of the same model; `05` Cell 8) suggests attention does mark hours that matter, mostly hours whose removal raises predicted risk. We have not computed the unsigned version. Until we do, the paper must not say that attention "fails faithfulness"; it may say that attention carries no sign and that the attended hours are, on average, reassuring ones. *Fix: G3.*
- **R2.11 ⚠ WEAK.** None exists. *Fix: G6 (signal injection).*
- **R2.12 Agreed.** The token problem is the reason for the variable-level readout in `05`. Related work will be rebuilt around time-series interpretability. *Fix: G15.*
- **R2.13 Agreed.** We report it in those words: every head confirmed on CONF-A kept its sign on EXT with an interval excluding zero, in all ten models (`04` Cell 19; DECISIONS A30). The pre-registered EXT rule has no band; it is a same-sign replication.
- **R2.14 ⚠ WEAK.** The notebook log shows separate captures on CONF-B, and the sigmoid counts differ between folds, which argues against a shared cache. We have not compared the bands of the two VarTok screens. *Fix: G9 (no GPU).*
- **R2.16 Partly, and it helps the argument.** That attention is not needed for performance and that it does not explain the predictions in clinical terms are separate findings, and they point the same way. The question is not moot because attention models are the ones that present heatmaps. Note for accuracy: RWKV is not free of all weighting over time; its time-mixing averages past hours with weights set by each hour's key and its recency, without a query (`sepsis_core/baselines.py`, `wkv`). **⚠ WEAK** until G16 shows whether a model-agnostic explanation (Integrated Gradients) behaves alike in both models.
- **R2.15 Agreed.** It moves to a secondary section. Rung 3 was not supported and we say nothing about the theory in humans.

---

## Reviewer 3 · Statistician

**Summary.** A multi-stage observational and interventional analysis with a self-described pre-registration, five seeds per arm, control bands, equivalence tests and a hold-out structure.

**Score: 3 / 5 (major revision). Confidence: 4 / 5.**

**Major concerns**

- **R3.1 "Pre-registered" is doing too much work.** The plan sits in the authors' repository, was written after an earlier screen of the same architecture, inherits its thresholds from that screen, and has three deviations. Nosek et al. (2018) describe pre-registration as separating prediction from postdiction; where is the independent time-stamp?
- **R3.2 The seed rule is not a test.** "Exact sign test, p = 1/32" assumes independent seeds. They share the data, the analysis stays and the control network.
- **R3.3 The band is circular.** It is a percentile of a pool that contains the control networks, and E subtracts counts from those same networks.
- **R3.4 Multiplicity.** Dozens of PRESENT/ABSENT/SEED-DEPENDENT verdicts and no ranking of outcomes.
- **R3.5 Absence of evidence.** Which nulls are equivalence results (Lakens, 2017)? The softmax selectivity null is "underpowered" by the authors' own grading.
- **R3.6 Arbitrary thresholds.** A smallest effect of interest of 0.05, a τ of 0.3, margins of 0.05 and 0.01.
- **R3.7 The estimator.** Stage-1 regressions treat hour pairs as independent; I² near 1 suggests the pooled mean describes almost no individual stay.
- **R3.8 Validation-fold selection.** Tuning, stopping, checkpoint averaging and calibration all on VAL.
- **R3.9 Decisions at the noise floor.** The sigmoid arm "fails" the 0.01 non-inferiority item on VAL (−0.007 [−0.013, −0.001]) and "passes" it on CONF-B (+0.001 [−0.005, +0.008]). VarTok "passes" faithfulness while its own comprehensiveness interval includes zero.
- **R3.10 Sources of variance.** Bootstrap intervals for single-seed models ignore training variance (D'Amour et al., 2022 [confirm: PDF not in Resources]). Many analyses use one seed.
- **R3.11 Researcher degrees of freedom after the freeze.** The Track D addendum fixed at least one reading after seeing the value.
- **R3.12 Process.** The plan and the code were drafted by an AI system. Who verified the statistical code?
- **R3.13 Reproducibility.** Runs are not pinned to a commit as the plan requires; the result files are not public.

### Response to Reviewer 3

- **R3.1 ⚠ WEAK on the registry, defensible on the substance.** The plan was frozen with a sha256 stamp before any v4 attention capture and before the three reserved folds were loaded, it lists what was already known (§1), fold access is enforced in code (00 test 7), each deviation is dated against the data, and the confirmatory and external folds were each opened once (DECISIONS A24, A29, A30). It was not lodged externally. We will call it "pre-specified and frozen in a version-controlled repository" and give a deviations table. *Fix: G14 (archive the history).*
- **R3.2 Agreed.** We drop the p-value and call 5-of-5 a decision rule. **⚠ WEAK** until the stay-level bootstrap of E exists. *Fix: G8.*
- **R3.3 Partly.** The pre-registration says so itself and builds E for that reason (§5.6): a trained head above the band is not evidence unless trained counts exceed control counts by the same rule. The band also contains three surrogate-severity controls on the trained model. The rule is conservative for claiming presence and was fixed in advance. Its operating characteristics are not known. *Fix: G6, G8.*
- **R3.4 ⚠ WEAK.** There is error control within each decision (band, confirmation on a disjoint set, seed rule, Benjamini–Hochberg within sensitivity families) and none across outcomes. The plan did not rank outcomes. We will list every pre-specified verdict in one table and say this.
- **R3.5 Agreed; the grading was pre-specified** (PREREGISTRATION §8). Sigmoid selectivity: equivalent to zero. Softmax selectivity: underpowered. Rung 0: "not distinguishable from controls", with only 3–9 of 32 heads equivalent to zero. The text will use those words.
- **R3.6 Agreed.** Conventions in standardised units, fixed before the data. Stated as a limitation.
- **R3.7 Agreed, and reported as a finding.** With cluster-robust errors the median I² is 0.957, and for 88% of softmax heads whose pooled interval excludes zero the prediction interval for a new stay includes zero (`03` Cell 10). The verdict is unchanged under cluster-robust inference (Cell 11). The paper's point is exactly that a pooled association does not license reading one patient's heatmap.
- **R3.8 Answered by the untouched folds.** Softmax AUROC on EXT is 0.838–0.846 across the five seeds with calibration slope 1.06–1.09 (`04` Cell 19), and about 0.833 on CONF-B at the primary seed (`05` Cell 11), against 0.806 on VAL. Selection on VAL did not inflate the estimate. The committed EXT output shows only the two arms, and EXT is closed, so comparison models cannot be added there. **⚠ WEAK** only on that last point.
- **R3.9 Agreed.** We report both folds and draw no conclusion from the item-1 flip; the difference between arms is about −0.007 on VAL and −0.010 on EXT (mean over the five seed pairs), consistent and negligible. VarTok's "pass" on item 3 is a pass on the two relative comparisons the criterion names (above random order, above raw attention); its own comprehensiveness is +0.013 [−0.008, +0.034] on VAL. We will print that beside the word "pass".
- **R3.10 Agreed.** Confirmatory outcomes use five paired seeds; single-seed analyses will be marked in every table.
- **R3.11 Agreed and disclosed** (PREREG_ADDENDUM_TRACK_D §3a; DECISIONS C49). The reading stopped mattering once the CONF-A cell clause fired (A27).
- **R3.12 ⚠ WEAK.** The test suite covers leakage, fold access and arm matching (00, 10 of 10), and four exact identities hold to 0.0 in every model, which checks the intervention code. No second person has reviewed the regression and pooling code. *Fix: G14 (independent review, disclosure).*
- **R3.13 Partly.** Every run prints and logs its commit hash, so each result is traceable, but `REPO_REF` was `main`, not a pinned hash. Result files hold aggregates only and can be released. *Fix: G14.*

---

## Where the responses are weak, in one table

| Point | Why the response is weak | Fix | GPU |
|---|---|---|---|
| R1.1 | Onset derivation undocumented | G14 | none |
| R1.2 | No pre-recognition evaluation; no model without measurement flags | G1, G11 | none / ~25 min |
| R1.7 | Analysis sample is 39 of 800 septic | G7 | ~30 min |
| R1.8 | Natural frequency of spliced-size excursions not counted | G12 | none |
| R1.9 | Fold-to-fold drift not characterised | G10 | none |
| R1.10 | TRIPOD+AI items missing | G14 | none |
| R1.12, R2.16 | RWKV beats the Transformer; compared on VAL only | G16 | ~45 min |
| R2.1, R2.12 | No related-work search | G15 | none |
| R2.3 | One control seed sets the band | G2 | ~30 min |
| R2.6 | Sigmoid arm trained without recommended stabilisers | limitation | n/a |
| R2.7 | Interchange analysis cannot discriminate | G5 | none |
| R2.8 | S4 and S6 not reported | G4 | none or ~15 min |
| R2.10 | Signed deletion metric penalises unsigned attention | G3 | none or ~25 min |
| R2.11 | No positive control | G6 | none or ~20 min |
| R2.14 | Identical VarTok E on two folds unexplained | G9 | none |
| R3.1 | No external registry | G14 | none |
| R3.2, R3.3 | E has no known sampling distribution | G8 | ~20 min |
| R3.4 | No multiplicity control across outcomes | limitation | n/a |
| R3.8 | Comparison models not on EXT; EXT closed | limitation | n/a |
| R3.12 | No independent review of the statistical code | G14 | none |

## What each reviewer would need to move

- **Reviewer 1** moves to borderline with G1 (pre-recognition AUROC), G14 (cohort definition, Table 1, ethics statement) and a title and abstract that make no clinical promise. They will not go higher without a clinician co-author.
- **Reviewer 2** moves to weak accept with G2, G3, G5 and G6 done and the paper reframed as described in the memo: one negative result, descriptive intervention findings, no normaliser headline, interchange analysis demoted. G3 matters most: if the unsigned deletion effect of attention is clearly above random, the paper's message becomes sharper and more interesting ("attention marks influential hours and tells you nothing about direction or severity").
- **Reviewer 3** moves to accept with minor revisions with G8, a deviations table, the archive and the graded wording for every null.

## References named in this file

In `Resources/`, read: Jain & Wallace 2019; Kamran et al. 2024; Lakens 2017; Nosek et al. 2018; Ramapuram et al. 2025; Sutter et al. 2025; Wong et al. 2021.

**[confirm: PDF not in Resources]** (read online; add the PDF): Collins et al. 2024 (TRIPOD+AI); D'Amour et al. 2022; Ismail et al. 2020; Jacovi & Goldberg 2020; Serrano & Smith 2019.

**[confirm: not read]**: Hase, Xie & Bansal 2021.
