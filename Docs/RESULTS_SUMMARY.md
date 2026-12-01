# Results summary: every experiment to 25 November 2026 (updated 1 December: S4/S6 found in the LOC output)

All numbers come from the committed Colab outputs of notebooks `00`–`06`. AUROC is the mean over the three horizons (t+1, t+3, t+6) unless stated. VAL = validation fold (used for tuning); EXT = untouched test fold, opened once. CIs are 95% stay- or subject-level bootstrap intervals.

## 0 · Tests (`00_core_tests`)

| Check | Result |
|---|---|
| 10 tests on synthetic data (leakage, coverage, arm matching, softmax path identical to v3, sigmoid at initialisation, layer-1 placebo, forbidden columns and folds, balancing on FIT only, training, MLflow) | **10 / 10 pass** |
| Same 10 tests on real FIT/VAL | **10 / 10 pass** |

## 1 · Cohort

| | Value |
|---|---|
| MIMIC-IV stays / patients / hourly rows | 74,704 / 56,075 / 3,966,669 |
| Positive rows | 1.15% |
| Septic stays | 11,731; 65.3% with onset before hour 12, 51.3% before hour 4 |
| Training (FIT) / validation (VAL) stays | 45,685 / 8,174 |
| Subjects per fold | FIT 33,057 · VAL 5,880 · LOC 6,340 · CONF-A 4,060 · CONF-B 4,167 · EXT 2,571 |
| Stays scored from ICU hour 1 (last-168-hour window) | 96.0% |

## 2 · Lecturer track (`01`, seed 42, VAL)

**Architecture and the ICU-hour input**

| Model | AUROC [95% CI] | AUPRC lift |
|---|---|---|
| Our Transformer (NAVI) | 0.806 [0.789, 0.821] | ×5.8 |
| KA-Transformer, our protocol | 0.807 [0.793, 0.821] | ×5.4 |
| LightGBM (+ICU hour) | 0.766 [0.753, 0.784] | ×3.5 |

| Comparison | Difference [95% CI] |
|---|---|
| Ours − KA | −0.001 [−0.008, +0.006], no difference |
| Ours − LightGBM | +0.040 [+0.027, +0.051] |
| Explicit ICU-hour input, our Transformer | +0.0004 [−0.003, +0.004], no difference |
| LightGBM with the hour readable vs time-blind | +0.003 [−0.003, +0.009], no difference |

**Class balancing (balanced − unbalanced)**

| Model | Difference [95% CI] |
|---|---|
| Our Transformer, oversampling | **−0.018** [−0.027, −0.009] |
| KA-Transformer, oversampling | **−0.018** [−0.024, −0.011] |
| LightGBM, SMOTE | −0.005 [−0.011, +0.001] |

Balancing never helped.

**At a decision threshold** (F1-optimal, cross-fitted): sensitivity 10–21%, precision 6–9%, accuracy 0.96–0.98, which is below the 0.989–0.991 of always predicting "no sepsis".

**By ICU hour** (t+6, our Transformer): 0.66 (hours 1–6), 0.67 (7–12), 0.72 (13–24), 0.77 (25–48), 0.87 (49–168), 0.94 (169+). In hours 1–6: early-onset stays (recognition) 0.69; late-onset stays (prediction) 0.64.

## 3 · Cross-cohort, PhysioNet 2019 (`01b`, reduced 33-feature models)

| | Value |
|---|---|
| Set A (Beth Israel, same hospital as MIMIC) / set B (Emory) | 20,336 / 20,000 patients |
| Cost of dropping GCS, urine output, PF ratio (MIMIC VAL) | softmax −0.012, sigmoid −0.019, KA −0.011 |

| Direction (softmax, matched stratum) | AUROC |
|---|---|
| MIMIC → set A | 0.700 [0.688, 0.715] |
| MIMIC → set B | 0.691 [0.675, 0.706] |
| PhysioNet A+B → MIMIC VAL | 0.653 [0.632, 0.675] |
| Set A → set B | 0.796 |
| Set B → set A | 0.775 |

- **Calibration on external data:** slope 0.70–0.73, calibration-in-the-large −1.0 to −1.4.
- **Shortcut check:** ICU hour alone predicts the PhysioNet label (AUROC 0.66 on A, 0.69 on B) but not MIMIC's (0.48). Measurement density alone: 0.50–0.55 everywhere.
- **Reading:** set A drops as much as set B, so the shift comes mainly from cohort and label construction, not from the hospital.

## 4 · Arms training (`02`, VAL)

| Arm (5 seeds) | Soup AUROC | Best single epoch | Gate |
|---|---|---|---|
| Softmax | **0.8056 ± 0.0032** | 0.7998 | Pass: +0.030 / +0.042 / +0.048 over LightGBM; AUPRC ×5.7–5.9 |
| Sigmoid | 0.7985 ± 0.0047 | 0.7915 | Pass: +0.022 / +0.033 / +0.044; AUPRC ×5.1–5.2 |
| Kernel (exploratory) | 0.8051 ± 0.0016 (3 seeds) | | |

- **Sigmoid − softmax, paired:** mean −0.0071 (SD 0.0038); sigmoid behind in 5 of 5 seeds.
- **Warmup control:** −0.0007 to +0.0010; warmup doesn't explain the gap.
- **Shuffled-label controls:** AUROC 0.47–0.53, so nothing leaks through the pipeline.
- **Balanced arms:** softmax −0.018, sigmoid −0.019.

## 5 · Correlational test: does attention follow SOFA? (`03`, VAL)

**Main screen** (excess E = trained heads beyond the control band − control network heads; PRESENT needs E > 0 in 5 of 5 seeds)

| Arm | Variable | E per seed | Verdict |
|---|---|---|---|
| **Softmax** | centred log-attention | −8, −7, −8, −8, −8 | **ABSENT** |
| Softmax | norm-weighted attention | −8, −7, −8, −8, −8 | ABSENT |
| Sigmoid | log-attention (uncentred) | 3, 2, 5, 4, 7 | PRESENT |
| Sigmoid | centred (shared with softmax) | −4, −3, −1, 3, 4 | SEED-DEPENDENT |

- **Softmax with other controls:** ABSENT with the budget-matched control and with the auxiliary-task-free control, so the broad reading holds: nothing beyond architecture and inputs.
- **Robust to checkpoint choice:** the best single epoch gives the same verdicts.
- **Hardest fact:** the label-shuffled control network shows 7–8 passing heads; trained softmax shows 0 in every seed.

**Does the model use attention?**

| Arm | Attention zeroed | Uniform rows, same total |
|---|---|---|
| Softmax | **−0.13 to −0.16** AUROC | −0.16 to −0.18 |
| Sigmoid | −0.08 to −0.10 | −0.01 to −0.02 in 4 seeds (−0.07 in one) |

- **Sigmoid "alive"** in 5 of 5 seeds. Its total attention per layer is 0.36–0.68 and changes with how sick the window is.
- **Heterogeneity:** median I² 0.96 (cluster-robust). For 88% of softmax heads, the 95% prediction interval for a new stay includes zero.
- **Sensitivity analyses:** each SOFA component and the change in SOFA give at most 1 softmax head beyond the threshold.
- **Exploratory, PhysioNet set B (one seed):** same direction as MIMIC (softmax E −7, sigmoid +3).

## 6 · Causal test: interventions (`04`, LOC → CONF-A)

2,000 matched pairs per part. Exact checks E1–E4 = 0.0 in every model.

| Quantity (CONF-A, 5 seeds) | Softmax | Sigmoid |
|---|---|---|
| Direct effect on the spliced hour | PRESENT (E 15–20) | PRESENT (E 8–18) |
| Common shift on other hours (negative) | PRESENT (E 8–13) | PRESENT (E 2–5) |
| **Severity-selective slope** | **0 heads, ABSENT** (underpowered) | **0 heads, ABSENT** (equivalent to zero) |
| Arousal slope | ABSENT | SEED-DEPENDENT |
| Placebo index | ABSENT | ABSENT |

- **Sigmoid budget:** κ between −0.15 and +0.05, every CI inside ±0.25. Its gates act independently; it learned no budget.
- **High-level models:** none supported. M0 below its floor (−0.037 at seed 42); M1 over M0 in 3 of 5 seeds only.
- **DAS:** not run, by the pre-registered gate.
- **Four-outcome cell:** softmax Absent / sigmoid Present, read as a different gating solution, not a floor effect.
- **Effect on the prediction:** the splice moves the t+1 logit by only −0.084 SD.
- **Logit sites (LOC, seed 42; found in the LOC-stage output):** adding +2 to one hour's attention logit (S4) moves the t+1 logit by at most 0.006 SD in softmax (untrained network: 0.016) and 0.021 SD in sigmoid. In softmax the other weights of the row drop by 0.11–0.14; in sigmoid they don't move at all (independent gates). No single hour's attention drives the prediction.

## 7 · Alternative explanation layers (`05`, VAL → CONF-B)

| Candidate | AUROC vs softmax, VAL / CONF-B | Sanity vs controls | Deletion test | Seed stability (≥ 0.785 needed) | Result |
|---|---|---|---|---|---|
| VarTok (exact additive readout) | −0.006 / **−0.011** (fails) | E 1, 0, −1, 2, 1, seed-dependent | Pass (+0.047 over random) | 0.563 | **Fail** |
| Kernel attention | −0.002 / −0.0004 | ABSENT | Fail | 0.726 | **Fail** (nominal winner, 0 of 3) |
| Sigmoid attention | −0.007 (fails) / +0.001 | PRESENT on both folds | Fail | 0.631 | **Fail** |

- **No candidate passed the scorecard on both folds.**
- **Deletion, softmax raw attention** (seed 42): removing the most-attended hours changes the logit by **−0.143** [−0.204, −0.090], against −0.028 for random hours. On average the prediction rises.
- **Integrated Gradients** is the only explanation method with positive comprehensiveness in the softmax, kernel and sigmoid models.
- **VarTok's top variables** (descriptive): MAP, SBP, O2Sat, HR, DBP, Resp.

## 8 · Final test on untouched data (`04` EXT, opened once)

| | Softmax (5 seeds) | Sigmoid (5 seeds) |
|---|---|---|
| AUROC | **0.838–0.846** | 0.826–0.837 |
| Calibration slope | 1.06–1.08 | 1.08–1.09 |
| AUPRC lift | ×7.4–9.1 | ×5.4–8.2 |

- **Causal effects:** every head confirmed on CONF-A kept its sign on EXT, in all 10 models. This is a same-sign replication; the plan had no control band for EXT.
- **CONF-B, softmax seed 42:** about 0.833.

## 9 · Architecture benchmark (`06`, VAL, 3 seeds per baseline)

| Model | Parameters | AUROC (3-seed mean ± SD) | Seed-42 difference from our Transformer [95% CI] |
|---|---|---|---|
| Our Transformer | 24.3 M | 0.806 (5 seeds, `02`) | reference |
| **RWKV** | 13.7 M | **0.816 ± 0.002** | **+0.010 [+0.005, +0.017]**, ahead in 3/3 seeds |
| KA-Transformer | 12.6 M | 0.807 (seed 42) | +0.001 [−0.006, +0.008] |
| LSTM | 4.3 M | 0.774 ± 0.005 | −0.027 [−0.041, −0.015] |
| GRU-D | 0.9 M | 0.766 ± 0.004 | −0.038 [−0.049, −0.026] |
| LightGBM | n/a | 0.766 (seed 42) | −0.040 [−0.051, −0.027] |

- **Learning rates chosen on VAL:** GRU-D 1e-3, LSTM 3e-4, RWKV 3e-4. Our Transformer had 30 Optuna trials; the baselines had 3 learning rates each.
- **AUPRC at t+6:** RWKV 0.065, our Transformer 0.052.
- **By ICU hour:** RWKV is no better in hours 1–6 (0.662 vs 0.660); it leads after hour 168 (0.960 vs 0.939).

## 10 · What it adds up to

1. **Competitive under a strict protocol.** 0.84 on untouched data. Beats LightGBM, GRU-D and LSTM; level with KA; RWKV slightly better.
2. **Attention matters to the model but doesn't follow SOFA severity** beyond untrained and label-shuffled networks. Confirmed by intervention: no severity-selective redistribution in any of 10 models.
3. **The most-attended hours tend to be reassuring ones** (removing them raises predicted risk).
4. **No alternative explanation layer fixed it.**
5. **Doesn't transport to PhysioNet** (0.69–0.70), mainly because of how the two datasets build their cohorts and labels.

## 11 · Not yet run

The must-do checks from `GAP_PLAN.md`:

- G1: AUROC on hours before suspicion of infection
- G3: unsigned deletion test (built into notebook 07)
- G9: compare the two VarTok bands
- G10: extra tables

And the planned "what does attention follow?" step: seven questions plus one causal check.
