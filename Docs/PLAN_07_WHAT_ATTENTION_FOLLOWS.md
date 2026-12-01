# Plan for notebook 07: what does attention follow? (exploratory)

**Status:** written 2026-12-01, before `07_what_attention_follows.ipynb` has run on any data. Commit this file before the first run: Cell 2 of the notebook refuses to run without it and saves its sha256 in `reports/07_summary.json`. If anything here changes after the first full run, add a dated entry under "Changes" at the end with the reason, and report results under both versions.

**Standing:** exploratory in the sense of `PREREGISTRATION.md` §0.4 and §12. Nothing here changes a pre-registered verdict of 03, 04 or 05. FIT and VAL only; LOC, CONF-A, CONF-B and EXT are closed and are not loaded.

## 1 · Why

- 03 and 04: softmax attention does not follow SOFA beyond untrained and label-shuffled networks (E −8, −7, −8, −8, −8; no severity-selective redistribution under intervention).
- 03: the model depends on attention (zeroing it costs 0.13–0.16 AUROC).
- 05: deleting the most-attended hours **raises** predicted risk (softmax_s42: −0.143 [−0.204, −0.090] against −0.028 for random hours).

So attention is used, but we do not know for what. Notebook 07 tries to name it, says at which level the pattern arises (architecture, inputs, or sepsis labels), and gives the follow-up paper a concrete target to manipulate.

## 2 · Fixed lists

**Models.** `softmax_s{42,1042,2042,3042,4042}` and `sigmoid_s{…}` (soup, `best.pt`). **Controls:** each model's `init.pt` (same network at step 0) and the arm's `*_shuf_v3` network (v3 protocol, auxiliary head on). The budget-matched and aux-off controls and the kernel arms are not used.

**Main sample.** v3's DISCOVERY (800) and SCREEN (800) VAL stays, loaded by ID, and the same analysed (t, j) pairs as 03 (24 query hours per stay at window position ≥ 8, same random stream).

**Dependent variable.** clr = z_tj − mean over i ≤ t of z_ti: the pre-normaliser logit centred within its query row. The normaliser cancels, so it is the same quantity in both arms (03's cross-arm DV). The sigmoid arm's 03 primary DV (uncentred log-weight) is not used: the question here is *where within the row* attention goes.

**The nine properties of key hour j** (query hour t). All are built from what the model reads, except severity, which is analysis-only as in 03.

| # | Name | Definition | Family |
|---|---|---|---|
| 1 | recency | log(t − j + 1) | time |
| 2 | first_hour | j is the first hour of the window (the ICU admission hour for 96% of stays) | time |
| 3 | current_hour | j = t | time |
| 4 | density | share of the 36 variables measured at j | measurement |
| 5 | lab_draw | any of the 20 lab variables (chemistry or haematology) measured at j | measurement |
| 6 | staleness | mean over the 14 core variables of log(1 + hours since last measured) | measurement |
| 7 | abnormality | mean over the 14 core variables of the absolute forward-filled z-score (03's "deviation", not residualised) | physiology |
| 8 | change | mean over the 14 core variables of the absolute hour-on-hour change in forward-filled z-score | physiology |
| 9 | severity | SOFA total, forward-filled as in 03 | severity |

Core variables = `config.ENG_CORE` (HR, O2Sat, Temp, SBP, MAP, DBP, Resp, Lactate, WBC, Creatinine, Platelets, Bilirubin_total, BUN, GCS).

**Variable groups** (36): vitals (HR, O2Sat, Temp, SBP, MAP, DBP, Resp); blood gas / ventilation (EtCO2, BaseExcess, FiO2, pH, PaCO2, SaO2, PF_ratio); chemistry (HCO3, AST, BUN, Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium, Phosphate, Potassium, Bilirubin_total); haematology (Hct, Hgb, PTT, WBC, Fibrinogen, Platelets); neuro / urine (GCS, UrineOut_mL). Lab variables = chemistry + haematology.

## 3 · Questions and methods

### Q1–Q3 · Time, measurement, change: one joint screen

Per stay and head: regress the clr at the analysed pairs on all nine properties at once, with both sides centred within each query row (query fixed effects) and standardised within the stay. Report every coefficient with its OLS standard error (as v3). Pool each coefficient across stays per head with DerSimonian–Laird (`correlational.dl_meta`, unchanged).

Head rule (v3, unchanged): a head passes on DISCOVERY if |b| > max(band, 0.05) and both CIs exclude 0. It is confirmed on SCREEN if it has the same sign, |b| > 0.05 and a CI excluding 0.

Three bands per property, each the 95th percentile of |pooled b| over all 32 heads of its members:

- **both:** untrained + label-shuffled. This is the 03 rule and gives E = trained heads − max(control heads).
- **untrained:** untrained network only.
- **shuffled:** label-shuffled network only.

For the six hour-level properties, every band also includes the trained model refitted with those properties circularly shifted within the window (03's circular-shift surrogate, offset drawn per stay with a fixed seed). Seed rule `PREREGISTRATION.md` 5.6 for each band: PRESENT = E > 0 in 5 of 5 seeds; ABSENT = E ≤ 0 in at least 4 of 5.

3.1 · **Collinearity.** The pooled within-row correlation matrix and the variance inflation factors are printed before any result. If two properties have VIF > 10, their coefficients are read together and neither gets a claim on its own.

Shown beside the screen (descriptive):

- **Variance explained:** the within-row R² of the nine properties and the unique ΔR² of each family, per head, averaged over stays and heads.
- **Fingerprint:** (attention-weighted mean of a property − its plain mean over the visible hours) ÷ its SD over the visible hours, per query row, averaged. The weight on the first hour, the current hour and the last 6 hours is shown as a multiple of its uniform share.

### Q4 · Reassurance: unsigned deletion, and deletion by property

Readouts: the first 300 VAL readouts of 05 (`explain.sample_points`, seed SEED + 500), so 05's numbers are reproduced as a check. On the t+6 logit, set the top 20% of hours to "not measured". Rankings:

- raw attention (last layer, mean of heads, as 05)
- Integrated Gradients (as 05)
- random order (seed SEED + 77, as 05)
- seven property rankings: density, lab draw, freshness (= −staleness), recency, abnormality, normality (= −abnormality), severity. Ties are broken at random with a fixed seed.

Report the signed change (comprehensiveness, as 05) and its absolute value, seeds pooled per readout, with a subject-level bootstrap CI. Also report each ranking minus random order and the share of readouts in which deleting the most-attended hours raises the risk.

### Q5 · Which variables

For each variable: (share of attention-weighted hours in which it was measured) − (its share among the visible hours), in percentage points, over query rows in which it was measured in some but not all visible hours. Trained minus the larger of the two control networks. Also the value lift of |z|. Descriptive: top 10, the 5 most avoided, and in how many seeds each is in the top 10.

### Q6 · Agreement

On the Q4 readouts, per readout, compare raw attention with:

- IG and |IG|
- each property

using the Spearman correlation and the top-20% overlap against chance. Also show what the top-20% hours of attention, of IG and of |IG| look like on each property (SD units).

### Q7 · Septic patients

Every septic VAL stay that meets the screen's eligibility (≥ 24 h before onset, SOFA varies), with its count reported. Split by subject into DISCOVERY / SCREEN (`correlational.draw_splits`, seed SEED + 707). Matched non-septic sample: equal number per window-length tertile (seeds SEED + 708, SEED + 709). The full Q1–Q3 screen with the same controls is run on each sample. In septic stays the last 7 hours of the window are added as query hours. The fingerprint is shown separately for query hours ≤ 6 h before onset and earlier hours. Fewer than 200 eligible septic stays = **underpowered**, reported descriptively.

### Q8 · Intervention: does attention follow the act of measuring, or the values?

Pairs on VAL (seeds SEED + 801 / 802), 1,000 per kind, at most 2 per stay. Hour k ≥ 3 and readout t drawn in [max(8, k + 6), end of window], as in 04.

- **insert pairs:** no lab variable measured at k, and at least 5 lab variables have an earlier value in the stay (those are inserted).
- **value pairs:** at least 5 lab variables measured at k.

Conditions:

- **FLAG (primary):** the inserted variables are marked measured at hour k, with value = the model's own decayed imputation at k. The continuous pathway of the embedding is unchanged; only the missingness pathway (mask, decay) changes.
- **CARRY:** the same, with value = the last measured value.
- **CARRY, raw input (S0):** CARRY as real input, with time-since-measurement recomputed for later hours.
- **VALUE:** the measured lab values at k moved 1 SD further from the FIT mean, in the direction they already deviate; mask unchanged.

FLAG, CARRY and VALUE replace only the embedding of hour k (site S1 of 04).

Statistic per head: shift = (Δz_tk − mean over j ≤ t of Δz_tj) ÷ SD of the base row's logits. This is the change of hour k's row-centred logit; + means attention moves toward hour k. Discovery on subject-hash half 0, confirmation on half 1, with 04's rules (`causal.passes`, `causal.confirms`), the same three bands (untrained, shuffled, both; no surrogate) and the seed rule. Also reported: the change in the t+6 logit.

## 4 · Reading rules (fixed now)

**Levels** for each property and each condition, from the three seed-rule verdicts:

- **L2** · "both" PRESENT: *attention follows X beyond untrained and label-shuffled networks; the pattern needs the sepsis labels.*
- **L1** · "untrained" PRESENT, "both" not: *attention learns to follow X from the inputs; a network trained on shuffled labels (with the forecasting auxiliary task) learns the same, so it is not specific to sepsis.*
- **L1b** · "shuffled" PRESENT only: *already present at initialisation; training on real labels keeps it, training on shuffled labels loses it.* Reported, no claim.
- **L0** · ABSENT against both: *not followed more than by the control networks.* The fingerprint may still show that trained attention leans that way; then say "as much as an untrained network does".
- Anything else: *unresolved (seed-dependent)*.

**Direction:** from the confirmed heads (majority sign, "mixed" if neither sign has twice the other), otherwise from the mean coefficient over heads if it has the same sign in at least 4 of 5 seeds.

**Sink (descriptive, Table 7.3).** If the trained softmax first-hour weight is ≥ 2× its uniform share (mean over heads and seeds) and the trained sigmoid value is lower: *softmax attention parks weight on the first hour of the window, consistent with an attention sink* [1]; *the sigmoid arm, whose rows need not sum to 1, does so less, in line with* [2]. The level of the first_hour row in Table 7.1 says whether this is learned (L1/L2) or architectural (L0, L1b).

**Severity** is in the joint model as a covariate. Its verdict there is reported but does not replace 03's pre-registered verdict.

**Q4.** If the CI of (|attention| − |random|) lies above 0: *attention marks hours that matter, without telling the direction.* Otherwise: *attention does not mark influential hours better than chance.* If a property ranking's signed effect has a CI overlapping attention's and excluding random's: *deleting the hours attention prefers acts like deleting [property] hours.*

**Q6.** If ρ(attention, |IG|) > ρ(attention, IG) with non-overlapping CIs: *attention tracks the size of an hour's influence, not its sign.*

**Q8.**

- FLAG at level ≥ L1 with heads mostly toward k: *attention moves toward an hour when a lab test is recorded there, even when the test brings no new value. Attention follows the act of measurement* (clinician behaviour, informative missingness).
- VALUE at level ≥ L1 with FLAG L0: *attention follows the values, not the act of measuring.*
- Both: both. Neither: *neither manipulation moves attention beyond the control networks.*
- If the FLAG Δ t+6 logit CI excludes 0: *a recorded lab draw alone changes the predicted risk* (sign as found).
- Context for the measurement reading: in EHR data the presence and timing of a lab test carry information beyond its result [3].

**Headline.** Built mechanically by `follow.headline` from these rules and printed in Cell 12. The paper's wording starts from it.

## 5 · Constants

300 readouts; 1,000 pairs per kind; VALUE shift 1.0 SD; at least 5 lab variables per pair; at least 200 septic stays; 7 added query hours. SESOI 0.05, band quantile P95, `CORR_*` and `CAUSAL_*` constants and the five seeds as in `config.py`. Smoke mode: 2 seeds, 40 readouts, 60 pairs, drawn stays (no claim).

## 6 · What 07 does not do

- No training, no reserved fold, no change to any pre-registered verdict.
- No correction for multiple properties: the 5-of-5 seed rule and the DISCOVERY → SCREEN confirmation are the filters. Every result is labelled exploratory.
- No clinical claim.
- No RWKV analysis (G16 stays separate).

VAL has been used for model selection and for 03 and 05. 07's results are therefore hypotheses with an internal, subject-disjoint replication, not a confirmation on untouched data. The paper says so.

## 7 · What the follow-up paper would test

If 07 names a property at level L1 or L2:

- **Remove it:** retrain with that channel neutralised (for measurement: masks and time-since-measurement fixed, G11) and see where attention goes and what AUROC does.
- **Force it:** add an attention prior or supervision toward the property (or toward severity) and measure the cost in AUROC and the change in faithfulness.
- **Decouple it:** build counterfactual test sets in which the property is broken (e.g. lab timing shuffled within stays, values kept) and measure the drop.

07 only names the target; these are not run here.

## 8 · Cost

About 1.5 hours on the L4 used for 03 (from 03's capture times): screens about 25 min, septic about 15 min, deletion about 20 min, intervention about 20 min. Every stage caches per model on Drive, so a disconnect loses at most one model.

## References (read and verified 2026-12-01)

1. Xiao G, Tian Y, Chen B, Han S, Lewis M. Efficient streaming language models with attention sinks. ICLR 2024. arXiv:2309.17453.
2. Gu X, Pang T, Du C, Liu Q, Zhang F, Du C, Wang Y, Lin M. When attention sink emerges in language models: an empirical view. ICLR 2025. arXiv:2410.10781.
3. Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. BMJ 2018;361:k1479. doi:10.1136/bmj.k1479.

## Changes

(none)
