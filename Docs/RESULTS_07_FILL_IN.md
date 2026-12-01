# Notebook 07 results: fill-in sheet (exploratory)

**How to use.** Run `07_what_attention_follows.ipynb`. Cell 12 prints every table below already filled, in this order, and saves them as `reports/07/07_tables.md`. Copy the numbers into the blanks (`___`). Under each table, keep the sentence whose condition matches; delete the others. These sentences are the reading rules of `Docs/PLAN_07_WHAT_ATTENTION_FOLLOWS.md` §4, fixed before the run.

Every result here is **exploratory**, on VAL, with an internal subject-disjoint replication (DISCOVERY → SCREEN, or half 0 → half 1). It does not change any pre-registered verdict of 03–05.

## 7.0 · Before reading anything: the checks

| Check | Value | OK if |
|---|---|---|
| Analysed (t, j) pairs / stays | ___ / 1,600 | 1,600 stays (v3's DISCOVERY + SCREEN) |
| Largest within-row correlation between two properties | ___ (pair: ___) | below 0.9 |
| Properties with VIF > 10 | ___ | none. Otherwise read that pair together and make no claim on either alone |
| Cell 8 CHECK line: softmax_s42 raw attention, 05 vs 07 | −0.1434 vs ___ | agree to ~0.001 |
| Cell 8 CHECK line: random order, 05 vs 07 | −0.0281 vs ___ | agree to ~0.001 |
| Cell 8 CHECK line: IG, 05 vs 07 | +0.0859 vs ___ | agree to ~0.01 |
| Septic stays eligible | ___ | ≥ 200 (else Table 7.7 is descriptive only) |
| Insert / value pairs | ___ / ___ | close to 1,000 each |

If the CHECK line disagrees, stop and send me the output. The readouts are not the same as 05's and Tables 7.5–7.6 cannot be compared with 05.

## 7.1 · What does attention follow? (head screen, 5 seeds)

E = trained heads passing − max(control heads passing), per seed. PRESENT = E > 0 in 5 of 5 seeds; ABSENT = E ≤ 0 in at least 4 of 5.

**7.1a · Softmax**

| Property | E per seed, both controls | Verdict | vs untrained only | vs shuffled only | Level | Direction | Median abs(b): trained / untrained / shuffled |
|---|---|---|---|---|---|---|---|
| recency | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| first_hour | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| current_hour | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| density | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| lab_draw | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| staleness | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| abnormality | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| change | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| severity | ___ | ___ | ___ | ___ | ___ | ___ | ___ |

**7.1b · Sigmoid:** same table.

**Reading, per property** (copy the level printed by the notebook):

- **L2:** "Attention follows ___ (toward ___) beyond both untrained and label-shuffled networks in 5 of 5 seeds. The pattern needs the sepsis labels."
- **L1:** "Attention learns to follow ___ (toward ___): beyond the untrained network in 5 of 5 seeds, but a network trained on shuffled labels learns the same. It is a property of learning these inputs (the forecasting auxiliary task is enough), not of sepsis."
- **L1b:** "Already present at initialisation; no claim."
- **L0:** "Not followed more than by the control networks." If the fingerprint (7.3) still shows a lean: "trained attention leans toward ___, but no more than an untrained network does."
- **Severity row:** "In the joint model, severity is ___. This is exploratory and does not replace 03's pre-registered verdict (softmax ABSENT)."

## 7.2 · How much of attention these properties explain

Unique ΔR² = the share of within-row variation of the attention logits that a family explains on its own. Mean over heads and seeds.

| Family | Softmax trained | Untrained | Shuffled | Sigmoid trained | Untrained | Shuffled |
|---|---|---|---|---|---|---|
| time (recency, first hour, current hour) | ___ | ___ | ___ | ___ | ___ | ___ |
| measurement (density, lab draw, staleness) | ___ | ___ | ___ | ___ | ___ | ___ |
| physiology (abnormality, change) | ___ | ___ | ___ | ___ | ___ | ___ |
| severity | ___ | ___ | ___ | ___ | ___ | ___ |
| all nine together (R²) | ___ | ___ | ___ | ___ | ___ | ___ |

**Reading:**

- "The nine properties explain ___% of the within-row variation of trained softmax attention (untrained network: ___%). The largest unique share is ___ (___)."
- If all nine together explain < 0.10: "Most of what attention does is not captured by these nine properties. They describe a small, consistent part of it."

## 7.3 · Attention fingerprint: attended hours vs the average visible hour

Rows 1–9: lift in within-row SD units (+ = attended hours have more of the property). Last three rows: weight on that hour or block divided by its uniform share (1 = no preference). Trained = mean (range) over seeds.

| Property | Softmax trained | Untrained | Shuffled | Sigmoid trained | Untrained | Shuffled |
|---|---|---|---|---|---|---|
| recency | ___ (___ to ___) | ___ | ___ | ___ | ___ | ___ |
| first_hour | ___ | ___ | ___ | ___ | ___ | ___ |
| current_hour | ___ | ___ | ___ | ___ | ___ | ___ |
| density | ___ | ___ | ___ | ___ | ___ | ___ |
| lab_draw | ___ | ___ | ___ | ___ | ___ | ___ |
| staleness | ___ | ___ | ___ | ___ | ___ | ___ |
| abnormality | ___ | ___ | ___ | ___ | ___ | ___ |
| change | ___ | ___ | ___ | ___ | ___ | ___ |
| severity | ___ | ___ | ___ | ___ | ___ | ___ |
| first hour, × uniform | ___ | ___ | ___ | ___ | ___ | ___ |
| current hour, × uniform | ___ | ___ | ___ | ___ | ___ | ___ |
| last 6 hours, × uniform | ___ | ___ | ___ | ___ | ___ | ___ |

**Reading:**

- **Sink** (rule fixed in PLAN_07 §4). If the softmax first hour is ≥ 2× uniform and the sigmoid first hour is lower: "Softmax attention parks weight on the first hour of the window (___× its uniform share; sigmoid ___×). This is consistent with an attention sink, first described in language models (Xiao et al., 2024). Gu et al. (2025) report that sinks do not emerge when softmax is replaced by sigmoid attention without normalisation, which matches the lower value in our sigmoid arm." Then say whether it is learned: level of the first_hour row in Table 7.1.
- **Recency.** If the last 6 hours are > 1.5× uniform: "___% more weight on the last six hours than a uniform spread."
- **Reassurance.** If abnormality lift < 0 in trained and ≥ 0 in the controls: "Attended hours are more normal than the average visible hour (lift ___), which fits the deletion result that removing them raises the predicted risk (05)."

## 7.4 · Which variables

Excess = (share of attention-weighted hours in which the variable was measured) − (its share among the visible hours), trained minus the larger control, in percentage points. Mean over seeds.

| Rank | Variable | Group | Softmax excess (pp) | Seeds in top 10 | Sigmoid excess (pp) | Seeds in top 10 |
|---|---|---|---|---|---|---|
| 1 | ___ | ___ | ___ | ___/5 | ___ | ___/5 |
| 2 | ___ | ___ | ___ | ___/5 | ___ | ___/5 |
| 3 | ___ | ___ | ___ | ___/5 | ___ | ___/5 |
| … (to 10) | | | | | | |
| Most avoided | ___ | ___ | ___ | | ___ | |

(The notebook prints one table per arm with these columns plus the trained share, the value lift and the number of query rows behind each estimate.)

**Reading:**

- If the top 5 are mostly one group, in ≥ 4/5 seeds: "Attention prefers hours in which ___ were measured (top variables: ___, ___, ___)."
- If the ranks change across seeds: "No stable variable preference."
- Variables with few query rows (< 1,000) are reported but not named in the text.

## 7.5 · Deletion with rankings built from each property

t+6 logit; top 20% of hours set to "not measured"; 05's 300 VAL readouts; seeds pooled per readout; 95% CI over subjects. **Signed: negative = the predicted risk rose.**

| Ranking | Softmax signed | Softmax unsigned | Unsigned − random | Sigmoid signed | Sigmoid unsigned | Unsigned − random |
|---|---|---|---|---|---|---|
| raw attention | ___ [___, ___] | ___ | ___ [___, ___] | ___ | ___ | ___ |
| integrated gradients | ___ | ___ | ___ | ___ | ___ | ___ |
| random | ___ | ___ | reference | ___ | ___ | reference |
| density | ___ | ___ | ___ | ___ | ___ | ___ |
| lab_draw | ___ | ___ | ___ | ___ | ___ | ___ |
| freshness | ___ | ___ | ___ | ___ | ___ | ___ |
| recency | ___ | ___ | ___ | ___ | ___ | ___ |
| abnormality | ___ | ___ | ___ | ___ | ___ | ___ |
| normality | ___ | ___ | ___ | ___ | ___ | ___ |
| severity | ___ | ___ | ___ | ___ | ___ | ___ |

Share of readouts in which deleting the most-attended hours raises the risk: softmax ___ [___, ___]; sigmoid ___ [___, ___].

**Reading:**

- If the attention "unsigned − random" CI lies above 0: "Attention marks hours that matter: deleting them moves the prediction more than deleting random hours (___ vs ___). It does not tell the direction: in ___% of readouts the risk rose."
- Otherwise: "Attention does not mark influential hours better than chance."
- **Matching property:** if a property ranking's signed CI overlaps attention's and excludes random: "Deleting the hours attention prefers acts like deleting ___ hours (___ vs ___)." The likely candidates are recency, freshness and normality.

## 7.6 · Does attention point at the same hours as IG, or as a property?

Per-readout Spearman ρ between raw attention and each column; top-20% overlap minus chance.

| Compared with | Softmax ρ | Overlap − chance | Overlap ÷ chance | Sigmoid ρ | Overlap − chance | Overlap ÷ chance |
|---|---|---|---|---|---|---|
| integrated gradients | ___ | ___ | ___ | ___ | ___ | ___ |
| abs(IG) | ___ | ___ | ___ | ___ | ___ | ___ |
| density | ___ | ___ | ___ | ___ | ___ | ___ |
| lab_draw | ___ | ___ | ___ | ___ | ___ | ___ |
| freshness | ___ | ___ | ___ | ___ | ___ | ___ |
| recency | ___ | ___ | ___ | ___ | ___ | ___ |
| abnormality | ___ | ___ | ___ | ___ | ___ | ___ |
| severity | ___ | ___ | ___ | ___ | ___ | ___ |

What the top-20% hours look like (SD units vs the average visible hour; softmax, then sigmoid):

| Property | Raw attention top 20% | IG top 20% (raise risk) | abs(IG) top 20% |
|---|---|---|---|
| density | ___ | ___ | ___ |
| lab_draw | ___ | ___ | ___ |
| staleness | ___ | ___ | ___ |
| abnormality | ___ | ___ | ___ |
| change | ___ | ___ | ___ |
| severity | ___ | ___ | ___ |
| hours_back | ___ | ___ | ___ |

**Reading:**

- If ρ(attention, abs(IG)) > ρ(attention, IG) with non-overlapping CIs: "Attention tracks how much an hour influences the prediction, not in which direction."
- If attention's top hours have abnormality < 0 while IG's top hours have abnormality > 0: "Attention picks normal hours; the hours that raise the risk (IG) are abnormal. This is the mechanism behind the deletion result."
- If ρ with recency or freshness is the largest: "Attention mostly ranks hours by how recent or fresh their data are."

## 7.7 · Septic patients

Eligible septic VAL stays: ___ (matched non-septic: ___). Septic share of 03's sample: ___%. **Underpowered (< 200):** yes / no.

| Property | Softmax septic: E / verdict | Softmax matched non-septic | Sigmoid septic | Sigmoid matched non-septic |
|---|---|---|---|---|
| recency … severity (9 rows) | ___ | ___ | ___ | ___ |

Hours within 6 h of onset vs earlier hours of the same septic stays (trained, lift; mean over seeds):

| Property | Softmax near onset | Softmax earlier | Sigmoid near onset | Sigmoid earlier |
|---|---|---|---|---|
| recency … last 6 hours (12 rows) | ___ | ___ | ___ | ___ |

**Reading:**

- If the verdicts in the septic and matched samples agree: "The pattern holds in patients who become septic."
- If a property is PRESENT only in the septic sample: "In septic stays attention additionally follows ___." Exploratory; one sample.
- Near onset: "In the six hours before onset, attended hours are ___ (lift ___ vs ___ earlier)." Descriptive.
- If underpowered: "Only ___ septic stays were usable, so this is descriptive."

## 7.8 · Intervention: does attention follow the act of measuring, or the values?

FLAG = a lab draw marked at hour k with exactly the value the model was already using (only the missingness pathway changes). VALUE = measured lab values at hour k moved 1 SD further from normal (only the value pathway changes). shift = change of hour k's row-centred logit at the readout, in SD of the row; + = toward hour k.

| Condition | Arm | E per seed | Verdict | vs untrained | vs shuffled | Heads toward / away | Mean shift (seeds) | Δ t+6 logit (seeds) | Δ t+6 logit, untrained |
|---|---|---|---|---|---|---|---|---|---|
| FLAG | softmax | ___ | ___ | ___ | ___ | ___ / ___ | ___ | ___ | ___ |
| FLAG | sigmoid | ___ | ___ | ___ | ___ | ___ / ___ | ___ | ___ | ___ |
| CARRY (embedding only) | softmax / sigmoid | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| CARRY (raw input) | softmax / sigmoid | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| VALUE | softmax | ___ | ___ | ___ | ___ | ___ / ___ | ___ | ___ | ___ |
| VALUE | sigmoid | ___ | ___ | ___ | ___ | ___ / ___ | ___ | ___ | ___ |

Mean abs(shift), FLAG vs VALUE (trained): softmax ___ vs ___ (ratio ___); sigmoid ___ vs ___ (ratio ___). In CARRY, the inserted value differs from what the model was using by ___ SD on average.

**Reading:**

- **FLAG at L1 or L2, heads mostly toward k:** "When a lab draw is recorded at an hour, attention moves toward that hour, even though the draw brings no new value. Attention follows the act of measurement, which reflects clinician behaviour. This fits Agniel et al. (2018), who found that whether a lab test was ordered, regardless of its result, was associated with survival for 233 of 272 test types."
- **VALUE at L1 or L2, FLAG at L0:** "Attention follows the values, not the act of measuring."
- **Both:** "Attention responds to both the act of measurement and the values; the measurement effect is ___× the value effect."
- **Neither:** "Neither manipulation moves attention beyond the control networks."
- **Δ t+6 logit of FLAG, CI excluding 0:** "A recorded lab draw alone changes the predicted risk by ___ (log-odds)." State the sign; positive means the model reads a lab draw as a warning sign.

## Headline (Cell 12 prints it, built from the rules above)

1. ___
2. ___
3. ___

## Results paragraph for the paper (draft; fill in, then rewrite in your own words)

> **What attention follows (exploratory).** Having found that attention does not track SOFA severity beyond control networks, we asked what it does track. We screened nine properties of each key hour jointly, using the same estimator, stays and control networks as the severity screen (Section ___). In the softmax arm, attention followed ___ (level ___) and ___ (level ___) in five of five seeds; the remaining properties, including severity, were not followed beyond the controls. Together the nine properties explained ___ of the within-row variation of trained attention logits (untrained network: ___), most of it uniquely attributable to ___. Attended hours were ___ SD more ___ than the average visible hour and received ___× their uniform share of weight in the last six hours [and ___× on the first hour of the window]. Deleting the most-attended hours changed the prediction [more than / no more than] deleting random hours in absolute terms (___ vs ___), and raised the predicted risk in ___% of readouts. Raw attention agreed with the magnitude of Integrated Gradients attributions (ρ = ___) [more than / not more than] with their sign (ρ = ___). Finally, inserting a lab draw that carried no new information [moved / did not move] attention toward that hour (level ___), whereas moving lab values by 1 SD [did / did not] (level ___).

> **Implication.** [If measurement at L1+:] The pattern that attention picks up is when clinicians measured, not how sick the patient was. Because a label-shuffled network learns the same [if L1], this preference comes from learning the input distribution, not from the sepsis task. Attention weights in this model therefore index data-collection behaviour, and reading them as clinical salience would be misleading.

## For the discussion: what the follow-up paper would test (PLAN_07 §7)

- **Remove it:** retrain with measurement channels neutralised (masks and time-since-measurement fixed; G11) and see where attention goes and what AUROC does.
- **Force it:** add an attention prior toward ___ (or toward severity) and measure the cost in AUROC and the change in faithfulness.
- **Decouple it:** test sets in which lab timing is shuffled within stays while values are kept. If AUROC drops, the model relies on measurement timing.

## References for the sentences above (read and verified 2026-12-01)

- Xiao G, Tian Y, Chen B, Han S, Lewis M. Efficient streaming language models with attention sinks. ICLR 2024. arXiv:2309.17453. *Initial tokens collect large attention even when they carry no meaning, because softmax rows must sum to 1 and initial tokens are visible to every later position.*
- Gu X, Pang T, Du C, et al. When attention sink emerges in language models: an empirical view. ICLR 2025. arXiv:2410.10781. *Sinks do not emerge in language models up to 1B parameters when softmax is replaced by sigmoid attention without normalisation.*
- Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system. BMJ 2018;361:k1479. *The presence of a lab test order, regardless of its result, was associated with survival in 233 of 272 test types; the timing of the order predicted survival better than the result for 118 of 174.*
