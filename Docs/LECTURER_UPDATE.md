# Progress update: sepsis attention study

*Prepared 2026-11-17. All numbers are from completed runs. Validation (VAL) is the fold used for tuning; EXT is an untouched test fold, used once.*

## 1 · Class balancing does not help

Oversampling septic windows lowered AUROC for every Transformer model (by 0.018–0.022), and SMOTE gave LightGBM no gain (−0.005 to −0.006). The focal loss already handles the 1% positive rate, so the main models stay unbalanced. Balanced models are reported in the appendix.

## 2 · Is the model competitive?

### 2a · Against other architectures, same data and protocol (VAL, three horizons averaged, seed 42)

| Model | AUROC | Difference from our Transformer [95% CI] |
|---|---|---|
| Our Transformer | 0.806 | reference |
| KA-Transformer | 0.807 | +0.001 [−0.006, +0.008], no difference |
| RWKV | 0.817 | +0.010 [+0.005, +0.017], ahead in all 3 seeds |
| LSTM | 0.779 | −0.027 [−0.041, −0.015] |
| GRU-D | 0.769 | −0.038 [−0.049, −0.026] |
| LightGBM | 0.766 | −0.040 [−0.051, −0.027] |

GRU-D and LSTM are clearly worse. The KA-Transformer is level. RWKV is slightly better, although our Transformer had 30 tuning trials and RWKV only 3. On the untouched EXT fold our Transformer scores **0.838–0.846** (five seeds), with good calibration (slope 1.06–1.09).

### 2b · Against published sepsis models

Published numbers are **not directly comparable**: studies differ in how sepsis is defined, who is included, how often and how far ahead they predict, and how the data are split. The closest comparison is with studies that, like ours, predict hourly with Sepsis-3 labels.

| Study | Data and task | Validation | AUROC |
|---|---|---|---|
| **Ours** | MIMIC-IV, 74,704 stays. Every ICU hour from hour 1, onset 1–6 h ahead. Keeps patients who become septic early (51% of septic stays have onset before hour 4). About 1.1% of hours positive | Split by patient and by time; tuning fold kept apart from an untouched test fold, used once; external test on PhysioNet 2019 | **0.84** untouched fold; **0.69–0.70** external |
| Moor et al., multi-site (preprint 2021; published 2023) | 156,309 ICU admissions from five databases in three countries; hourly Sepsis-3 labels; a deep self-attention model | Internal and across databases | 0.847 ± 0.050 internal; 0.761 ± 0.052 external |
| Nemati et al. 2018 (AISE) | About 27,000 development and 42,000 validation patients; 65 hourly features; onset 4–12 h ahead. **Excluded** patients septic within 4 h of ICU admission, and stays under 8 h or over 20 days | Development and validation cohorts | 0.83–0.85 |
| Desautels et al. 2016 (InSight) | MIMIC-III, Sepsis-3 | Internal | 0.88 at onset (as listed by Moor et al. 2021); 0.78 four hours ahead (as cited by Shashikumar et al. 2019) |
| Scherpf et al. 2019 (GRU) | MIMIC-III, older sepsis definition | Internal | 0.81, 3 h ahead (as listed by Moor et al. 2021) |
| Zhu et al. 2025 (KA-Transformer) | **One prediction per patient**, with length of ICU stay as an input | Internal | 0.96 / 0.94 / 0.98 at 1 / 6 / 12 h. Same architecture under our protocol: **0.807** |
| Epic Sepsis Model (Wong et al. 2021; Kamran et al. 2024) | Commercial model used in hundreds of US hospitals; all inpatients | Independent hospital | 0.63; **0.47** when only predictions made before clinicians started treatment are counted |

**Where we stand.** On untouched data our model (0.84) sits in the same range as the closest hourly Sepsis-3 studies (0.83–0.85), while our task is harder in two ways:

1. **We keep the early-septic patients.** Nemati et al. and the PhysioNet 2019 Challenge excluded patients septic within 4 hours of admission. In our data they are half of the septic stays, and they are the hardest part: AUROC is 0.66 in ICU hours 1–6 and 0.87 after hour 48.
2. **We predict every hour, not once per patient.** Moor et al. (2021) report that one study's performance dropped sharply when controls were compared at a matched time instead of at discharge, when stable patients are easy to recognise. The KA-Transformer paper makes one prediction per patient with stay length as an input; under our hourly protocol the same architecture scores 0.807, not 0.94–0.98.

**Our protocol is stricter than most of the field.** In a review of 22 ICU studies, about 80% used cross-validation and only 3 tested on data from another source (Moor et al., 2021). Reported ICU AUROCs ranged from 0.68 to 0.99 (Fleuren et al., 2020). We split by patient and by time, kept the test fold untouched until the end, and validated externally.

**Our weak point, stated openly.** The external drop is larger than in the multi-site study (0.84 → 0.69 against 0.85 → 0.76). PhysioNet set A comes from the same hospital as MIMIC and dropped as much as set B, so we attribute most of the loss to differences in how the two datasets define sepsis and select patients, not to the hospital.

## 3 · Splitting by disease

We'd prefer to leave this out. The model uses only hourly vital signs and lab values, not diagnoses or history. In MIMIC-IV, diagnoses are recorded as billing codes at discharge, so grouping patients by them would use information not available during the stay. It would also leave few septic cases per group and change the research question. We'll list it as future work. If needed, the smallest acceptable version is to evaluate the existing predictions per diagnosis group, without retraining, as an exploratory appendix.

## 4 · Main finding so far

The model clearly relies on its attention: removing it costs 0.13–0.16 AUROC. But its attention does not follow how sick the patient is (SOFA score) any more than the attention of networks that never learned sepsis. The hours it attends to most tend to be the reassuring ones. Three alternative explanation layers did not fix this.

## 5 · Next steps: if attention doesn't follow severity, what does it follow?

These are the **final** analyses before writing. They use the models and attention data we already have, run on the validation fold only, and compare every result against the same untrained and label-shuffled control networks as the main test. They are labelled exploratory, and the list is fixed before running so we don't go fishing.

| # | Question | How | Time |
|---|---|---|---|
| 1 | **Recency:** does attention mainly follow how recent an hour is, or pile up on the first hour of the stay? | Attention by "hours back"; the recency term is already estimated in the main regression | ~30 min |
| 2 | **Measurements:** does attention go to hours where tests were taken, rather than to sick hours? | The measurement-density term already in the regression, tested against the controls | ~30 min |
| 3 | **Change:** does attention go to hours where the vitals changed most? | The deviation term already in the regression, against the controls | ~30 min |
| 4 | **Reassurance:** does deleting the most-attended hours change the prediction more than random hours, regardless of direction? | Unsigned version of the deletion test | ~30 min |
| 5 | **Which variables:** which measurements (blood pressure, oxygen, heart rate…) does attention line up with? | Attention against each variable's measured flag and value | ~1 h |
| 6 | **Agreement:** does attention point at the same hours as Integrated Gradients, the method that passed the deletion test? | Rank correlation per prediction | ~30 min |
| 7 | **Septic patients:** does the result hold in patients who become septic? | Same test on a septic-enriched sample | ~30 min |

About 1–2 GPU-hours in total. After these, the experiments are closed and I move to writing, aiming to present in the second week of December.

## 6 · Out of scope for this paper

New architectures, new prediction horizons, new datasets and per-disease models. These will be listed as future work.

## References

- Desautels T, et al. Prediction of sepsis in the intensive care unit with minimal electronic health record data: a machine learning approach. *JMIR Med Inform* 2016;4(3):e28. (AUROCs taken from the two papers below.)
- Fleuren LM, et al. Machine learning for the prediction of sepsis: a systematic review and meta-analysis of diagnostic test accuracy. *Intensive Care Med* 2020;46:383–400.
- Kamran F, et al. Evaluation of sepsis prediction models before onset of treatment. *NEJM AI* 2024;1(3).
- Moor M, Rieck B, Horn M, Jutzeler CR, Borgwardt K. Early prediction of sepsis in the ICU using machine learning: a systematic review. *Front Med* 2021;8:607952.
- Moor M, et al. Predicting sepsis in multi-site, multi-national intensive care cohorts using deep learning. arXiv:2107.05230 (2021); published as "Predicting sepsis using deep learning across international sites", *eClinicalMedicine* 2023. Numbers here are from the preprint abstract.
- Nemati S, et al. An interpretable machine learning model for accurate prediction of sepsis in the ICU. *Crit Care Med* 2018;46(4):547–553.
- Scherpf M, Gräßer F, Malberg H, Zaunseder S. Predicting sepsis with a recurrent neural network using the MIMIC III database. *Comput Biol Med* 2019;113:103395. (AUROC as listed by Moor et al. 2021.)
- Shashikumar SP, et al. DeepAISE: an end-to-end development and deployment of a recurrent neural survival model for early prediction of sepsis. arXiv:1908.04759 (2019).
- Wong A, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Intern Med* 2021;181(8):1065–1070.
- Zhu Y, et al. Application of the KA-Transformer model to early sepsis prediction. *Discover Applied Sciences* 2025.
