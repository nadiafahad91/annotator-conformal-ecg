# Revision analysis plan (written 2026-12-29, before any revision analysis was run)

Responds to the JAIMA round-1 reviews (Reviewers A, B, C, G). Everything below is fixed before running.
The original confirmatory results (out-of-fold design) are kept and reported as a secondary analysis.

## 1. Clean design (primary)

**ISP-MED.** The ECG encoder is the frozen PTB-XL network (trained on PhysioNet/CinC 2021 PTB-XL only).
A fixed random 30% of ISP-MED records (numpy seed 2026) is the *model-training set*: the logistic heads
(soft-label binary, multiclass for axis and rhythm; C = 0.1) and the per-annotator heads used by C3 are
fitted there and nowhere else. The other 70% is the *conformal pool*. The dataset has no patient
identifier and its documentation does not say whether patients contribute several ECGs; this is reported
as a limitation.

**VTaC.** A new CNN ensemble (same architecture as before, 5 seeds) is trained on benchmark *train* records
only; early stopping uses a record-level 15% inner validation part of the train records; logistic (Platt)
calibration of the ensemble logit is fitted on that inner validation part. The conformal pool is the
benchmark val + test events (none used for training, stopping or calibration). Splits are by patient record.

**Splits.** 200 random 50/50 calibration/evaluation splits of the pool (seed 42), by record (ISP-MED) or
patient record (VTaC). Levels alpha in {0.05, 0.1, 0.2}; primary 0.1.

**Eligibility.** n_a >= ceil(1/alpha) - 1 calibration labels (the exact condition for a finite order
statistic). The previous rule n_a >= ceil(1/alpha) is reported as a sensitivity analysis.

## 2. Methods compared (same splits, same scores)

- C0-maj: split conformal on the strict-majority label of records with >= 2 readers (2 readers must agree).
- C0-adj: split conformal on the adjudicated reference (ISP-MED `unified_decision`; VTaC final event label).
- C1: pooled annotator labels.
- C1-tuned (deployable): calibration half split by record into fit/tune halves; alpha' chosen as the largest
  value on the grid {0.005, ..., alpha} whose fit-half pooled threshold gives worst-eligible-annotator
  coverage >= 1 - alpha on the tune half; final threshold = pooled quantile at alpha' on the whole calibration half.
- C1-w: pooled, each annotator's labels weighted 1/n_a (weighted quantile with test-point mass).
- C2: proposed (max of per-annotator thresholds).
- C2-relaxed: second-largest per-annotator threshold (ignores the most extreme annotator).
- C3: annotator-specific scores: per-annotator heads, per-annotator thresholds on own scores, union of sets.
- KR: known reader (annotator's own threshold), evaluated paired on the same splits.
The hindsight-tuned pooled curve is no longer used as an efficiency criterion.

## 3. Measures (equations in the paper)

Per annotator a and split: coverage; across splits: mean, SD, 2.5/97.5 percentiles, RMSE from 1 - alpha,
eligibility frequency. Worst-eligible-annotator coverage (mean, SD, percentiles). Over-coverage of
non-worst annotators. Set size; fractions of empty, singleton and full sets. Class-conditional coverage
(positive and negative labels for binary tasks; per class for multiclass). Paired differences C2 minus each
comparator in worst coverage and size: mean and 2.5/97.5 percentiles across splits, and the share of splits
with C2 better. Splits overlap, so these intervals describe split-to-split variability of one deployment,
not standard errors. Base-classifier AUROC on the pool against each annotator's labels and the adjudicated label.

## 4. Pre-specified checks (alpha = 0.1)

- H1 (validity): in >= 90% of tasks, every eligible annotator's mean coverage under C2 is >= 0.89, and the
  mean worst-eligible-annotator coverage is >= 0.885 (the worst of K noisy estimates is biased below its
  members' means; 0.015 was the tolerance fixed in the first plan).
- H2 (problem): C1 worst-eligible-annotator coverage < 0.88 in >= 50% of tasks.
- Comparisons with C1-tuned, C1-w, C2-relaxed, C3 and KR are descriptive (no pass/fail).

## 5. Sensitivity analyses (descriptive)

S1 uncertain findings ("?") as negative; S2 uncertain findings removed. S3 pooled calibration with one
random rating per record. S4 VTaC with one random alarm per patient record. S5 panel size: 100 random
subsets of 3 and 5 cardiologists (ISP-MED). S6 calibration size: 25% and 50% of the calibration half.
S7 reader specialisation: in calibration, cardiologists 1-4 keep only records with age below the median
and 5-7 only at or above it; evaluation on all records. S8 other heads: MLP and gradient boosting on the
same embeddings (ISP-MED). S9 APS score (multiclass tasks). S10 eligibility rule ceil(1/alpha).
S11 the original out-of-fold design.

## 6. Third domain (attempt)

Dreem open datasets DOD-H/DOD-O (sleep staging, five scorers per record). If the data can be downloaded,
a 5-fold record-level design: model trained on held-out folds, conformal analysis as above on a disjoint
pool. If they cannot be reached, this is reported to the authors and to the reviewers as such.

## Amendment 1 (2026-12-29, after a 5-split pilot on one task, before the full runs)

The pilot (LVH) showed that annotator-wise marginal coverage leaves positive labels poorly covered
(pooled positive-label coverage about 0.72 under C2). One method is added to every run, reported
alongside C2 and decided before the full runs: C2-cls, per-annotator and per-class thresholds
(label-conditional coverage within each annotator, max over annotators for each class); a class with no
eligible annotator gets an infinite threshold. Its guarantee: coverage >= 1 - alpha for each eligible
(annotator, class) pair. No other change.
