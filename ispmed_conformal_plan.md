# Cardiologist-wise conformal prediction on ISP-MED: ceiling check

Written 2026-12-11, before any conformal quantity was computed.

## Idea (a capability, not an accuracy gain)
A prediction set for an ECG should contain the diagnosis that the reading cardiologist would give,
for every cardiologist, not only on average. Standard split conformal calibrated on the majority
label, and the ambiguous-ground-truth variant (Stutz et al., TMLR 2023, which covers labels drawn
from the annotator distribution on average), guarantee marginal coverage only. Proposed: per-doctor
calibration with the maximum of the per-doctor conformal thresholds, which gives coverage of at
least 1 - alpha for each doctor simultaneously (each per-doctor threshold is valid for that doctor).

## Tasks
Primary: QRS axis (mutually exclusive; stage A showed large doctor effects on AXNOR/AXHOR/AXVER).
Each doctor's axis label = the single axis code in that doctor's list (codes starting with "AX",
plus LAD and RAD; "?" stripped); a doctor with zero or several axis codes on a record is skipped there.
Secondary: rhythm (SR, SBRAD, STACH, SARRH, AFIB, AFLT and any other rhythm code with >= 30 labels).
Classes with fewer than 30 doctor-labels are merged into "other".

## Classifier
Multinomial logistic regression (C = 0.1) on the frozen PTB-XL embedding (as in stage B), trained on
soft labels (each doctor's label as a weighted sample), 5 record-level folds (seed 0).

## Conformal
Score = 1 - p(y|x). alpha = 0.1. In each test fold, records are split 50/50 into calibration and
evaluation (100 random splits; results pooled over folds then averaged over splits).
- C0: threshold from (x, majority label) on calibration records (records with >= 3 doctors and a
  strict-majority axis label).
- C1: threshold from all (x, y_d) pairs on calibration records (annotator-pooled, Stutz-style).
- C2 (proposed): per-doctor finite-sample thresholds; final = max over doctors.
Metrics on evaluation records: coverage of each doctor's labels, worst-doctor coverage, mean set size.

## Decision rule (primary task)
PURSUE if both hold:
1. Problem exists: worst-doctor coverage of both C0 and C1 is below 0.87.
2. Method works: C2 has worst-doctor coverage of at least 0.89, with mean set size at most 25%
   larger than C1.
Otherwise DROP.

## Result of the rule above and the strong-baseline check (2026-12-11)
The rule gave PURSUE, but pooled calibration at alpha = 0.06 matches C2 almost exactly
(axis: worst 0.897 / set 2.119 vs C2 0.898 / 2.126; rhythm: 0.899 / 1.206 vs 0.903 / 1.231).
So C2 is only a principled way to choose alpha. Step 2 below must beat the oracle-alpha pooled curve.

## Step 2 (written before running): union of doctor-conditional sets (C3)
Per-doctor predictive distributions p_d(y|x): multinomial logistic on the base log-probabilities
log p(y|x) plus doctor one-hot and doctor x log-probability interactions (doctor-specific affine
recalibration of the base classifier), fitted on training-fold (x, d, y_d) pairs with inner
cross-fitting for the base log-probabilities. For each doctor d, tau_d is the split-conformal
threshold of score 1 - p_d(y_d|x) on calibration pairs of doctor d at alpha = 0.1.
Set: S(x) = union over the 7 doctors of {y : 1 - p_d(y|x) <= tau_d}. Guarantee: each doctor's label
is covered with probability >= 0.9 (it lies in that doctor's component set).
Comparator: the pooled-score curve over alpha in [0.02, 0.10] (oracle alpha, chosen with test data).
Rule: PURSUE if, on axis, C3's mean set size is at most 0.90 times the pooled curve's set size at
C3's worst-doctor coverage (linear interpolation), and on rhythm it is not larger (ratio <= 1.0).
Otherwise DROP.
