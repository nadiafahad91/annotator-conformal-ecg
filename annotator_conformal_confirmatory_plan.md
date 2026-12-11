# Annotator-wise conformal prediction: confirmatory plan

Written 2026-12-11 after the exploratory ISP-MED results (axis, rhythm) and before running any of
the analyses below. The exploratory axis and rhythm results are reported as exploratory; this plan
adds new tasks and a second dataset.

## Method (fixed)
Split conformal with score s(x, y) = 1 - p(y | x). For each annotator a with n_a >= ceil(1/alpha)
calibration labels, tau_a = the ceil((n_a + 1)(1 - alpha))-th smallest score of a's calibration
pairs. Annotator-wise threshold tau = max_a tau_a. Set C(x) = {y : s(x, y) <= tau}.
Guarantee: for every included annotator a, P(Y_a in C(X)) >= 1 - alpha (exchangeability within a).
Annotators with too few calibration labels are excluded and reported.

## Comparators
C0: calibration on the majority label (records with a strict majority).
C1: calibration on all (x, y_a) pairs pooled (annotator-marginal, Stutz-style).
Oracle curve: C1 over alpha' in [0.01, alpha] in steps of 0.005 (chosen with evaluation data; not
deployable), used only for efficiency comparison at matched worst-annotator coverage.
Secondary: known-reader sets (each annotator's own threshold tau_a, used when the reader is known).

## Datasets and tasks
1. ISP-MED (7 cardiologists): QRS axis and rhythm (multiclass; exploratory, reported again), and
   19 binary tasks (the stage-A classes, "?" counted positive). Base model: logistic regression
   (C = 0.1) on the frozen PTB-XL embedding with soft labels, out-of-fold over 5 record folds (seed 0).
2. VTaC (6 annotators, about 2 per alarm): binary true/false alarm. Base model: p_single from
   vtac_out/event_predictions.csv (out-of-fold for training records). Only TRUE/FALSE labels from
   non-adjudication rounds; "Uncertain", "Reject" and adjudications are excluded.
Calibration/evaluation: 200 random 50/50 splits by record (grouped by patient record in VTaC).

## alpha
Primary alpha = 0.1; also 0.05 and 0.2.

## Hypotheses and thresholds (primary alpha, averaged over splits)
H1 validity: C2 worst-annotator coverage >= 1 - alpha - 0.015 in at least 90% of tasks.
H2 problem: C1 worst-annotator coverage < 1 - alpha - 0.02 in at least 50% of tasks.
H3 efficiency: C2 mean set size <= 1.05 x the oracle curve's set size at C2's worst-annotator
   coverage (linear interpolation) in at least 75% of tasks.
The paper proceeds as a method paper if H1 and H2 hold. H3 decides whether the paper may say
"as efficient as oracle-tuned pooled calibration".
Reported regardless: per-annotator coverage, set sizes, the C2 versus C1 set-size cost, 95%
intervals over splits.
