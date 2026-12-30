# Annotator-wise conformal prediction

Code, analysis plans and results for the paper
**"Annotator-wise conformal prediction: guaranteed coverage of each clinician's reading under inter-clinician disagreement"**
(*Journal of Artificial Intelligence in Medical Applications*, revised version).

When clinicians disagree, a prediction set that is valid on average can still miss the reading of an
individual clinician. Annotator-wise calibration computes a split-conformal threshold on each
eligible annotator's own labels and uses the largest one, which guarantees coverage of at least 1 - alpha for
each eligible annotator separately, under within-annotator exchangeability. A label-conditional variant
does the same for each label.

## The method in a few lines

```python
import numpy as np

def annotator_wise_threshold(scores, annotators, alpha=0.1):
    """scores: nonconformity scores s(x_i, y_ia) = 1 - p(y_ia | x_i) of the calibration labels;
    annotators: annotator id of each score. Returns the annotator-wise threshold, or inf if no
    annotator is eligible (then the set is the full label set)."""
    taus = []
    for a in np.unique(annotators):
        s = np.sort(scores[annotators == a]); n = len(s)
        if n < np.ceil(1 / alpha) - 1:  # too few labels for a finite threshold: not eligible
            continue
        k = int(np.ceil((n + 1) * (1 - alpha)))
        taus.append(s[k - 1])
    return max(taus) if taus else np.inf

# prediction set for a new input with class probabilities p_new: {y : 1 - p_new[y] <= tau}
# label-conditional variant: compute the threshold separately on the labels equal to each y
```

## Data (all public)

| Dataset | Use | Licence | Source |
| --- | --- | --- | --- |
| ISP-MED multi-expert ECG (2,731 ECGs, 7 cardiologists) | 21 tasks | CC BY-NC 4.0 | Zenodo, doi:10.5281/zenodo.24021589 |
| VTaC v1.1 (VT alarms, 6 annotators) | 1 task | CC BY-SA 4.0 | PhysioNet, physionet.org/content/vtac/1.1 |
| PhysioNet/CinC Challenge 2021 (PTB-XL and other sources) | ECG encoder training | see PhysioNet | physionet.org/content/challenge-2021/1.0.3 |

No data are redistributed here. `scripts/download_data.sh` fetches them into `work/.cache/`.

## Revised analysis (clean design)

The classifier never sees the calibration or evaluation data. In ISP-MED a fixed random 30% of records
trains the logistic heads and the other 1,912 records form the conformal pool; the encoder is trained on
PTB-XL only. In VTaC a new five-network ensemble is trained on the benchmark training records only, with
early stopping and Platt calibration on 15% of those records; the pool is the benchmark validation and test
alarms (977 alarms from 452 patient records). Each pool is split 200 times into calibration and evaluation
halves (by patient record in VTaC).

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                 # about 6 GB
python scripts/ecg_labelfree_ceiling.py      # PTB-XL ECG encoder -> work/ecg_lf_out/net.pt
python scripts/prepare_ispmed.py             # ISP-MED signals -> work/ispmed_out/X.npy
python scripts/ispmed_revision.py main       # also: labels | heads | panel | calsize | special
python scripts/vtac_clean_model.py           # VTaC ensemble on training records -> work/vtac_clean/
python scripts/vtac_revision.py              # VTaC analyses -> work/revision/
python scripts/make_supplement_tables.py     # -> results_revision/supplement/
```

`ac_revision_lib.py` holds the calibration methods (C0-maj, C0-adj, C1, C1-one, C1-w, C1-tuned, C2-relaxed,
C3, C2, C2-cls, KR) and the evaluation measures. Hardware, software versions, seeds and run times are in
`ENVIRONMENT.md`.

## Analysis plans

`plans/revision_plan.md` was written before the revision analyses were run and records one amendment
(adding C2-cls after a five-split pilot). The plans of the first version are also in `plans/`. The plans were
not registered with a third party.

## Results

- `results_revision/table_main_alpha0.1.tsv`: Table 3 of the paper.
- `results_revision/supplement/Supplementary_Material.pdf`: the Supplementary Material of the paper (Tables S1 to S10).
- `results_revision/supplement/*.tsv`: Supplementary Tables S2 to S10 in full (per-annotator coverage, all methods
  at alpha = 0.05, 0.1 and 0.2, paired differences, sensitivity analyses, AUROC, first-version results).
- `results_revision/summaries/`: the summaries written by the revision scripts.
- `results/`: results of the first version (out-of-fold design), kept for comparison.
- `figures/fig1_method.png`, `figures/fig2_coverage.png`: Figures 1 and 2 of the revised paper.

## File layout

If the files arrive in one folder, place them as follows before running: scripts (`*.py`, `*.sh`) in
`scripts/`; plans (`*_plan.md`) in `plans/`; `S*.tsv` in `results_revision/supplement/`; `isp_*.tsv` and
`vtac_*.tsv` in `results_revision/summaries/`; `table_main_alpha0.1.tsv`, `summary_all_methods.tsv`,
`paired_differences_vs_C2.tsv` and `task_info_auroc.tsv` in `results_revision/`; the other `*.tsv` in
`results/`; `*.png` in `figures/`.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
