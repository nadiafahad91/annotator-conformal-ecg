# Annotator-wise conformal prediction

Code, analysis plans and results for the paper
**"Annotator-wise conformal prediction: prediction sets that cover each clinician's reading"**
(submitted to the *Journal of Artificial Intelligence in Medical Applications*).

When clinicians disagree, a prediction set that is valid on average can still miss the reading of an
individual clinician. Annotator-wise calibration computes a split-conformal threshold on each
annotator's own labels and uses the largest one, which guarantees coverage of at least 1 - alpha for
every annotator separately.

## The method in a few lines

```python
import numpy as np

def annotator_wise_threshold(scores, annotators, alpha=0.1):
    """scores: nonconformity scores s(x_i, y_ia) = 1 - p(y_ia | x_i) of the calibration labels;
    annotators: annotator id of each score. Returns the annotator-wise threshold tau."""
    taus = []
    for a in np.unique(annotators):
        s = np.sort(scores[annotators == a]); n = len(s)
        if n < np.ceil(1 / alpha):      # too few labels for a finite threshold: excluded
            continue
        k = int(np.ceil((n + 1) * (1 - alpha)))
        taus.append(s[k - 1])
    return max(taus)

# prediction set for a new input with class probabilities p_new: {y : 1 - p_new[y] <= tau}
```

## Data (all public)

| Dataset | Use | Licence | Source |
| --- | --- | --- | --- |
| ISP-MED multi-expert ECG (2,731 ECGs, 7 cardiologists) | 21 tasks | CC BY-NC 4.0 | Zenodo, doi:10.5281/zenodo.24021589 |
| VTaC v1.1 (VT alarms, 6 annotators) | 1 task | CC BY-SA 4.0 | PhysioNet, physionet.org/content/vtac/1.1 |
| PhysioNet/CinC Challenge 2021 (PTB-XL and other sources) | ECG encoder training | see PhysioNet | physionet.org/content/challenge-2021/1.0.3 |

No data are redistributed here. `download_data.sh` fetches them into `work/.cache/`.

## Reproducing the results

Python 3.10 or later; CPU is enough (the longest step, encoder training, takes about 25 minutes).

```bash
pip install -r requirements.txt
bash download_data.sh                 # about 6 GB
python ecg_labelfree_ceiling.py      # trains the PTB-XL ECG encoder -> work/ecg_lf_out/net.pt
python vtac_headroom.py              # VTaC alarm classifier -> work/vtac_out/event_predictions.csv
python prepare_ispmed.py             # ISP-MED signals -> work/ispmed_out/X.npy
python annotator_conformal_confirm.py  # main analysis (22 tasks) -> work/ac_confirm_*.tsv
python known_reader.py               # known-reader analysis -> work/known_reader.tsv
python make_figures.py               # Figures 1 and 2 -> PNG files in the repository root
```

`ecg_labelfree_ceiling.py` and `vtac_headroom.py` also run analyses from earlier, separate studies
(label-free performance estimation and patient context); only the trained models and predictions they
save are used here. `ispmed_conformal.py` and `ispmed_conformal_union.py` are the exploratory analyses
that preceded the confirmatory run.

## Analysis plans

The files ending in `_plan.md` hold the plans written before each analysis was run, including the pre-specified hypotheses
H1 to H3 and their thresholds (`annotator_conformal_confirmatory_plan.md`). The QRS-axis and rhythm tasks
were used while the method was developed; the other 20 tasks and the VTaC dataset were added for
confirmation.

## Results

The `.tsv` files hold the per-task results as tab-separated files:

- `annotator_conformal_results.tsv`: worst-annotator coverage and mean set size of the three calibrations, and
  the size ratio against hindsight-tuned pooled calibration, for the 22 tasks at alpha = 0.05, 0.1 and 0.2.
- `ac_confirm_summary.tsv`, `ac_confirm_efficiency.tsv`: the same with 95% ranges over the 200 splits.
- `known_reader.tsv`: coverage and set size when the reading annotator is known.
- `ispmed_conformal*.tsv`: exploratory results.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
