# Computing environment of the revised analysis

- Hardware: cloud virtual machine, Intel Xeon at 2.30 GHz, 2 vCPUs, about 8 GB of memory, no GPU
- Operating system: Ubuntu 24.04.5 LTS
- Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.15.0 (CPU), matplotlib 3.11.2

## Random seeds

| Seed | Use |
| --- | --- |
| 2026 | ISP-MED model-training split (30% of records) and VTaC inner-validation split (15% of training records) |
| 42 | the 200 calibration/evaluation splits |
| 500 to 504 | the five VTaC networks |
| 1 | PTB-XL ECG encoder |
| 7 | random panel subsets |

## Run times

- One VTaC network: 3 to 8 minutes when run alone (up to 30 minutes when another analysis ran at the same time)
- Full ISP-MED conformal analysis (21 tasks, 200 splits, three levels, eleven methods): about 4 minutes
- One calibration: milliseconds
