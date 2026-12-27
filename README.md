# Exact Mirror Ambiguities in Blind Gain–Phase Array Calibration

Code, logs and numerical outputs for the IEEE Signal Processing Letters submission

> A. Mittal, "Exact Mirror Ambiguities in Blind Gain–Phase Array Calibration," submitted to *IEEE Signal Processing Letters*, 2026.

Every number and figure in the Letter is read from the outputs in this repository.

## Summary

Blind gain–phase array calibration can return a false solution that fits the data exactly. For wavevectors on the dispersion shell, a phase ramp traded between the sensor gains and the source directions is an exact ambiguity if and only if the arrivals lie in an affine hyperplane that misses the origin. The false solution is their mirror image in that hyperplane. As a result, *d* generic sources in *d* dimensions are mirrored for every array and every estimator, and *d*+1 sources is the minimum without side information. The Letter also covers flowing and anisotropic media, square-lattice arrays, the first-order (great-circle) case with its exact Cramér–Rao constant and N^(-1/4) error rate, and when medium dispersion removes the mirror. A spherical-array recording from the LOCATA corpus illustrates the first-order regime.

## Contents

All scripts sit in the top folder on purpose. They import each other (for example `spl_core.py`, `vp_core.py`) and read and write their outputs in the folder they are run from, so keep the files together.

### Theorem checks

| Script | Paper | Outputs |
|---|---|---|
| `verify_proofs.py` (uses `vp_core.py`) | Secs. III–VI: 29 theorem-level numerical checks | `verify_proofs_v5.log`, `verify_tables/*.csv` |
| `flow_mirror_check.py` | Sec. III: mirrors in uniform flow | `flow_mirror_check.log` |
| `check_convex_shells.py` | Sec. III, S6: anisotropic and convex-shell mirrors | `check_convex_shells_rerun.log` |
| `impact_scout_checks.py` | Sec. VI, S6: local form, eq. (4); clock-delay mirror | `impact_scout_checks_rerun.log` |
| `novelty_checks.py` | S3: great-circle N^(-1/4) rate | `novelty_checks_T300.log` |
| `ramamohan_setting_check.py` | Checks in the setting of Ramamohan et al. (2023), including a vector-sensor test | `ramamohan_setting_check_log.txt` |
| `ramamohan_lattice_followup.py` | Sec. IV: lattice counts; Fig. 1(b) | `ramamohan_lattice_followup_log.txt` |

### Simulations

| Script | Paper | Outputs |
|---|---|---|
| `spl_core.py` | Shared model and estimators for the scripts below | – |
| `exp1_capture.py` → `summarize_capture.py` | Sec. VII: random-start study (9200 starts) | `capture_runs.csv`, `capture_scenarios.csv`, `capture_summary.csv`, `capture_summary_pooled_snr.csv`, `exp1_capture.log`, `summarize_capture.log` |
| `exp1_rmse.py` | Fig. 2: elevation RMSE vs. N and the CRB | `rmse_trials.csv`, `rmse_summary.csv`, `exp1_rmse.log` |
| `exp2_dispersion.py`, `dispersion_curves.py` | Fig. 3 and the dispersion thresholds of Sec. VII | `dispersion_exact.csv`, `dispersion_finiteN_trials.csv`, `dispersion_finiteN_summary.csv`, `dispersion_curves.csv`, `exp2_dispersion.log` |

### Recorded data

| Script | Paper | Outputs |
|---|---|---|
| `locata_mirror_check.py` | Sec. VII: LOCATA Task 2, recording 3, Eigenmike | `locata_mirror_check.csv`, `locata_mirror_controls.csv`, `locata_basin_fits.csv`, `locata_mirror_check.log` |

### Figures

| Script | Paper | Outputs |
|---|---|---|
| `make_final_figures_v5.py` | Figs. 1–3, built from the CSV outputs above (named `make_final_figures.py` in the Letter) | `spl_letter_figA/B/C.pdf` and `.png`, `figure_qa_final.txt` |

### Supporting tables

`dispersion_finiteN_summary_with_prediction.csv` (read by the figure script), `D3_information_law.csv`, `degeneracy_scaling_check.csv` and `degeneracy_theory_checks.csv` are tables from the verification runs that the Letter quotes. `D3_information_law.csv` is also written by `verify_proofs.py` into `verify_tables/`.

## Requirements

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

`verify_proofs.py` was last run with Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.1.1. Rayleigh-wave dispersion curves use `disba` 0.7.0. Package versions for the original simulation runs, other than `disba`, were not recorded.

## Running

Run each script from this folder.

```bash
# Theorem checks (29 PASS lines, about 70 s on a laptop)
python verify_proofs.py

# Quick checks
python flow_mirror_check.py
python check_convex_shells.py
python impact_scout_checks.py
python novelty_checks.py 300
python ramamohan_setting_check.py
python ramamohan_lattice_followup.py

# Simulations
python exp1_capture.py && python summarize_capture.py
python exp1_rmse.py
python exp2_dispersion.py
python dispersion_curves.py

# Recorded data (see below for the dataset)
python locata_mirror_check.py <path>/dev/task2/recording3/eigenmike

# Figures
python make_final_figures_v5.py
```

The simulation scripts use a pool of 12–14 worker processes. The full set took about 13 minutes on a 15-core laptop, and the LOCATA analysis about 11 minutes. Seeds are fixed in each script and listed in the Letter's "Information for Reproducibility" page (R3).

## Data

The recorded-data analysis uses the LOCATA development set (`dev.zip`), which is not included here:

- LOCATA data corpus, Zenodo, doi:[10.5281/zenodo.3630471](https://doi.org/10.5281/zenodo.3630471), license ODC-BY.
- H. W. Löllmann et al., "The LOCATA challenge data corpus for acoustic source localization and tracking," *Proc. IEEE SAM*, 2018.
- C. Evers et al., "The LOCATA challenge: Acoustic source localization and tracking," *IEEE/ACM Trans. Audio, Speech, Lang. Process.*, vol. 28, 2020.

Download `dev.zip`, unzip it, and pass the folder `dev/task2/recording3/eigenmike` as the first argument to `locata_mirror_check.py`.

## Citation

If you use this code, please cite the Letter. A `CITATION.cff` file is included, so GitHub's "Cite this repository" button gives the reference.

## License

MIT. See `LICENSE`.

## Contact

Arnav Mittal, University of North Texas. ORCID: [0009-0004-5500-1155](https://orcid.org/0009-0004-5500-1155)
