Code and data outputs for "Exact Mirror Ambiguities in Blind Gain-Phase Array Calibration" (IEEE SPL).
Python 3.11, NumPy, SciPy, pandas, matplotlib; disba 0.7.0 for Rayleigh-wave dispersion curves.
Run each script from this folder (python <script>.py). Outputs (CSV/logs) are included; every number in the
Letter is read from them. Script-to-section map: see "Information for Reproducibility" (R2) in the Letter.

  verify_proofs.py (+ vp_core.py)          theorem-level numerical checks (29 claims)      -> verify_proofs_v5.log
  spl_core.py, exp1_capture.py,
  summarize_capture.py                      random-start study, Sec. VII                  -> capture_*.csv, *.log
  exp1_rmse.py                              Fig. 2                                        -> rmse_*.csv
  exp2_dispersion.py, dispersion_curves.py  Fig. 3, dispersion thresholds                 -> dispersion_*.csv
  ramamohan_lattice_followup.py             lattice counts (Sec. IV), Fig. 1(b)            -> *_log.txt
  ramamohan_setting_check.py                checks in the setting of Ramamohan et al.      -> *_log.txt
  locata_mirror_check.py                    recorded-data analysis, Sec. VII               -> locata_*.csv/.log
      data: LOCATA dev set (doi:10.5281/zenodo.3630471, ODC-BY); pass the folder
      dev/task2/recording3/eigenmike as the first argument.
  flow_mirror_check.py, check_convex_shells.py  flow/anisotropic and convex-shell mirrors   -> *.log
  novelty_checks.py                         great-circle N^(-1/4) rate (run with argument 300)
  impact_scout_checks.py                    local form, eq. (4); clock-delay mirror        -> *_rerun.log
  make_final_figures_v5.py                  Figs. 1-3 from the CSV outputs                 -> figure_qa_final.txt
