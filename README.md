# Newborn Cry Biomarker Analysis with Interpretable Classical ML

Code for the paper *Newborn Cry Biomarker Analysis with Interpretable Classical ML*. It tests whether acoustic
descriptors of newborn cries predict neonatal characteristics in the BABYCRY-UJM-AXA dataset (107,312 cries from
1,025 newborns; 103,223 cries from 873 babies after cleaning and a 15-cry minimum), using interpretable classical
models and validation that never splits a baby between training and test.

**Main results:** the cry carries a small but real signal for small-for-gestational-age status (ROC-AUC 0.69, 95% CI
0.62-0.75) and weakly predicts a weight-for-gestational-age z-score (R² ≈ 0.15), shows no detectable signal for
resuscitation or hearing screening, and adds nothing once birth weight is known. Recording site is visible in the
cry but does not explain the SGA signal.

## Data

Download the dataset from Zenodo (Bonafos et al., https://doi.org/10.5281/zenodo.19205929) and place the metadata
table at `BabyCryData/metadata.csv`. The WAV files are needed only for the frame-level GMM/HMM models: put them in
`BabyCryData/audio/` or set `BABYCRY_AUDIO` to their folder. No data are included in this repository.

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.13 on Windows. All randomness is seeded (seed base 502).

## Run order

Run from the repository root. Each step reads the previous step's outputs; every script writes its results to an
`output*/` folder next to it, with a README describing each file.

| Step | Command | Paper | Time* |
|---|---|---|---|
| 1 | `python Preprocessing/cleanmetadata.py` | II-B cleaning, Table I | < 1 min |
| 2 | `python Preprocessing/uniformdata.py` | II-C to II-E: 15-cry minimum (Spearman-Brown), imputation, power, inferred SGA, Table II | 1 min |
| 3 | `python "Feature Analysis/eda.py"` | ICC, cohort table, condition vs. rest tests (Mann-Whitney, Cohen's d, FDR) | < 1 min |
| 4 | `python "Feature Analysis/featureengineering.py"` | III: family rule, greedy selection (160 → 106 → 99), PCA, Table III | < 1 min |
| 5 | `python "Feature Analysis/correlationheatmaps.py"` | clinical tables used by step 6 | < 1 min |
| 6 | `python "Feature Analysis/pcamethods.py"` | Fig. 3: Random Forest ROC-AUC per label (site confound); no clusters of babies | 5 min |
| 7 | `python Classifiers/trainclassifiers.py` | IV-A to IV-E, V-A, V-B, V-E: Table V, permutation tests, coefficients, overfitting | ~5 h |
| 8 | `python Classifiers/plotresults.py` | Fig. 1 and the per-target figures | < 1 min |
| 9 | `python Regression/trainregressors.py` | V-C: Table VI, growth z-score | ~5 min |
| 10 | `python Regression/growthbeyondweight.py` | IV-F, V-D: does the cry add anything beyond birth weight? Fig. 2 | minutes |
| 11 | `python Classifiers/gridsearch.py --repeats` then `--summarise` | V-F: nested grid search, tuned vs. fixed settings | ~2 h |
| 12 | `python Classifiers/sequencemodels.py --extract`, `--structure`, `--models`, `--summarise` | IV-G, V-G: frame MFCCs, GMM-UBM, GMM and HMM, Table VII | ~10 min extract, ~1.5 h models |
| 13 | `python Classifiers/confoundchecks.py` | V-H: within-site / recorder / sex normalisation; excluded-baby comparison (VI-B) | ~15 min |

\*On a 12-core desktop. `trainclassifiers.py`, `trainregressors.py` and `growthbeyondweight.py` accept `--quick` for
a few-minute smoke test (not conclusive). `gridsearch.py` and `sequencemodels.py` are resumable: rerun the same command
and finished work is skipped.

## Design rules (all scripts)

- **One row per baby.** Clinical labels belong to babies, so each baby is the mean of all its eligible cries.
- **No leakage.** Standardisation, PCA, thresholds (Youden's J), calibration, penalties and grid searches are fitted
  on the training babies of each fold only. Only label-free steps (feature reduction, the SGA reference model,
  imputation) use all babies.
- **Repeated subject-wise CV.** 20 repeats of stratified 5-fold CV; 2,000 bootstrap resamples of babies; 500-shuffle
  permutation tests rerunning the whole pipeline, Holm-corrected across the ten acoustic model/feature-set combinations.
- **Only analysable labels.** A binary label is modelled only with at least 80% power to detect d = 0.5.

## Layout

```
Preprocessing/     cleanmetadata.py, uniformdata.py
Feature Analysis/  outputs.py (result folders and READMEs), eda.py (shared loaders, ICC, plotting style),
                   featureengineering.py, correlationheatmaps.py, pcamethods.py
Classifiers/       trainclassifiers.py, plotresults.py, gridsearch.py, sequencemodels.py, confoundchecks.py
Regression/        trainregressors.py, growthbeyondweight.py
BabyCryData/       put metadata.csv (and optionally audio/) here
```

## License

GNU General Public License v2.0; see [LICENSE](LICENSE).
