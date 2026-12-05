# Data folder

Put the BABYCRY-UJM-AXA metadata table here as `metadata.csv` (one row per cry, 175 acoustic descriptors plus clinical
metadata). Download: Bonafos et al., Zenodo, https://doi.org/10.5281/zenodo.19205929

The cry WAV files are only needed for the frame-level GMM/HMM models (`Classifiers/sequencemodels.py`). Put them in
`BabyCryData/audio/`, or set the `BABYCRY_AUDIO` environment variable to their folder.

Nothing in this folder except this README is tracked by git.
