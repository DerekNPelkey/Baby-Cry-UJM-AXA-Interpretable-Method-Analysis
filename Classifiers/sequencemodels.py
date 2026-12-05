"""GMM and HMM classifiers on the cry audio, and tests of whether the data have the structure these models assume.

The 160 acoustic features are one summary row per cry, so they have no time axis. The audio does: every WAV is one
cry segment (2.4-94 s, median 3.4 s). This script goes back to the audio and computes frame-level MFCCs, the input
GMM and HMM models were designed for (speaker and cry recognition).

Frames. 44.1 kHz audio resampled to 16 kHz; 25 ms Hamming frames every 10 ms; 26 mel filters (50-8000 Hz); MFCC
c1-c12 plus deltas of c0-c12 (25 values). c0 (loudness) itself is left out: it depends on the distance to the
microphone. Frames more than 30 dB below the loudest frame of the cry are dropped (pauses and background).

Models. Each is a two-class generative model: one density for cases, one for controls. A cry is scored by its mean
per-frame log-likelihood ratio (case minus control), and a baby by the mean over ALL its cries, so each baby is one
score, as in trainclassifiers.py.
	gmm_ubm_64     64-component diagonal GMM (universal background model) on frames of all training babies, mean-
	               adapted (MAP, relevance 16) to case and to control frames. The standard speaker-recognition model.
	gmm_5          5-component GMM per class on the same frames as the HMM: the HMM without its time order.
	hmm_5          5-state Gaussian HMM per class, trained on whole cries (frame sequences in time order).
	               hmm_5 minus gmm_5 is what time order within a cry adds.
	cry_gmm_8      8-component GMM-UBM on the 99 selected cry-level features (one row per cry, no audio).
Training uses the same 15 random cries from every training baby (chosen without labels), so babies weigh equally.
Everything (scaling, UBM, adaptation, HMMs) is fitted on the training babies of each outer fold only. Outer folds and
label shuffles are the same as trainclassifiers.py (seeds 502 + repeat; shuffle seeds 10502 + i).

Structure checks (--structure).
	baby GMM      Gaussian mixtures with 1-8 components on the baby-level PCA scores: does BIC find groups of babies?
	cry order     an HMM over a baby's cries (cries as time steps) needs evenly spaced, ordered observations whose
	              hidden state relates to the label. Tests the gaps between cries and how much a cry resembles the
	              previous one (lag-1 correlation) against shuffled order within the baby.

Usage (from the repository root; set BABYCRY_AUDIO to the folder of WAV files first):
	python Classifiers/sequencemodels.py --extract        frame MFCCs for every cry (resumable, ~1 h)
	python Classifiers/sequencemodels.py --models         5 repeats of 5-fold CV per target (resumable)
	python Classifiers/sequencemodels.py --permutations N tuned null for every model, N shuffles per target (resumable)
	python Classifiers/sequencemodels.py --structure      baby GMM and cry-order checks
	python Classifiers/sequencemodels.py --summarise      tables and figure
Frames are cached in Classifiers/output_sequence/frames/ (about 2.5 GB, git-ignored).
"""

import argparse
import copy
import os
import sys
import time
import warnings
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from joblib import Parallel, delayed
from scipy.fft import dct, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.decomposition import PCA  # noqa: F401  (used through build_pipeline)
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trainclassifiers as tc  # noqa: E402  (same data, folds, seeds and bootstrap)
from eda import GRID, INK_SECONDARY, MUTED, SERIES, balanced_cries, heading, style  # noqa: E402
from featureengineering import build_pipeline  # noqa: E402
from outputs import Outputs  # noqa: E402

# Folder of the cry WAV files: set the BABYCRY_AUDIO environment variable, or put them in BabyCryData/audio.
AUDIO = Path(os.environ.get("BABYCRY_AUDIO", HERE.parent / "BabyCryData" / "audio"))
ROOT = HERE / "output_sequence"
FRAMES = ROOT / "frames"
RUNS = ROOT / "runs"
OUTPUTS = Outputs(ROOT, "GMM and HMM results", {
	"frames": ("01_frames", "Frame-level MFCCs from the audio",
		"How many 10 ms frames each cry gives after silence removal. Written by sequencemodels.py --extract."),
	"models": ("02_gmm_hmm_classifiers", "GMM and HMM classifiers",
		"Cross-validated ROC-AUC of GMM-UBM, GMM and HMM classifiers for each analysable outcome, against the "
		"logistic regression on the same folds. Written by sequencemodels.py --summarise."),
	"structure": ("03_data_structure", "Does the data have the structure GMMs and HMMs assume?",
		"Mixture models on babies (are there groups?) and the order and spacing of a baby's cries (can cries be HMM "
		"time steps?). Written by sequencemodels.py --structure."),
})

TARGETS = ("sga", "resuscitation")
SAMPLE_RATE = 16000
FRAME, HOP, N_FFT, N_MELS, N_CEPSTRA = 400, 160, 512, 26, 13
SILENCE_DB = 30
POOL_CRIES = 15           # training cries per baby, chosen once without labels (the minimum every baby has)
REPEATS = 5
UBM_COMPONENTS, UBM_FRAMES, CLASS_FRAMES, RELEVANCE = 64, 300_000, 500_000, 16
STATES = 5
HMM_CRIES = 1200          # training cries per class for gmm_5 / hmm_5
CRY_COMPONENTS = 8
MODELS = ["gmm_ubm_64", "gmm_5", "hmm_5", "cry_gmm_8"]
MODEL_LABELS = {"gmm_ubm_64": "GMM-UBM, 64 comp. (frames)", "gmm_5": "GMM, 5 comp. (frames, no order)",
	"hmm_5": "HMM, 5 states (frames in order)", "cry_gmm_8": "GMM-UBM, 8 comp. (cry features)"}
JOBS = 3                  # fold jobs at once; each holds ~1 GB
SEED = tc.SEED


# ---------- frames ----------

def mel_filterbank():
	mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
	hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
	edges = np.floor((N_FFT + 1) * hz(np.linspace(mel(50), mel(SAMPLE_RATE / 2), N_MELS + 2)) / SAMPLE_RATE).astype(int)
	bank = np.zeros((N_MELS, N_FFT // 2 + 1))
	for m in range(1, N_MELS + 1):
		left, centre, right = edges[m - 1], edges[m], edges[m + 1]
		bank[m - 1, left:centre] = (np.arange(left, centre) - left) / max(centre - left, 1)
		bank[m - 1, centre:right] = (right - np.arange(centre, right)) / max(right - centre, 1)
	return bank


BANK = mel_filterbank()
WINDOW = np.hamming(FRAME)


def deltas(c, width=2):
	padded = np.pad(c, ((width, width), (0, 0)), mode="edge")
	n = len(c)
	return sum(k * (padded[width + k:width + k + n] - padded[width - k:width - k + n]) for k in range(1, width + 1)) / (2 * sum(k * k for k in range(1, width + 1)))


def cry_frames(path):
	rate, x = wavfile.read(path)
	x = x.astype(np.float64)
	if x.ndim > 1:
		x = x.mean(axis=1)
	g = gcd(SAMPLE_RATE, rate)
	x = resample_poly(x, SAMPLE_RATE // g, rate // g)
	x = np.append(x[0], x[1:] - 0.97 * x[:-1])
	if len(x) < FRAME:
		x = np.pad(x, (0, FRAME - len(x)))
	n = 1 + (len(x) - FRAME) // HOP
	frames = x[np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]] * WINDOW
	power = np.abs(rfft(frames, N_FFT, axis=1)) ** 2 / N_FFT
	cepstra = dct(np.log(power @ BANK.T + 1e-10), type=2, norm="ortho", axis=1)[:, :N_CEPSTRA]
	energy = 10 * np.log10(power.sum(axis=1) + 1e-12)
	keep = energy > energy.max() - SILENCE_DB
	return np.hstack([cepstra[:, 1:], deltas(cepstra)])[keep].astype(np.float16), n


def extract_baby(baby, files):
	target = FRAMES / f"{baby}.npz"
	if target.exists():
		return None
	parts, lengths, totals = [], [], []
	for name in files:
		frames, total = cry_frames(AUDIO / name)
		parts.append(frames)
		lengths.append(len(frames))
		totals.append(total)
	np.savez(FRAMES.parent / f"{baby}.tmp.npz", X=np.concatenate(parts), lengths=np.array(lengths), totals=np.array(totals))
	(FRAMES.parent / f"{baby}.tmp.npz").replace(target)  # complete files only
	return baby


def load_cries():
	cries, babies, features = tc.load()
	return cries.sort_values(["baby", "start.window"]).reset_index(drop=True), babies, features


def extract():
	FRAMES.mkdir(parents=True, exist_ok=True)
	cries, _, _ = load_cries()
	groups = cries.groupby("baby")["file.name"].apply(list)
	todo = [b for b in groups.index if not (FRAMES / f"{b}.npz").exists()]
	print(f"{len(todo)} of {len(groups)} babies to extract", flush=True)
	began = time.time()
	for i, _ in enumerate(Parallel(n_jobs=-1, return_as="generator")(delayed(extract_baby)(b, groups[b]) for b in todo), 1):
		if i % 50 == 0:
			print(f"  {i}/{len(todo)} babies, {(time.time() - began) / 60:.1f} min", flush=True)
	build_pool(cries)
	rows = []
	for baby in groups.index:
		data = np.load(FRAMES / f"{baby}.npz")
		assert len(data["lengths"]) == len(groups[baby]), f"baby {baby}: frame file does not match its cries"
		rows.append((baby, len(data["lengths"]), int(data["lengths"].sum()), np.median(data["lengths"]), data["lengths"].sum() / data["totals"].sum()))
	stats = pd.DataFrame(rows, columns=["baby", "cries", "frames_kept", "median_frames_per_cry", "share_of_frames_kept"])
	stats.round(4).to_csv(OUTPUTS.path("frames", "frames_per_baby.csv",
		f"Per baby: cries, 10 ms frames kept after dropping frames over {SILENCE_DB} dB below the cry's loudest, median "
		"frames per cry and the share of frames kept."), index=False)
	print(stats.describe().round(2).to_string())


def build_pool(cries):
	"""The same POOL_CRIES random cries of every baby, used for all training (chosen without labels)."""
	rng = np.random.default_rng(SEED)
	X, lengths, babies, rows = [], [], [], []
	for baby, group in cries.groupby("baby"):
		data = np.load(FRAMES / f"{baby}.npz")
		starts = np.concatenate([[0], np.cumsum(data["lengths"])[:-1]])
		for c in np.sort(rng.choice(len(group), POOL_CRIES, replace=False)):
			X.append(data["X"][starts[c]:starts[c] + data["lengths"][c]])
			lengths.append(data["lengths"][c])
			babies.append(baby)
			rows.append(group.index[c])
	np.savez(ROOT / "pool.npz", X=np.concatenate(X), lengths=np.array(lengths), baby=np.array(babies), row=np.array(rows))


# ---------- models ----------

def map_adapt(ubm, X):
	"""Mean-only MAP adaptation of a diagonal GMM (Reynolds et al., 2000)."""
	counts = np.zeros(ubm.n_components)
	sums = np.zeros_like(ubm.means_)
	for chunk in np.array_split(X, max(1, len(X) // 100_000)):
		resp = ubm.predict_proba(chunk)
		counts += resp.sum(axis=0)
		sums += resp.T @ chunk
	alpha = (counts / (counts + RELEVANCE))[:, None]
	adapted = copy.deepcopy(ubm)
	adapted.means_ = alpha * sums / np.maximum(counts, 1e-10)[:, None] + (1 - alpha) * ubm.means_
	return adapted


def per_cry_mean(values, lengths):
	return np.add.reduceat(values, np.concatenate([[0], np.cumsum(lengths)[:-1]])) / lengths


def gmm_llr(case, control, X, lengths):
	return per_cry_mean(case.score_samples(X) - control.score_samples(X), lengths)


def fold_job(target, repeat, fold, train_babies, train_labels, test_babies, test_labels, permutation=None):
	seed = SEED + repeat * 100 + fold
	rng = np.random.default_rng(seed)
	with np.load(ROOT / "pool.npz") as stored:
		pool = {key: stored[key] for key in stored.files}  # an NpzFile rereads the array on every access
	cry_table = pd.read_parquet(ROOT / "cry_features.parquet")
	label_of = dict(zip(train_babies, train_labels))
	in_train = np.isin(pool["baby"], train_babies)
	cry_label = np.array([label_of.get(b, -1) for b in pool["baby"]])
	starts = np.concatenate([[0], np.cumsum(pool["lengths"])[:-1]])

	def frames_of(cries):
		return np.concatenate([pool["X"][starts[c]:starts[c] + pool["lengths"][c]] for c in cries]).astype(np.float32)

	train_cries = np.flatnonzero(in_train)
	train_frames = frames_of(train_cries)
	mean, sd = train_frames.mean(axis=0), train_frames.std(axis=0)
	scale = lambda X: (X.astype(np.float32) - mean) / sd  # noqa: E731
	frame_label = np.repeat(cry_label[train_cries], pool["lengths"][train_cries])
	train_frames = scale(train_frames)

	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		ubm = GaussianMixture(UBM_COMPONENTS, covariance_type="diag", reg_covar=1e-3, max_iter=100, random_state=seed).fit(
			train_frames[rng.choice(len(train_frames), min(UBM_FRAMES, len(train_frames)), replace=False)])
		adapted = {}
		for k in (0, 1):
			pool_k = np.flatnonzero(frame_label == k)
			adapted[k] = map_adapt(ubm, train_frames[rng.choice(pool_k, min(CLASS_FRAMES, len(pool_k)), replace=False)])

		small, hmm, dwell = {}, {}, {}
		for k in (0, 1):
			cries_k = train_cries[cry_label[train_cries] == k]
			chosen = np.sort(rng.choice(cries_k, min(HMM_CRIES, len(cries_k)), replace=False))
			X = scale(frames_of(chosen))
			small[k] = GaussianMixture(STATES, covariance_type="diag", reg_covar=1e-3, max_iter=200, random_state=seed).fit(X)
			hmm[k] = GaussianHMM(STATES, covariance_type="diag", n_iter=30, tol=1e-2, min_covar=1e-3, random_state=seed).fit(X, pool["lengths"][chosen])
			dwell[k] = 10 / (1 - np.clip(np.diag(hmm[k].transmat_), 0, 0.9999))  # mean state duration, ms

		features = [c for c in cry_table.columns if c not in ("baby", "pool")]
		train_rows = cry_table[cry_table["pool"] & cry_table["baby"].isin(train_babies)]
		cry_mean, cry_sd = train_rows[features].mean(), train_rows[features].std()
		cry_X = ((train_rows[features] - cry_mean) / cry_sd).to_numpy()
		cry_ubm = GaussianMixture(CRY_COMPONENTS, covariance_type="diag", reg_covar=1e-2, max_iter=200, random_state=seed).fit(cry_X)
		cry_labels = train_rows["baby"].map(label_of).to_numpy()
		cry_models = {k: map_adapt(cry_ubm, cry_X[cry_labels == k]) for k in (0, 1)}

	rows = []
	for baby, label in zip(test_babies, test_labels):
		with np.load(FRAMES / f"{baby}.npz") as data:
			X, lengths = scale(data["X"]), data["lengths"]
		hmm_scores = np.empty(len(lengths))
		position = 0
		for i, n in enumerate(lengths):
			cry = X[position:position + n]
			hmm_scores[i] = (hmm[1].score(cry) - hmm[0].score(cry)) / n
			position += n
		test_cries = ((cry_table.loc[cry_table["baby"] == baby, features] - cry_mean) / cry_sd).to_numpy()
		rows.append({"target": target, "repeat": repeat, "fold": fold, "permutation": permutation, "baby": baby, "label": label,
			"gmm_ubm_64": gmm_llr(adapted[1], adapted[0], X, lengths).mean(),
			"gmm_5": gmm_llr(small[1], small[0], X, lengths).mean(),
			"hmm_5": hmm_scores.mean(),
			"cry_gmm_8": (cry_models[1].score_samples(test_cries) - cry_models[0].score_samples(test_cries)).mean(),
			"hmm_dwell_ms_controls": float(np.median(dwell[0])), "hmm_dwell_ms_cases": float(np.median(dwell[1]))})
	return pd.DataFrame(rows)


def prepare_cry_table():
	"""The 99 selected features per cry, in the same order as the frame files, with the training-pool flag."""
	target = ROOT / "cry_features.parquet"
	if target.exists():
		return
	cries, babies, features = load_cries()
	selected = tc.feature_sets(features)["acoustic"]
	table = cries[["baby"] + selected].copy()
	table["pool"] = False
	table.loc[np.load(ROOT / "pool.npz")["row"], "pool"] = True
	table.to_parquet(target, index=False)


def baby_table():
	cries, babies, features = load_cries()
	return tc.build_table(cries, babies, features)


def run_models(permutations):
	prepare_cry_table()
	table = baby_table()
	ids = table.index.to_numpy()
	RUNS.mkdir(parents=True, exist_ok=True)
	work = []
	for target in TARGETS:
		y = table[target].to_numpy().astype(int)
		if permutations:
			for i in range(permutations):
				if not (RUNS / f"{target}_perm_{i:03d}.parquet").exists():
					work.append((target, None, i, np.random.default_rng(SEED + 10000 + i).permutation(y), SEED + i))
		else:
			for r in range(REPEATS):
				if not (RUNS / f"{target}_repeat_{r:02d}.parquet").exists():
					work.append((target, r, None, y, SEED + r))
	print(f"{len(work)} runs to do ({len(work) * tc.OUTER_FOLDS} fold jobs, {JOBS} at a time)", flush=True)
	for target, repeat, permutation, labels, split_seed in work:
		began = time.time()
		folds = StratifiedKFold(tc.OUTER_FOLDS, shuffle=True, random_state=split_seed).split(ids, labels)
		jobs = [delayed(fold_job)(target, repeat if repeat is not None else 0, f, ids[tr], labels[tr], ids[te], labels[te], permutation)
			for f, (tr, te) in enumerate(folds)]
		result = pd.concat(Parallel(n_jobs=JOBS)(jobs), ignore_index=True)
		name = f"{target}_repeat_{repeat:02d}" if permutation is None else f"{target}_perm_{permutation:03d}"
		result.to_parquet(RUNS / f"{name}.parquet", index=False)
		aucs = {m: round(roc_auc_score(result["label"], result[m]), 3) for m in MODELS}
		print(f"{name}: {aucs} in {(time.time() - began) / 60:.1f} min", flush=True)


# ---------- structure ----------

def structure():
	cries, babies, features = load_cries()
	table = tc.build_table(cries, babies, features)
	candidates = tc.feature_sets(features)["acoustic_pca"]
	scores = build_pipeline(tc.PCA_VARIANCE).fit_transform(table[candidates])
	rows = []
	for covariance in ("full", "diag"):
		for k in range(1, 9):
			gmm = GaussianMixture(k, covariance_type=covariance, n_init=5, reg_covar=1e-4, random_state=SEED).fit(scores)
			labels = gmm.predict(scores)
			rows.append({"covariance": covariance, "components": k, "bic": gmm.bic(scores), "aic": gmm.aic(scores),
				"smallest_cluster": int(np.bincount(labels, minlength=k).min()),
				"ari_with_sga": adjusted_rand_score(table["sga"], labels) if k > 1 else np.nan})
	bic = pd.DataFrame(rows)
	bic["best_by_bic"] = bic["bic"] == bic.groupby("covariance")["bic"].transform("min")
	bic.round(3).to_csv(OUTPUTS.path("structure", "baby_gmm_bic.csv",
		f"Gaussian mixtures with 1-8 components (full and diagonal covariance) on the {scores.shape[1]} baby-level PCA "
		"scores (90% variance of the candidate features, 873 babies): BIC, AIC, size of the smallest cluster, adjusted "
		"Rand index with SGA, and the BIC-best number of components."), index=False)

	ordered = cries.sort_values(["baby", "start.window"])
	gap = ordered.groupby("baby")["start.window"].diff().dt.total_seconds()
	selected = tc.feature_sets(features)["acoustic"]
	z = ordered[selected].groupby(ordered["baby"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-12)).to_numpy()
	same_baby = ordered["baby"].to_numpy()[1:] == ordered["baby"].to_numpy()[:-1]

	def lag1(values, mask):
		a, b = values[:-1][mask], values[1:][mask]
		return np.nanmedian([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(values.shape[1])])

	gaps = gap.to_numpy()[1:]
	result = {"cries": len(ordered), "babies": ordered["baby"].nunique(),
		"gap_s_p05": np.nanquantile(gaps, 0.05), "gap_s_median": np.nanmedian(gaps), "gap_s_p95": np.nanquantile(gaps, 0.95),
		"gap_s_max_hours": np.nanmax(gaps) / 3600, "gap_cv": np.nanstd(gaps) / np.nanmean(gaps),
		"share_gaps_over_10min": np.nanmean(gaps[same_baby] > 600),
		"lag1_rho_all": lag1(z, same_baby), "lag1_rho_gap_under_30s": lag1(z, same_baby & (gaps < 30)),
		"lag1_rho_gap_over_10min": lag1(z, same_baby & (gaps > 600))}
	rng = np.random.default_rng(SEED)
	shuffled_order = ordered.assign(_r=rng.random(len(ordered))).sort_values(["baby", "_r"]).index
	z_shuffled = pd.DataFrame(z, index=ordered.index).loc[shuffled_order].to_numpy()
	result["lag1_rho_shuffled_order"] = lag1(z_shuffled, same_baby)
	pd.Series(result).to_csv(OUTPUTS.path("structure", "cry_order.csv",
		"Can a baby's cries be HMM time steps? Gaps between consecutive cries of a baby (seconds; coefficient of "
		"variation; share over 10 min) and the median lag-1 correlation of consecutive cries (features standardised "
		"within baby), overall, for gaps under 30 s and over 10 min, and after shuffling the order within each baby."),
		header=["value"], float_format="%.4g")
	print(bic[bic["best_by_bic"]].round(3).to_string(index=False))
	print(pd.Series(result).round(4).to_string())


# ---------- summary ----------

def summarise():
	runs = [pd.read_parquet(p) for p in RUNS.glob("*_repeat_*.parquet")]
	if not runs:
		print("No model runs yet.")
		return
	predictions = pd.concat(runs, ignore_index=True)
	perms = list(RUNS.glob("*_perm_*.parquet"))
	null = pd.concat([pd.read_parquet(p) for p in perms], ignore_index=True) if perms else None
	fixed = {t: pd.read_csv(HERE / "output" / t / "metrics_per_repeat.csv").query("feature_set == 'acoustic' and model == 'Logistic Regression'").set_index("repeat")["roc_auc"]
		for t in TARGETS}
	rng = np.random.default_rng(SEED)
	rows = []
	for target, group in predictions.groupby("target"):
		repeats = sorted(group["repeat"].unique())
		baseline = fixed[target].reindex(repeats)
		for model in MODELS:
			per_repeat = group.groupby("repeat").apply(lambda g: pd.Series({"roc_auc": roc_auc_score(g["label"], g[model]),
				"pr_auc": average_precision_score(g["label"], g[model])}), include_groups=False)
			long = group[["baby", "repeat", "label"]].assign(score=group[model])
			row = {"target": target, "model": model, "repeats": len(repeats), **per_repeat.mean().to_dict(),
				**tc.bootstrap_interval(long, rng).to_dict(), "logistic_regression_roc_auc_same_repeats": baseline.mean(),
				"minus_logistic_regression": (per_repeat["roc_auc"] - baseline).mean(),
				"prevalence": group.drop_duplicates("baby")["label"].mean()}
			if null is not None and (null["target"] == target).any():
				aucs = null[null["target"] == target].groupby("permutation").apply(lambda g: roc_auc_score(g["label"], g[model]), include_groups=False)
				row.update({"permutations": len(aucs), "null_roc_auc_mean": aucs.mean(), "roc_auc_perm_p": (1 + (aucs >= row["roc_auc"]).sum()) / (len(aucs) + 1)})
			rows.append(row)
	results = pd.DataFrame(rows)
	if "roc_auc_perm_p" in results:
		for target, group in results.groupby("target"):
			results.loc[group.index, "roc_auc_perm_p_holm"] = multipletests(group["roc_auc_perm_p"], method="holm")[1]
	dwell = predictions.drop_duplicates(["target", "repeat", "fold"])[["target", "hmm_dwell_ms_controls", "hmm_dwell_ms_cases"]].groupby("target").median()
	results = results.join(dwell, on="target")
	results.round(4).to_csv(OUTPUTS.path("models", "gmm_hmm_results.csv",
		f"Per outcome and model: ROC-AUC and PR-AUC (mean of {REPEATS} repeats of 5-fold CV by baby), 95% bootstrap "
		"interval, logistic regression on the same repeats and the difference, permutation p and Holm p across the 4 "
		"models (when run), and the median HMM state duration in ms."), index=False)
	plot(results)
	pd.set_option("display.width", 220, "display.max_columns", 20)
	print(results.drop(columns=[c for c in results if c.startswith("pr_auc")]).round(3).to_string(index=False))


def plot(results):
	style()
	figure, axes = plt.subplots(1, len(TARGETS), figsize=(12, 3.6), sharex=True, gridspec_kw={"wspace": 0.08})
	for axis, target in zip(axes, TARGETS):
		group = results[results["target"] == target].set_index("model").reindex(MODELS[::-1])
		positions = np.arange(len(group))
		axis.hlines(positions, group["roc_auc_low"], group["roc_auc_high"], color=SERIES, linewidth=2)
		axis.scatter(group["roc_auc"], positions, color=SERIES, s=40, zorder=3, edgecolor="white", linewidth=2)
		for position, value in zip(positions, group["roc_auc"]):
			axis.text(value, position + 0.22, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK_SECONDARY)
		axis.axvline(0.5, color=MUTED, linewidth=0.9)
		baseline = group["logistic_regression_roc_auc_same_repeats"].iloc[0]
		axis.axvline(baseline, color=INK_SECONDARY, linewidth=0.9, linestyle="--")
		axis.text(baseline, len(group) - 0.4, f"logistic regression {baseline:.2f} ", fontsize=8.5, color=INK_SECONDARY, va="bottom", ha="right")
		axis.set_yticks(positions, [MODEL_LABELS[m] for m in group.index])
		axis.set_title(f"{tc.TARGET_NAMES.get(target, target)} ({int(round(group['prevalence'].iloc[0] * 873))} cases)", fontsize=10)
		axis.set_xlabel("ROC-AUC (95% bootstrap interval)")
		axis.grid(axis="x", color=GRID)
		axis.set_axisbelow(True)
		axis.set_ylim(-0.6, len(group) - 0.1)
	axes[1].set_yticklabels([])
	heading(figure, "GMM and HMM classifiers on the cry audio",
		f"873 babies; {REPEATS} repeats of 5-fold CV by baby (same folds as the other classifiers). Frame models use 25 ms MFCC frames from "
		"the WAV files; each baby is scored by the mean log-likelihood ratio over all its cries.\nGray line: chance. Dashed: "
		"logistic regression on the 99 cry features, same repeats.", y=1.02)
	figure.savefig(OUTPUTS.path("models", "gmm_hmm_roc_auc.png",
		"ROC-AUC with 95% bootstrap interval of each GMM/HMM model per outcome, with chance and the logistic regression "
		"on the same folds. Data: gmm_hmm_results.csv."), dpi=170, bbox_inches="tight")
	plt.close(figure)


def main():
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("--extract", action="store_true")
	parser.add_argument("--models", action="store_true")
	parser.add_argument("--permutations", type=int, default=0)
	parser.add_argument("--structure", action="store_true")
	parser.add_argument("--summarise", action="store_true")
	args = parser.parse_args()
	if args.extract:
		extract()
	if args.models:
		run_models(0)
	if args.permutations:
		run_models(args.permutations)
	if args.structure:
		structure()
	if args.summarise:
		summarise()


if __name__ == "__main__":
	main()
