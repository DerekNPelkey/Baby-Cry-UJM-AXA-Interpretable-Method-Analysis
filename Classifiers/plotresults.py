"""Draw every classifier chart from saved results, without retraining.

Run after trainclassifiers.py (pass --quick to read its quick run). For each modelled target, reads and writes
Classifiers/output/<target>/ (README.md there describes every file):
	performance.png        ROC-AUC and PR-AUC with 95% bootstrap intervals (redrawn from metrics.csv)
	curves.png             ROC and precision-recall curves
	calibration.png        predicted risk vs. observed rate
	permutation.png        each model's score against its shuffled-label null
	confusion.png          confusion matrices, averaged over repeats
	threshold_metrics.png  precision, recall, specificity and F1

Results written by an older version into one flat folder (<target>_metrics.csv, ...) are first moved into
their target folder, so earlier runs get the same layout and labels.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

from trainclassifiers import (BOOTSTRAPS, FILES, INK, INK_SECONDARY, MODEL_COLORS, OUTER_FOLDS, OUTPUT_DIR, OUTPUTS, PERMUTATIONS,
	REPEATS, SEED, SERIES, SET_LABELS, TARGET_NAMES, plot_calibration, plot_curves, plot_performance, result_path, save, style,
	target_heading, threshold_metrics)
from eda import GRID, heading  # noqa: E402  (trainclassifiers puts Feature Analysis on the path)
from eda import save as save_figure  # noqa: E402

PRESENTED = {"roc_auc": "ROC-AUC", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1",
	"recall": "Sensitivity", "specificity": "Specificity"}


BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
KEYS = ["feature_set", "model"]


def organise_flat_outputs():
	"""Move <target>_<file> from the output root into output/<target>/<file>, recording each in the README."""
	for name in TARGET_NAMES:
		for file in FILES:
			old = OUTPUT_DIR / f"{name}_{file}"
			if old.exists():
				new = result_path(name, file)
				if new.exists():
					new.unlink()
				old.replace(new)
	old = OUTPUT_DIR / "target_feasibility.csv"
	if old.exists():
		new = OUTPUTS.path("overview", "target_feasibility.csv",
			"Every clinical condition: cases, controls, %, power to detect d = 0.5, smallest detectable d, whether it is "
			"modelled, and why not.")
		if new.exists():
			new.unlink()
		old.replace(new)


def repeat_counts(group):
	label, predicted = group["label"].to_numpy(), group["predicted"].to_numpy()
	tp = ((predicted == 1) & (label == 1)).sum()
	fp = ((predicted == 1) & (label == 0)).sum()
	fn = ((predicted == 0) & (label == 1)).sum()
	tn = ((predicted == 0) & (label == 0)).sum()
	precision = tp / (tp + fp) if tp + fp else 0.0
	recall = tp / (tp + fn)
	return pd.Series({
		"roc_auc": roc_auc_score(label, group["score"]), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
		"precision": precision, "recall": recall, "specificity": tn / (tn + fp),
		"f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
	})


def plot_permutation(summary, null, name, cases, n):
	figure, axes = plt.subplots(len(SET_LABELS), len(MODEL_COLORS), figsize=(15, 10.5), sharex=True, gridspec_kw={"hspace": 0.45, "wspace": 0.12})
	for row, (feature_set, set_label) in enumerate(SET_LABELS.items()):
		for column, model in enumerate(MODEL_COLORS):
			axis = axes[row, column]
			values = null[(null["feature_set"] == feature_set) & (null["model"] == model)]["roc_auc"]
			observed = summary.loc[(feature_set, model), "roc_auc"]
			p_value = (1 + (values >= observed).sum()) / (len(values) + 1)
			axis.hist(values, bins=24, color="#9ec5f4", edgecolor="#fcfcfb", linewidth=0.4)
			axis.axvline(observed, color=INK, linewidth=2)
			axis.set_title(f"AUC {observed:.2f}, p = {p_value:.3f}", fontsize=9.5)
			axis.set_yticks([])
			axis.spines["left"].set_visible(False)
			axis.set_xlim(0.2, 1)
			if row == 0:
				axis.text(0, 1.3, model, transform=axis.transAxes, fontsize=10.5, color=INK, fontweight="bold")
			if column == 0:
				axis.set_ylabel(set_label, color=INK_SECONDARY)
	axes[-1, 2].set_xlabel("ROC-AUC")
	n_null = int(null.groupby(KEYS).size().iloc[0])
	target_heading(figure, name, cases, n, "do the real scores beat shuffled labels?",
		f"Bars: ROC-AUC of {n_null} runs with shuffled labels (the null). Black line: real labels, mean of {REPEATS} repeats. "
		"p = share of null runs at least as high (uncorrected; Holm-corrected p in metrics.csv).", y=0.95)
	save(figure, name, "permutation.png")


def plot_confusion(summary, name, cases, n):
	figure, axes = plt.subplots(len(SET_LABELS), len(MODEL_COLORS), figsize=(14, 12), gridspec_kw={"hspace": 0.32, "wspace": 0.12})
	for row, (feature_set, set_label) in enumerate(SET_LABELS.items()):
		for column, model in enumerate(MODEL_COLORS):
			axis = axes[row, column]
			cells = summary.loc[(feature_set, model)]
			counts = np.array([[cells["tn"], cells["fp"]], [cells["fn"], cells["tp"]]])
			share = counts / counts.sum(axis=1, keepdims=True)  # by actual class, or the few cases vanish
			axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
			for y in range(2):
				for x in range(2):
					axis.text(x, y, f"{counts[y, x]:.1f}\n({share[y, x]:.0%})", ha="center", va="center", fontsize=9.5,
						color="#ffffff" if share[y, x] > 0.55 else INK)
			axis.set_xticks([0, 1], ["No", "Yes"] if row == len(SET_LABELS) - 1 else ["", ""])
			axis.set_yticks([0, 1], ["No", "Yes"] if column == 0 else ["", ""])
			for side in axis.spines.values():
				side.set_visible(False)
			if row == 0:
				axis.set_title(model, fontsize=10.5)
			if column == 0:
				axis.set_ylabel(f"{set_label}\nActual", color=INK_SECONDARY)
			if row == len(SET_LABELS) - 1:
				axis.set_xlabel("Predicted")
	target_heading(figure, name, cases, n, "confusion matrices at each fold's cutoff",
		f"Cells: mean babies per repeat ({REPEATS} repeats), with the share of each actual class (row) in brackets; "
		"shading follows that share. Cutoff: Youden J chosen inside each training fold.", y=0.92)
	save(figure, name, "confusion.png")


def plot_threshold_metrics(per_repeat, name, cases, n):
	order = [(s, m) for s in SET_LABELS for m in MODEL_COLORS]
	positions, labels, position = [], [], 0
	for index, (feature_set, model) in enumerate(order):
		if index and index % len(MODEL_COLORS) == 0:
			position += 1
		positions.append(position)
		labels.append(f"{SET_LABELS[feature_set]}: {model}")
		position += 1
	grouped = per_repeat.groupby(KEYS)
	figure, axes = plt.subplots(1, 4, figsize=(15, 8.5), sharey=True, gridspec_kw={"wspace": 0.12})
	for axis, metric, title in zip(axes, ("precision", "recall", "specificity", "f1"), ("Precision", "Recall (sensitivity)", "Specificity", "F1")):
		mean = grouped[metric].mean().reindex(order).to_numpy()
		low = grouped[metric].quantile(0.025).reindex(order).to_numpy()
		high = grouped[metric].quantile(0.975).reindex(order).to_numpy()
		axis.hlines(positions, low, high, color="#9ec5f4", linewidth=2)
		axis.scatter(mean, positions, color=SERIES, s=30, zorder=3)
		axis.set_xlim(0, 1)
		axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
		axis.set_xlabel(title.split(" (")[0])
		axis.grid(axis="x")
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)
		axis.set_title(title)
	axes[0].set_yticks(positions, labels)
	axes[0].invert_yaxis()
	target_heading(figure, name, cases, n, "precision, recall, specificity and F1 at each fold's cutoff",
		f"Dot: mean over {REPEATS} repeats of {OUTER_FOLDS}-fold cross-validation; line: middle 95% of repeats "
		"(split-to-split spread, not case uncertainty).", y=0.93)
	save(figure, name, "threshold_metrics.png")


def class_metrics(label, predicted):
	tp = int(((predicted == 1) & (label == 1)).sum())
	fp = int(((predicted == 1) & (label == 0)).sum())
	fn = int(((predicted == 0) & (label == 1)).sum())
	tn = int(((predicted == 0) & (label == 0)).sum())
	return threshold_metrics(tp, fp, fn, tn)


def presentation_rows(name, predictions, metrics, rng):
	"""The five presented metrics per feature set x model: mean over repeats and a 95% bootstrap interval over babies
	(cases and controls resampled separately, on a random repeat each time, as for ROC-AUC in metrics.csv)."""
	rows = []
	for key, group in predictions.groupby(KEYS):
		predicted = group.pivot(index="baby", columns="repeat", values="predicted")
		label = group.drop_duplicates("baby").set_index("baby")["label"].reindex(predicted.index).to_numpy()
		predicted = predicted.to_numpy()
		per_repeat = pd.DataFrame([class_metrics(label, predicted[:, r]) for r in range(predicted.shape[1])])
		cases, controls = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
		draws = []
		for _ in range(BOOTSTRAPS):
			sample = np.concatenate([rng.choice(cases, len(cases)), rng.choice(controls, len(controls))])
			draws.append(class_metrics(label[sample], predicted[sample, rng.integers(predicted.shape[1])]))
		draws = pd.DataFrame(draws)
		result = metrics.loc[key]
		row = {"target": TARGET_NAMES[name], "feature_set": SET_LABELS[key[0]], "model": key[1], "babies": len(label),
			"cases": int(label.sum()), "roc_auc": result["roc_auc"], "roc_auc_low": result["roc_auc_low"], "roc_auc_high": result["roc_auc_high"]}
		for metric in ("balanced_accuracy", "macro_f1", "recall", "specificity"):
			row[metric] = per_repeat[metric].mean()
			row[f"{metric}_low"], row[f"{metric}_high"] = draws[metric].quantile([0.025, 0.975])
		row["roc_auc_perm_p"] = result["roc_auc_perm_p"]
		row["roc_auc_perm_p_holm"] = result["roc_auc_perm_p_holm"]
		rows.append(row)
	return rows


def plot_overview(table):
	"""Best model per feature set (by ROC-AUC) for every target, on the five presented metrics."""
	best = table.loc[table.groupby(["target", "feature_set"], sort=False)["roc_auc"].idxmax()]
	labels = [f"{t}\n{s}: {m}" for t, s, m in zip(best["target"], best["feature_set"], best["model"])]
	positions = np.arange(len(best))
	figure, axes = plt.subplots(1, len(PRESENTED), figsize=(17, 0.55 * len(best) + 2.4), sharey=True, gridspec_kw={"wspace": 0.14})
	colors = {"Acoustic": SERIES, "Acoustic PCA": "#86b6ef", "Age and sex": "#eda100", "Birth measures": "#1baf7a"}
	for axis, (metric, title) in zip(axes, PRESENTED.items()):
		color = [colors[s] for s in best["feature_set"]]
		axis.hlines(positions, best[f"{metric}_low"], best[f"{metric}_high"], color=color, linewidth=2, alpha=0.5)
		axis.scatter(best[metric], positions, color=color, s=30, zorder=3)
		if metric in ("roc_auc", "balanced_accuracy"):
			axis.axvline(0.5, color=INK_SECONDARY, linewidth=0.9)
		axis.set_xlim(-0.02, 1.02)
		axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
		axis.set_title(title)
		axis.set_xlabel(title)
		axis.grid(axis="x", color=GRID)
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)
	axes[0].set_yticks(positions, labels, fontsize=8.5)
	axes[0].invert_yaxis()
	heading(figure, "Classification overview: the five presented metrics for every target",
		f"Best of 5 models per feature set by ROC-AUC (selection covered by the Holm-corrected permutation p in "
		f"classification_summary.csv). Dot: mean of {REPEATS} repeats of {OUTER_FOLDS}-fold cross-validation; line: "
		"95% bootstrap interval over babies.\nThreshold metrics use each fold's Youden cutoff, chosen on training babies "
		"only. Line at 0.5: chance for ROC-AUC and balanced accuracy.", y=0.95)
	save_figure(figure, "overview", "classification_overview.png",
		"ROC-AUC, balanced accuracy, macro-F1, sensitivity and specificity with 95% intervals for the best model per "
		"feature set and target. Data: classification_summary.csv.", outputs=OUTPUTS)


def main():
	style()
	organise_flat_outputs()
	rng = np.random.default_rng(SEED)
	presentation = []
	for name in TARGET_NAMES:
		folder = OUTPUT_DIR / name
		if not (folder / "predictions.parquet").exists():
			continue
		predictions = pd.read_parquet(folder / "predictions.parquet")
		null = pd.read_csv(folder / "permutation_null.csv")
		metrics = pd.read_csv(folder / "metrics.csv", index_col=KEYS)
		labels = predictions.drop_duplicates("baby")["label"]
		cases, n = int(labels.sum()), len(labels)
		per_repeat = predictions.groupby(KEYS + ["repeat"]).apply(repeat_counts, include_groups=False)
		summary = per_repeat.groupby(KEYS).mean()
		plot_performance(metrics, cases / n, name)
		plot_curves(predictions, cases / n, name)
		plot_calibration(predictions, cases, name)
		plot_permutation(summary, null, name, cases, n)
		plot_confusion(summary, name, cases, n)
		plot_threshold_metrics(per_repeat, name, cases, n)
		presentation += presentation_rows(name, predictions, metrics, rng)
		print(f"{name}: wrote charts to {folder}")
	table = pd.DataFrame(presentation)
	table.to_csv(OUTPUTS.path("overview", "classification_summary.csv",
		"PRESENTATION TABLE. Every target x feature set x model: babies, cases, ROC-AUC, balanced accuracy, macro-F1, "
		"sensitivity and specificity, each with a 95% bootstrap interval over babies, and the permutation p for ROC-AUC "
		"(raw and Holm-corrected across the 10 acoustic combinations)."), index=False, float_format="%.4g")
	plot_overview(table)
	pd.set_option("display.width", 240, "display.max_columns", 30)
	print(table.round(3).to_string(index=False))


if __name__ == "__main__":
	main()
