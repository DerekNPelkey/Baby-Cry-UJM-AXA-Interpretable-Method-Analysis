"""Train and evaluate classifiers for the clinical targets. Run the Feature Analysis scripts first.

The data are the uniform analysis set (Preprocessing/uniformdata.py): every baby's row is the mean of all its (at least 15)
cries, so every baby mean is equally reliable and cry count cannot leak into the features. The labels
belong to babies, so each model sees one row per baby and every split keeps a baby entirely on one side.

Targets are the clinical conditions with enough cases: at least 80% power to detect d = 0.5 (see
Preprocessing/output/05_label_power/label_power.csv). The others (growth delay, asphyxia, preterm, abnormal
hearing) are logged as not analysable in 00_overview/target_feasibility.csv and skipped. Small for gestational age is inferred from weight,
gestational age and sex, so the birth_measures reference set predicts it almost by construction.

Feature sets:
	acoustic          the label-free selected features, averaged over each baby's cries
	acoustic_pca      PCA of the candidate features (after the family rule in featureengineering.py),
	                  keeping 90% of variance, fitted in each fold
	age_sex           reference: age at cry and sex. Age is kept out of the acoustic sets because it can
	                  predict a condition by itself, e.g. through longer hospital stays.
	birth_measures    reference: weight, length, head circumference, gestational age, sex. These show what a
	                  known signal looks like.

Pass --quick for a smoke test (few repeats and permutations), written to output/quick/.

Results go to one folder per target (output/<target>/, e.g. output/sga/), each with a README.md describing every
file; output/00_overview/ says which targets were modelled.

With so few cases, tuning hyperparameters would mostly fit noise, so they are fixed in advance. Classes
are balanced with sample weights. Each outer training fold uses inner cross-validation to pick its own
decision threshold (maximum Youden J) and fit a logistic calibration, so test babies influence neither.

Reported uncertainty: bootstrap intervals resample babies, and the permutation test reruns the whole
pipeline on shuffled labels.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Feature Analysis"))
from eda import CONDITION_LABELS, INK, INK_SECONDARY, MUTED, SERIES, heading, label_power, load, style
from eda import save as save_figure
from featureengineering import build_pipeline, load_feature_lists
from outputs import Outputs


QUICK = "--quick" in sys.argv
OUTPUT_DIR = HERE / "output" / ("quick" if QUICK else "")
# Clinically relevant but below the 80%-power rule: modelled anyway, and every output says "exploratory".
EXPLORATORY = {"hearing_abnormal"}
# --targets a,b runs only those targets (others keep their earlier results).
REQUESTED = next((arg.split("=", 1)[1].split(",") for arg in sys.argv if arg.startswith("--targets=")), None)
TARGET_NAMES = {
	"resuscitation": "Resuscitation at birth",
	"sga": "Small for gestational age (SGA, inferred)",
	"hearing_abnormal": "Abnormal hearing screen (exploratory: 27 cases, below the power rule)",
	"preterm": "Preterm birth (< 37 weeks)",
	"growth_delay": "Growth delay",
	"asphyxial_encephalopathy": "Asphyxial encephalopathy",
}
# What each per-target result file shows; the same text goes into the target folder's README.md.
FILES = {
	"metrics.csv": "FULL RESULT TABLE. One row per feature set x model: ROC-AUC and PR-AUC (mean over repeats) with 95% "
		"bootstrap intervals, permutation p (and Holm-corrected p for acoustic sets), mean of the shuffled-label null, "
		"precision, recall (sensitivity), specificity, F1 (and, in runs after 2026-11-15, balanced accuracy and "
		"macro-F1) and confusion counts at each fold's Youden cutoff, and calibration (Brier, Brier skill, "
		"predicted/observed, slope, intercept). The presentation metrics with intervals are in "
		"../00_overview/classification_summary.csv.",
	"metrics_per_repeat.csv": "The same metrics for every repeat of cross-validation separately.",
	"predictions.parquet": "Out-of-fold prediction for every baby, repeat, feature set and model: label, score, "
		"predicted class at the fold's cutoff, calibrated risk.",
	"permutation_null.csv": "ROC-AUC and PR-AUC of every shuffled-label run (the null distribution).",
	"logistic_coefficients.csv": "Logistic regression fitted on all babies: coefficient per standard deviation of each "
		"feature (acoustic and birth-measure sets). Describes the model; not a performance estimate.",
	"decision_tree_rules.txt": "Depth-3 decision tree fitted on all babies, as text rules on standardised features. "
		"Describes the model; not a performance estimate.",
	"performance.png": "ROC-AUC and PR-AUC with 95% bootstrap intervals for every feature set and model. Data: metrics.csv.",
	"curves.png": "ROC and precision-recall curves for the acoustic and birth-measure sets, scores averaged over repeats.",
	"calibration.png": "Calibration: predicted risk vs. observed rate in fifths of babies, per model.",
	"permutation.png": "Each model's real ROC-AUC against its shuffled-label null distribution, with permutation p.",
	"confusion.png": "Confusion matrices at each fold's cutoff, mean babies per repeat.",
	"threshold_metrics.png": "Precision, recall, specificity and F1 at each fold's cutoff, spread across repeats.",
}
OUTPUTS = Outputs(OUTPUT_DIR, "Classifier results" + (" (quick smoke test, not conclusive)" if QUICK else ""), {
	"overview": ("00_overview", "Which targets are modelled",
		"Every clinical condition with its case count and power; only analysable ones (80% power for d = 0.5) get a "
		"folder of results."),
	**{name: (name, label, f"Classifiers predicting '{label}' from one row per baby (mean of all its cries): acoustic "
		"features, acoustic PCA, and two reference sets (age and sex; birth measures). Repeated stratified 5-fold "
		"cross-validation; every split keeps a baby on one side.") for name, label in TARGET_NAMES.items()},
})
OUTER_FOLDS = 5
INNER_FOLDS = 4
REPEATS = 2 if QUICK else 20
PERMUTATIONS = 5 if QUICK else 500
BOOTSTRAPS = 50 if QUICK else 2000
PCA_VARIANCE = 0.90
SEED = 502
PROBABILITY_FLOOR = 1e-6
MODEL_COLORS = {
	"Logistic Regression": "#2a78d6",
	"Decision Tree": "#eb6834",
	"Random Forest": "#1baf7a",
	"Extra Trees": "#eda100",
	"Gradient Boosting": "#e87ba4",
}
SET_LABELS = {
	"acoustic": "Acoustic",
	"acoustic_pca": "Acoustic PCA",
	"age_sex": "Age and sex",
	"birth_measures": "Birth measures",
}
BIRTH_MEASURES = ["weight", "length", "head.circumference", "gestational_age_days", "male"]
AGE_SEX = ["age_mean", "male"]


def make_models():
	return {
		"Logistic Regression": LogisticRegression(C=0.1, max_iter=3000),
		"Decision Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=SEED),
		"Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED),
		"Extra Trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED),
		"Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=SEED),
	}


def make_pipeline(feature_set, model):
	if feature_set == "acoustic_pca":
		prepare = build_pipeline(PCA_VARIANCE)
	else:
		prepare = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
	return Pipeline([("prepare", prepare), ("model", clone(model))])


def build_table(cries, babies, features):
	table = babies.join(cries.groupby("baby")[features].mean())
	table["age_mean"] = cries.groupby("baby")["age_days"].mean()
	table["male"] = (table["sex"] == "M").astype(float)
	return table


def feature_sets(features):
	candidates, selected = load_feature_lists(features)
	return {"acoustic": selected, "acoustic_pca": candidates, "age_sex": AGE_SEX, "birth_measures": BIRTH_MEASURES}


def fit(estimator, X, y):
	return estimator.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))


def logit(probability):
	clipped = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
	return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def inner_scores(template, X, y, seed):
	"""Out-of-fold scores on the training babies, used to set the cutoff and the calibration."""
	scores = np.zeros(len(y))
	for train, test in StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X, y):
		scores[test] = fit(clone(template), X[train], y[train]).predict_proba(X[test])[:, 1]
	return scores


def youden_threshold(y, scores):
	fpr, tpr, thresholds = roc_curve(y, scores)
	return thresholds[np.argmax(tpr - fpr)]


def run_repeat(feature_set, X, y, babies, repeat):
	rows = []
	seed = SEED + repeat
	for name, model in make_models().items():
		template = make_pipeline(feature_set, model)
		for train, test in StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y):
			assert not set(babies[train]) & set(babies[test]), "a baby is in both train and test"
			scores = inner_scores(template, X[train], y[train], seed)
			threshold = youden_threshold(y[train], scores)
			calibration = LogisticRegression(C=1e6, max_iter=3000).fit(logit(scores), y[train])
			probability = fit(clone(template), X[train], y[train]).predict_proba(X[test])[:, 1]
			rows.append(pd.DataFrame({
				"feature_set": feature_set, "model": name, "repeat": repeat, "baby": babies[test], "label": y[test],
				"score": probability, "predicted": (probability >= threshold).astype(int),
				"risk": calibration.predict_proba(logit(probability))[:, 1],
			}))
	return pd.concat(rows, ignore_index=True)


def run_permutation(feature_set, X, y, index):
	rng = np.random.default_rng(SEED + 10000 + index)
	shuffled = rng.permutation(y)
	rows = []
	for name, model in make_models().items():
		template = make_pipeline(feature_set, model)
		scores = np.zeros(len(y))
		for train, test in StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED + index).split(X, shuffled):
			scores[test] = fit(clone(template), X[train], shuffled[train]).predict_proba(X[test])[:, 1]
		rows.append((feature_set, name, index, roc_auc_score(shuffled, scores), average_precision_score(shuffled, scores)))
	return rows


def calibration_line(label, risk):
	fitted = LogisticRegression(C=1e6, max_iter=3000).fit(logit(risk), label)
	return fitted.coef_[0, 0], fitted.intercept_[0]


def threshold_metrics(tp, fp, fn, tn):
	"""Metrics of the predicted classes. Macro-F1 averages the F1 of the case class and of the control class."""
	precision = tp / (tp + fp) if tp + fp else 0.0
	recall = tp / (tp + fn)
	specificity = tn / (tn + fp)
	npv = tn / (tn + fn) if tn + fn else 0.0
	f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
	f1_controls = 2 * npv * specificity / (npv + specificity) if npv + specificity else 0.0
	return {"precision": precision, "recall": recall, "specificity": specificity, "f1": f1,
		"balanced_accuracy": (recall + specificity) / 2, "macro_f1": (f1 + f1_controls) / 2}


def repeat_metrics(group):
	label, predicted, score, risk = (group[c].to_numpy() for c in ("label", "predicted", "score", "risk"))
	tp = int(((predicted == 1) & (label == 1)).sum())
	fp = int(((predicted == 1) & (label == 0)).sum())
	fn = int(((predicted == 0) & (label == 1)).sum())
	tn = int(((predicted == 0) & (label == 0)).sum())
	prevalence = label.mean()
	brier = np.mean((risk - label) ** 2)
	slope, intercept = calibration_line(label, risk)
	return pd.Series({
		"roc_auc": roc_auc_score(label, score), "pr_auc": average_precision_score(label, score),
		**threshold_metrics(tp, fp, fn, tn),
		"tn": tn, "fp": fp, "fn": fn, "tp": tp,
		"brier": brier, "brier_skill": 1 - brier / (prevalence * (1 - prevalence)),
		"predicted_over_observed": risk.mean() / prevalence, "calibration_slope": slope, "calibration_intercept": intercept,
	})


def bootstrap_interval(group, rng):
	"""Resample babies within each class, on a random repeat each time, to include split and case noise."""
	scores = group.pivot(index="baby", columns="repeat", values="score").to_numpy()
	label = group.drop_duplicates("baby").set_index("baby")["label"].reindex(group.pivot(index="baby", columns="repeat", values="score").index).to_numpy()
	cases, controls = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
	roc, pr = [], []
	for _ in range(BOOTSTRAPS):
		sample = np.concatenate([rng.choice(cases, len(cases)), rng.choice(controls, len(controls))])
		column = scores[sample, rng.integers(scores.shape[1])]
		roc.append(roc_auc_score(label[sample], column))
		pr.append(average_precision_score(label[sample], column))
	return pd.Series({
		"roc_auc_low": np.quantile(roc, 0.025), "roc_auc_high": np.quantile(roc, 0.975),
		"pr_auc_low": np.quantile(pr, 0.025), "pr_auc_high": np.quantile(pr, 0.975),
	})


def summarise(predictions, permutations):
	keys = ["feature_set", "model"]
	per_repeat = predictions.groupby(keys + ["repeat"]).apply(repeat_metrics, include_groups=False)
	summary = per_repeat.groupby(keys).mean()
	rng = np.random.default_rng(SEED)
	intervals = predictions.groupby(keys).apply(lambda group: bootstrap_interval(group, rng), include_groups=False)
	summary = summary.join(intervals)

	for metric in ("roc_auc", "pr_auc"):
		values = []
		for key, null in permutations.groupby(keys):
			values.append((*key, (1 + (null[metric] >= summary.loc[key, metric]).sum()) / (len(null) + 1)))
		p_values = pd.DataFrame(values, columns=keys + [f"{metric}_perm_p"]).set_index(keys)
		summary = summary.join(p_values)
	summary["null_roc_auc_mean"] = permutations.groupby(keys)["roc_auc"].mean()
	summary["null_pr_auc_mean"] = permutations.groupby(keys)["pr_auc"].mean()

	acoustic = summary.index.get_level_values("feature_set").str.startswith("acoustic")
	summary["roc_auc_perm_p_holm"] = np.nan
	summary.loc[acoustic, "roc_auc_perm_p_holm"] = multipletests(summary.loc[acoustic, "roc_auc_perm_p"], method="holm")[1]
	return summary, per_repeat


def describe_models(table, sets, y, name):
	"""Fit on every baby to show what the interpretable models learned. These are not performance estimates."""
	coefficients, rules = [], []
	for feature_set in ("acoustic", "birth_measures"):
		columns = sets[feature_set]
		X = table[columns].to_numpy()
		models = make_models()
		logistic = fit(make_pipeline(feature_set, models["Logistic Regression"]), X, y)
		coefficient = pd.Series(logistic.named_steps["model"].coef_[0], index=columns, name="coefficient_per_sd")
		ranked = coefficient.reindex(coefficient.abs().sort_values(ascending=False).index)
		coefficients.append(ranked.rename_axis("feature").reset_index().assign(feature_set=feature_set))
		tree = fit(make_pipeline(feature_set, models["Decision Tree"]), X, y)
		rules.append(f"{feature_set} (values are standardised)\n{export_text(tree.named_steps['model'], feature_names=columns)}")
	pd.concat(coefficients).round(4).to_csv(result_path(name, "logistic_coefficients.csv"), index=False)
	result_path(name, "decision_tree_rules.txt").write_text(f"{TARGET_NAMES[name]}\n\n" + "\n".join(rules), encoding="utf-8")


def result_path(name, file):
	"""Path of a per-target result file in output/<name>/, recorded in that folder's README."""
	return OUTPUTS.path(name, file, FILES[file])


def save(figure, name, file):
	save_figure(figure, name, file, FILES[file], outputs=OUTPUTS)


def target_heading(figure, name, cases, n, title, subtitle, y):
	"""Every classifier chart names its target, its case count and the number of babies."""
	heading(figure, f"{TARGET_NAMES[name]}: {title}", f"{cases} cases among {n} babies, one row per baby. {subtitle}", y=y)


def plot_performance(summary, prevalence, name):
	order = [(s, m) for s in SET_LABELS for m in MODEL_COLORS]
	positions, labels, position = [], [], 0
	for index, (feature_set, model) in enumerate(order):
		if index and index % len(MODEL_COLORS) == 0:
			position += 1
		positions.append(position)
		labels.append(f"{SET_LABELS[feature_set]}: {model}")
		position += 1
	figure, axes = plt.subplots(1, 2, figsize=(12, 8.5), sharey=True, gridspec_kw={"wspace": 0.08})
	for axis, metric, title, reference, reference_label in (
		(axes[0], "roc_auc", "ROC-AUC (0.5 = chance)", 0.5, "chance"), (axes[1], "pr_auc", "PR-AUC (chance = prevalence)", prevalence, "prevalence")):
		rows = summary.loc[order]
		value = rows[metric].to_numpy()
		axis.hlines(positions, rows[f"{metric}_low"], rows[f"{metric}_high"], color="#9ec5f4", linewidth=2)
		axis.scatter(value, positions, color=SERIES, s=36, zorder=3)
		axis.axvline(reference, color=INK_SECONDARY, linewidth=0.9)
		axis.text(reference, -1.1, f" {reference_label}", color=INK_SECONDARY, fontsize=8.5)
		axis.set_xlim(0, 1)
		axis.grid(axis="x")
		axis.set_axisbelow(True)
		axis.set_title(title)
		axis.set_xlabel(title.split(" (")[0])
		axis.spines["left"].set_visible(False)
	axes[0].set_yticks(positions, labels)
	axes[0].invert_yaxis()
	cases = int(round(summary["tp"].iloc[0] + summary["fn"].iloc[0]))
	target_heading(figure, name, cases, int(round(cases / prevalence)), "cross-validated performance by feature set and model",
		f"Dot: mean of {REPEATS} repeats of {OUTER_FOLDS}-fold cross-validation; line: 95% bootstrap interval over babies. "
		"Rows: feature set: model.", y=0.93)
	save(figure, name, "performance.png")


def plot_curves(predictions, prevalence, name):
	averaged = predictions.groupby(["feature_set", "model", "baby"]).agg(label=("label", "first"), score=("score", "mean")).reset_index()
	figure, axes = plt.subplots(2, 2, figsize=(11, 8.4), gridspec_kw={"hspace": 0.32, "wspace": 0.2})
	for row, feature_set in enumerate(("acoustic", "birth_measures")):
		for model, color in MODEL_COLORS.items():
			part = averaged[(averaged["feature_set"] == feature_set) & (averaged["model"] == model)]
			fpr, tpr, _ = roc_curve(part["label"], part["score"])
			precision, recall, _ = precision_recall_curve(part["label"], part["score"])
			axes[row, 0].plot(fpr, tpr, color=color, linewidth=2, label=model)
			axes[row, 1].plot(recall, precision, color=color, linewidth=2)
		axes[row, 0].plot([0, 1], [0, 1], color=MUTED, linewidth=0.9)
		axes[row, 1].axhline(prevalence, color=MUTED, linewidth=0.9)
		axes[row, 0].set_title(f"{SET_LABELS[feature_set]}: ROC")
		axes[row, 1].set_title(f"{SET_LABELS[feature_set]}: precision-recall")
		axes[row, 0].set_xlabel("False positive rate (1 - specificity)")
		axes[row, 0].set_ylabel("True positive rate (recall)")
		axes[row, 1].set_xlabel("Recall")
		axes[row, 1].set_ylabel("Precision")
		for axis in axes[row]:
			axis.grid(True)
			axis.set_axisbelow(True)
			axis.set_xlim(0, 1)
			axis.set_ylim(0, 1.02)
	axes[0, 0].legend(frameon=False, loc="lower right", fontsize=9)
	cases = int(averaged.drop_duplicates("baby")["label"].sum())
	target_heading(figure, name, cases, averaged["baby"].nunique(), "ROC and precision-recall curves",
		f"Each baby's out-of-fold score averaged over {REPEATS} repeats. Top: acoustic features; bottom: birth measures "
		"(reference). Grey: chance.", y=0.93)
	save(figure, name, "curves.png")


def plot_calibration(predictions, cases, name):
	averaged = predictions.groupby(["feature_set", "model", "baby"]).agg(label=("label", "first"), risk=("risk", "mean")).reset_index()
	figure, axes = plt.subplots(2, 5, figsize=(15, 6), gridspec_kw={"hspace": 0.4, "wspace": 0.25})
	for row, feature_set in enumerate(("acoustic", "birth_measures")):
		for axis, model in zip(axes[row], MODEL_COLORS):
			part = averaged[(averaged["feature_set"] == feature_set) & (averaged["model"] == model)]
			bins = pd.qcut(part["risk"].rank(method="first"), 5, labels=False)
			grouped = part.groupby(bins).agg(risk=("risk", "mean"), observed=("label", "mean"))
			limit = max(grouped["risk"].max(), grouped["observed"].max()) * 1.15
			axis.plot([0, limit], [0, limit], color=MUTED, linewidth=0.9)
			axis.plot(grouped["risk"], grouped["observed"], color=SERIES, linewidth=2, marker="o", markersize=5)
			axis.set_xlim(0, limit)
			axis.set_ylim(0, limit)
			axis.grid(True)
			axis.set_axisbelow(True)
			axis.set_title(f"{SET_LABELS[feature_set]}\n{model}", fontsize=9.5)
	axes[1, 2].set_xlabel("Predicted risk (quintiles of babies)")
	axes[0, 0].set_ylabel("Observed rate")
	axes[1, 0].set_ylabel("Observed rate")
	target_heading(figure, name, cases, averaged["baby"].nunique(), "calibration of the predicted risk",
		"Each point is a fifth of the babies ranked by predicted risk (averaged over repeats). Grey diagonal: perfect "
		"calibration.", y=0.98)
	save(figure, name, "calibration.png")


def target_feasibility():
	"""Every condition with its case count and power; only analysable ones are modelled."""
	power = label_power().loc[CONDITION_LABELS]
	feasibility = power[["cases", "controls", "pct", "power_d0.5", "detectable_d_at_80pct_power", "analysable"]].rename_axis("target").reset_index()
	feasibility["reason"] = np.where(feasibility["analysable"], "", "power < 0.80 to detect d = 0.5: too few cases")
	feasibility["modelled"] = np.where(feasibility["analysable"], "yes",
		np.where(feasibility["target"].isin(EXPLORATORY), "yes, exploratory (below the power rule)", "no"))
	return feasibility


def main():
	cries, babies, features = load()
	table = build_table(cries, babies, features)
	# Plain StratifiedKFold keeps babies whole only because each baby is one row.
	assert table.index.is_unique, "expected one row per baby"
	sets = feature_sets(features)

	feasibility = target_feasibility()
	feasibility.round(3).to_csv(OUTPUTS.path("overview", "target_feasibility.csv",
		"Every clinical condition: cases, controls, %, power to detect d = 0.5, smallest detectable d, whether it is "
		"modelled, and why not."), index=False)
	print(feasibility.round(3).to_string(index=False), flush=True)

	style()
	targets = feasibility.loc[feasibility["modelled"] != "no", "target"]
	if REQUESTED:
		targets = [t for t in targets if t in REQUESTED]
	for target in targets:
		name = target.replace(".", "_")
		y = table[target].to_numpy().astype(int)
		assert y.sum() >= OUTER_FOLDS, f"{target}: fewer cases than folds"
		ids = table.index.to_numpy()
		data = {feature_set: table[columns].to_numpy() for feature_set, columns in sets.items()}
		print(f"\n=== {target}: {y.sum()} cases", flush=True)

		jobs = [delayed(run_repeat)(s, data[s], y, ids, r) for s in SET_LABELS for r in range(REPEATS)]
		predictions = pd.concat(Parallel(n_jobs=-1, verbose=1)(jobs), ignore_index=True)
		predictions.to_parquet(result_path(name, "predictions.parquet"), index=False)

		jobs = [delayed(run_permutation)(s, data[s], y, i) for s in SET_LABELS for i in range(PERMUTATIONS)]
		rows = [row for result in Parallel(n_jobs=-1, verbose=1)(jobs) for row in result]
		permutations = pd.DataFrame(rows, columns=["feature_set", "model", "permutation", "roc_auc", "pr_auc"])
		permutations.to_csv(result_path(name, "permutation_null.csv"), index=False)

		summary, per_repeat = summarise(predictions, permutations)
		summary.round(4).to_csv(result_path(name, "metrics.csv"))
		per_repeat.round(4).to_csv(result_path(name, "metrics_per_repeat.csv"))
		describe_models(table, sets, y, name)

		prevalence = y.mean()
		plot_performance(summary, prevalence, name)
		plot_curves(predictions, prevalence, name)
		plot_calibration(predictions, int(y.sum()), name)

		pd.set_option("display.width", 240, "display.max_columns", 40)
		print(summary[["roc_auc", "roc_auc_low", "roc_auc_high", "pr_auc", "pr_auc_low", "pr_auc_high", "roc_auc_perm_p", "pr_auc_perm_p", "roc_auc_perm_p_holm"]].round(3).to_string())
		print(summary[["precision", "recall", "specificity", "f1", "tn", "fp", "fn", "tp"]].round(3).to_string())
		print(summary[["brier", "brier_skill", "predicted_over_observed", "calibration_slope", "calibration_intercept", "null_roc_auc_mean", "null_pr_auc_mean"]].round(3).to_string())
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
