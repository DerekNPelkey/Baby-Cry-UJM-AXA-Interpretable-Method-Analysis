"""Regression: how well does the cry predict growth restriction on a continuous scale? Run Feature Analysis first.

Target: the weight-for-gestational-age z-score (SD; the continuous measure behind the SGA label). Birth size and
gestational age are not targets: they are known at delivery, before any cry. One row per baby: each
acoustic feature is the mean of all its cries. Babies whose target value was imputed are left out of that
target, because the imputation used acoustic components and would make the test circular.

Feature sets (as for the classifiers):
	acoustic         the label-free selected features
	acoustic_pca     PCA of the candidate features keeping 90% of variance, fitted in each training fold
	age_sex          reference: age at cry and sex
	birth_measures   reference: the other birth measures and sex, leaving out every column that defines the
	                 target (weight-for-GA z is defined by weight and gestational age, so both are left out)

Models: ridge regression (penalty chosen by efficient leave-one-out inside each training fold), decision tree
(depth 3), random forest and extra trees (150 trees each), and gradient boosting (100 depth-2 trees), all with
settings fixed in advance. Tree counts and the 100 permutations were set to fit a 5-hour compute budget.

Evaluation: 20 repeats of 5-fold cross-validation; every split keeps a baby on one side. Per repeat, the
out-of-fold predictions give MAE, RMSE, Pearson r and Spearman rho, and the same errors for the baseline that
predicts the training-fold mean (MAE skill = 1 - MAE / baseline MAE). 95% intervals: bootstrap over babies.
Significance: the whole pipeline is rerun on shuffled targets for the acoustic sets. Each combination gets a raw
permutation p, and a family-wise p (Westfall-Young max-T across the 10 acoustic model/set combinations).

Pass --quick for a smoke test (output/quick/), --replot to redraw charts from saved results.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Feature Analysis"))
from eda import GRID, INK, INK_SECONDARY, MUTED, SERIES, SURFACE, heading, load, style  # noqa: E402
from eda import save as save_figure  # noqa: E402
from featureengineering import build_pipeline, load_feature_lists  # noqa: E402
from outputs import Outputs  # noqa: E402


QUICK = "--quick" in sys.argv
REPLOT = "--replot" in sys.argv
OUTPUT_DIR = HERE / "output" / ("quick" if QUICK else "")
FOLDS = 5
REPEATS = 2 if QUICK else 20
PERMUTATIONS = 10 if QUICK else 100  # 100: smallest family-wise p is 1/101 = 0.0099 (set by the 5-hour compute budget)
BOOTSTRAPS = 50 if QUICK else 2000
PCA_VARIANCE = 0.90
SEED = 502
KEYS = ["feature_set", "model"]
ACOUSTIC_SETS = ("acoustic", "acoustic_pca")

# name: (column, label, unit, columns that define the target and are left out of its reference set)
# Only clinical conditions count as outcomes (decision 2026-11-15): birth weight, length, head circumference and
# gestational age are known at delivery, before any cry, so predicting them is not a result. Growth restriction is
# the one condition with a continuous measure: the weight-for-gestational-age z-score behind the SGA label.
TARGETS = {
	"weight_for_ga_z": ("weight_for_ga_z", "Growth restriction: weight-for-gestational-age z-score", "SD",
		["weight", "gestational_age_days", "weight_for_ga_z"]),
}
BIRTH_MEASURES = ["weight", "length", "head.circumference", "gestational_age_days", "male"]
AGE_SEX = ["age_mean", "male"]
SET_LABELS = {"acoustic": "Acoustic", "acoustic_pca": "Acoustic PCA", "age_sex": "Age and sex", "birth_measures": "Other birth measures"}
MODEL_COLORS = {
	"Ridge Regression": "#2a78d6",
	"Decision Tree": "#eb6834",
	"Random Forest": "#1baf7a",
	"Extra Trees": "#eda100",
	"Gradient Boosting": "#e87ba4",
}
FILES = {
	"metrics.csv": "MAIN RESULT TABLE. One row per feature set x model: babies, MAE, RMSE, Pearson r and Spearman rho "
		"of out-of-fold predictions (mean of repeats) with 95% bootstrap intervals; baseline MAE/RMSE of predicting "
		"the training mean; MAE skill and out-of-fold R2 relative to that baseline; for acoustic sets, raw permutation "
		"p for r and MAE and the family-wise (max-T) p across the 10 acoustic combinations.",
	"metrics_per_repeat.csv": "The same metrics for every repeat of cross-validation separately.",
	"predictions.parquet": "Out-of-fold prediction for every baby, repeat, feature set and model, with the actual "
		"value and the baseline (training-fold mean).",
	"permutation_null.csv": "Pearson r and MAE of every shuffled-target run for the acoustic sets (the null distribution).",
	"performance.png": "MAE, RMSE and Pearson r with 95% bootstrap intervals for every feature set and model, against "
		"the predict-the-mean baseline. Data: metrics.csv.",
	"predicted_vs_actual.png": "Out-of-fold predictions (averaged over repeats) against the actual values for the best "
		"acoustic model and the best other-birth-measures model.",
	"permutation.png": "Each acoustic model's Pearson r against its shuffled-target null distribution.",
}
TARGET_SUMMARY = ("Regressors predicting '{label}' ({unit}) from one row per baby (mean of all its cries): acoustic "
	"features, acoustic PCA, and two reference sets (age and sex; other birth measures). 20 repeats of 5-fold "
	"cross-validation; every split keeps a baby on one side.")
OUTPUTS = Outputs(OUTPUT_DIR, "Regression results" + (" (quick smoke test, not conclusive)" if QUICK else ""), {
	"overview": ("00_overview", "All regression targets at a glance",
		"Best model per feature set for every target: MAE, RMSE and correlation with intervals and family-wise p, "
		"and which babies each target uses."),
	**{name: (name, label, TARGET_SUMMARY.format(label=label, unit=unit)) for name, (_, label, unit, _) in TARGETS.items()},
})


# ---------- data and models ----------

def make_models():
	return {
		"Ridge Regression": RidgeCV(alphas=np.logspace(-2, 4, 25)),
		"Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=SEED),
		"Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.33, random_state=SEED),
		"Extra Trees": ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.33, random_state=SEED),
		"Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8, random_state=SEED),
	}


def make_pipeline(feature_set, model):
	if feature_set == "acoustic_pca":
		prepare = build_pipeline(PCA_VARIANCE)
	else:
		prepare = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
	return Pipeline([("prepare", prepare), ("model", clone(model))])


def build_table(cries, babies, features):
	return babies.join(cries.groupby("baby")[features].mean())


def target_babies(table, defines):
	"""Babies whose target is observed: drop any baby with an imputed value in a column that defines the target."""
	keep = pd.Series(True, index=table.index)
	for column in defines:
		flag = f"{column}_imputed"
		if flag in table:
			keep &= ~table[flag].astype(bool)
	return keep


def feature_sets(features, defines):
	candidates, selected = load_feature_lists(features)
	return {"acoustic": selected, "acoustic_pca": candidates, "age_sex": AGE_SEX,
		"birth_measures": [c for c in BIRTH_MEASURES if c not in defines]}


# ---------- cross-validation ----------

def run_repeat(feature_set, X, y, babies, repeat):
	rows = []
	for train, test in KFold(FOLDS, shuffle=True, random_state=SEED + repeat).split(X):
		assert not set(babies[train]) & set(babies[test]), "a baby is in both train and test"
		for name, model in make_models().items():
			predicted = make_pipeline(feature_set, model).fit(X[train], y[train]).predict(X[test])
			rows.append(pd.DataFrame({"feature_set": feature_set, "model": name, "repeat": repeat, "baby": babies[test],
				"actual": y[test], "predicted": predicted, "baseline": y[train].mean()}))
	return pd.concat(rows, ignore_index=True)


def run_permutation(feature_set, X, y, index):
	shuffled = np.random.default_rng(SEED + 10000 + index).permutation(y)
	predicted = {name: np.zeros(len(y)) for name in MODEL_COLORS}
	for train, test in KFold(FOLDS, shuffle=True, random_state=SEED + index).split(X):
		for name, model in make_models().items():
			predicted[name][test] = make_pipeline(feature_set, model).fit(X[train], shuffled[train]).predict(X[test])
	return [(feature_set, name, index, stats.pearsonr(shuffled, p)[0], np.mean(np.abs(shuffled - p))) for name, p in predicted.items()]


# ---------- metrics ----------

def repeat_metrics(group):
	actual, predicted, baseline = (group[c].to_numpy() for c in ("actual", "predicted", "baseline"))
	error, base_error = actual - predicted, actual - baseline
	mae, base_mae = np.mean(np.abs(error)), np.mean(np.abs(base_error))
	return pd.Series({
		"mae": mae, "rmse": np.sqrt(np.mean(error ** 2)),
		"pearson_r": stats.pearsonr(actual, predicted)[0], "spearman_rho": stats.spearmanr(actual, predicted)[0],
		"baseline_mae": base_mae, "baseline_rmse": np.sqrt(np.mean(base_error ** 2)),
		"mae_skill": 1 - mae / base_mae, "r2_oof": 1 - np.sum(error ** 2) / np.sum(base_error ** 2),
	})


def bootstrap_interval(group, rng):
	"""Resample babies, on a random repeat each time, so the interval includes split and sampling noise."""
	predicted = group.pivot(index="baby", columns="repeat", values="predicted")
	actual = group.drop_duplicates("baby").set_index("baby")["actual"].reindex(predicted.index).to_numpy()
	predicted = predicted.to_numpy()
	values = {"mae": [], "rmse": [], "pearson_r": []}
	for _ in range(BOOTSTRAPS):
		sample = rng.integers(0, len(actual), len(actual))
		p, a = predicted[sample, rng.integers(predicted.shape[1])], actual[sample]
		values["mae"].append(np.mean(np.abs(a - p)))
		values["rmse"].append(np.sqrt(np.mean((a - p) ** 2)))
		values["pearson_r"].append(np.corrcoef(a, p)[0, 1])
	return pd.Series({f"{m}_{side}": np.quantile(v, q) for m, v in values.items() for side, q in (("low", 0.025), ("high", 0.975))})


def summarise(predictions, permutations):
	per_repeat = predictions.groupby(KEYS + ["repeat"]).apply(repeat_metrics, include_groups=False)
	summary = per_repeat.groupby(KEYS).mean()
	summary.insert(0, "babies", predictions.groupby(KEYS)["baby"].nunique())
	rng = np.random.default_rng(SEED)
	summary = summary.join(predictions.groupby(KEYS).apply(lambda g: bootstrap_interval(g, rng), include_groups=False))

	acoustic = summary.index.get_level_values("feature_set").isin(ACOUSTIC_SETS)
	for column in ("r_perm_p", "mae_perm_p", "r_perm_p_maxT", "mae_perm_p_maxT"):
		summary[column] = np.nan
	n = permutations["permutation"].nunique()
	max_r = permutations.groupby("permutation")["r"].max()
	min_mae = permutations.groupby("permutation")["mae"].min()
	for key, null in permutations.groupby(KEYS):
		r, mae = summary.loc[key, "pearson_r"], summary.loc[key, "mae"]
		summary.loc[key, "r_perm_p"] = (1 + (null["r"] >= r).sum()) / (len(null) + 1)
		summary.loc[key, "mae_perm_p"] = (1 + (null["mae"] <= mae).sum()) / (len(null) + 1)
		summary.loc[key, "r_perm_p_maxT"] = (1 + (max_r >= r).sum()) / (n + 1)
		summary.loc[key, "mae_perm_p_maxT"] = (1 + (min_mae <= mae).sum()) / (n + 1)
	assert summary.loc[acoustic, "r_perm_p"].notna().all()
	return summary, per_repeat


# ---------- charts ----------

def result_path(name, file):
	return OUTPUTS.path(name, file, FILES[file])


def save(figure, name, file):
	save_figure(figure, name, file, FILES[file], outputs=OUTPUTS)


def target_heading(figure, name, n, title, subtitle, y):
	_, label, unit, _ = TARGETS[name]
	heading(figure, f"{label} ({unit}): {title}", f"{n} babies with an observed value, one row per baby. {subtitle}", y=y)


def plot_performance(summary, name):
	_, _, unit, _ = TARGETS[name]
	order = [(s, m) for s in SET_LABELS for m in MODEL_COLORS]
	positions, labels, position = [], [], 0
	for index, (feature_set, model) in enumerate(order):
		if index and index % len(MODEL_COLORS) == 0:
			position += 1
		positions.append(position)
		labels.append(f"{SET_LABELS[feature_set]}: {model}")
		position += 1
	rows = summary.loc[order]
	figure, axes = plt.subplots(1, 3, figsize=(15, 8.5), sharey=True, gridspec_kw={"wspace": 0.1})
	panels = (("mae", f"MAE ({unit}), lower is better", rows["baseline_mae"].mean(), "predict the mean"),
		("rmse", f"RMSE ({unit}), lower is better", rows["baseline_rmse"].mean(), "predict the mean"),
		("pearson_r", "Pearson r, predicted vs. actual", 0.0, "no relation"))
	for axis, (metric, title, reference, reference_label) in zip(axes, panels):
		axis.hlines(positions, rows[f"{metric}_low"], rows[f"{metric}_high"], color="#9ec5f4", linewidth=2)
		axis.scatter(rows[metric], positions, color=SERIES, s=34, zorder=3)
		axis.axvline(reference, color=INK_SECONDARY, linewidth=0.9)
		axis.text(reference, -1.1, f" {reference_label}", color=INK_SECONDARY, fontsize=8.5)
		axis.set_title(title)
		axis.set_xlabel(title.split(",")[0])
		axis.grid(axis="x")
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)
	axes[0].set_xlim(0, max(rows["mae_high"].max(), rows["baseline_mae"].max()) * 1.1)
	axes[1].set_xlim(0, max(rows["rmse_high"].max(), rows["baseline_rmse"].max()) * 1.1)
	axes[2].set_xlim(min(-0.2, rows["pearson_r_low"].min() - 0.05), 1)
	axes[0].set_yticks(positions, labels)
	axes[0].invert_yaxis()
	target_heading(figure, name, int(rows["babies"].iloc[0]), "cross-validated error and correlation by feature set and model",
		f"Dot: mean of {REPEATS} repeats of {FOLDS}-fold cross-validation; line: 95% bootstrap interval over babies. "
		"Reference line: predicting the training mean (MAE, RMSE) or r = 0.", y=0.93)
	save(figure, name, "performance.png")


def best(summary, sets):
	part = summary[summary.index.get_level_values("feature_set").isin(sets)]
	return part["pearson_r"].idxmax()


def plot_predicted_vs_actual(predictions, summary, name):
	_, label, unit, _ = TARGETS[name]
	averaged = predictions.groupby(KEYS + ["baby"]).agg(actual=("actual", "first"), predicted=("predicted", "mean")).reset_index()
	figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"wspace": 0.25})
	low, high = averaged["actual"].min(), averaged["actual"].max()
	for axis, key in zip(axes, (best(summary, ACOUSTIC_SETS), best(summary, ["birth_measures"]))):
		part = averaged[(averaged["feature_set"] == key[0]) & (averaged["model"] == key[1])]
		axis.scatter(part["actual"], part["predicted"], s=10, color=SERIES, alpha=0.45, linewidths=0)
		axis.plot([low, high], [low, high], color=INK, linewidth=1)
		axis.axhline(part["actual"].mean(), color=MUTED, linewidth=0.8, linestyle="--")
		row = summary.loc[key]
		axis.set_title(f"{SET_LABELS[key[0]]}: {key[1]}\nMAE {row['mae']:.3g} {unit} (mean-only {row['baseline_mae']:.3g}), r = {row['pearson_r']:.2f}", fontsize=10)
		axis.set_xlabel(f"Actual {label.lower()} ({unit})")
		axis.set_ylabel(f"Predicted ({unit})")
		axis.set_xlim(low, high)
		axis.set_ylim(low, high)
		axis.grid(True, color=GRID)
		axis.set_axisbelow(True)
	target_heading(figure, name, part["baby"].nunique(), "predicted vs. actual for the best acoustic and the best reference model",
		f"Each dot is a baby's out-of-fold prediction averaged over {REPEATS} repeats. Black: perfect prediction; dashed: "
		"the mean. Best = highest r among the 10 acoustic or 5 reference combinations.", y=0.98)
	save(figure, name, "predicted_vs_actual.png")


def plot_permutation(summary, null, name):
	figure, axes = plt.subplots(len(ACOUSTIC_SETS), len(MODEL_COLORS), figsize=(15, 5.6), sharex=True, gridspec_kw={"hspace": 0.55, "wspace": 0.12})
	for row, feature_set in enumerate(ACOUSTIC_SETS):
		for column, model in enumerate(MODEL_COLORS):
			axis = axes[row, column]
			values = null[(null["feature_set"] == feature_set) & (null["model"] == model)]["r"]
			result = summary.loc[(feature_set, model)]
			axis.hist(values, bins=24, color="#9ec5f4", edgecolor=SURFACE, linewidth=0.4)
			axis.axvline(result["pearson_r"], color=INK, linewidth=2)
			axis.set_title(f"r {result['pearson_r']:.2f}, p = {result['r_perm_p']:.3f}", fontsize=9.5)
			axis.set_yticks([])
			axis.spines["left"].set_visible(False)
			if row == 0:
				axis.text(0, 1.35, model, transform=axis.transAxes, fontsize=10.5, color=INK, fontweight="bold")
			if column == 0:
				axis.set_ylabel(SET_LABELS[feature_set], color=INK_SECONDARY)
	axes[-1, 2].set_xlabel("Pearson r, predicted vs. actual")
	target_heading(figure, name, int(summary["babies"].iloc[0]), "do the acoustic models beat shuffled targets?",
		f"Bars: r from {null['permutation'].nunique()} runs with shuffled targets. Black line: real targets, mean of {REPEATS} "
		"repeats. p is uncorrected; the family-wise (max-T) p is in metrics.csv.", y=1.02)
	save(figure, name, "permutation.png")


def overview(results):
	"""Best model per feature set for every target, and a chart of r and MAE skill."""
	rows = []
	for name, summary in results.items():
		_, label, unit, _ = TARGETS[name]
		for feature_set in SET_LABELS:
			key = best(summary, [feature_set])
			row = summary.loc[key]
			rows.append({"target": label, "unit": unit, "feature_set": SET_LABELS[feature_set], "best_model": key[1],
				"babies": int(row["babies"]), "mae": row["mae"], "mae_low": row["mae_low"], "mae_high": row["mae_high"],
				"baseline_mae": row["baseline_mae"], "rmse": row["rmse"], "rmse_low": row["rmse_low"], "rmse_high": row["rmse_high"],
				"baseline_rmse": row["baseline_rmse"], "pearson_r": row["pearson_r"], "pearson_r_low": row["pearson_r_low"],
				"pearson_r_high": row["pearson_r_high"], "spearman_rho": row["spearman_rho"], "mae_skill": row["mae_skill"],
				"r2_oof": row["r2_oof"], "r_perm_p_maxT": row["r_perm_p_maxT"], "mae_perm_p_maxT": row["mae_perm_p_maxT"]})
	table = pd.DataFrame(rows)
	table.to_csv(OUTPUTS.path("overview", "regression_summary.csv",
		"PRESENTATION TABLE. For every target and feature set, the best of the 5 models (highest r): babies, MAE, RMSE "
		"and Pearson r with 95% bootstrap intervals, the predict-the-mean baseline, Spearman rho, MAE skill, R2, and "
		"for acoustic sets the family-wise permutation p (max-T over all 10 acoustic combinations, so picking the best "
		"is already corrected for)."), index=False, float_format="%.4g")

	figure, axes = plt.subplots(1, 2, figsize=(13, 0.75 * len(results) + 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
	colors = {"Acoustic": SERIES, "Acoustic PCA": "#86b6ef", "Age and sex": "#eda100", "Other birth measures": "#1baf7a"}
	names = [TARGETS[n][1] for n in results]
	for offset, (feature_set, color) in zip(np.linspace(-0.27, 0.27, len(colors)), colors.items()):
		part = table[table["feature_set"] == feature_set].set_index("target").loc[names]
		y = np.arange(len(names)) + offset
		axes[0].hlines(y, part["pearson_r_low"], part["pearson_r_high"], color=color, linewidth=2, alpha=0.5)
		axes[0].scatter(part["pearson_r"], y, color=color, s=30, zorder=3, label=feature_set)
		axes[1].scatter(part["mae_skill"] * 100, y, color=color, s=30, zorder=3)
	axes[0].axvline(0, color=INK_SECONDARY, linewidth=0.9)
	axes[1].axvline(0, color=INK_SECONDARY, linewidth=0.9)
	axes[0].set_yticks(range(len(names)), names)
	axes[0].invert_yaxis()
	axes[0].set_xlabel("Pearson r, predicted vs. actual (line: 95% interval)")
	axes[1].set_xlabel("MAE skill: % lower error than predicting the mean")
	axes[0].set_title("Correlation")
	axes[1].set_title("Error reduction")
	for axis in axes:
		axis.grid(axis="x", color=GRID)
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)
	axes[0].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(1.0, -0.16), ncol=4)
	heading(figure, "Regression overview: how much does the cry say about each clinical outcome?",
		f"Best of 5 models per feature set, {REPEATS} repeats of {FOLDS}-fold cross-validation, one row per baby. "
		"Acoustic sets are the cry; reference sets (not the cry) show what a known signal looks like.", y=0.95)
	save_figure(figure, "overview", "regression_overview.png",
		"Pearson r (with 95% interval) and MAE skill of the best model per feature set for every target. Data: "
		"regression_summary.csv.", outputs=OUTPUTS)
	return table


# ---------- main ----------

def main():
	style()
	print(f"[{pd.Timestamp.now():%H:%M}] start", flush=True)
	cries, babies, features = load()
	table = build_table(cries, babies, features)
	assert table.index.is_unique, "expected one row per baby"
	results, used = {}, []
	for name, (column, label, unit, defines) in TARGETS.items():
		folder = OUTPUT_DIR / name
		keep = target_babies(table, [column] + defines)
		used.append({"target": label, "column": column, "unit": unit, "babies": int(keep.sum()), "left_out_imputed": int((~keep).sum()),
			"mean": table.loc[keep, column].mean(), "sd": table.loc[keep, column].std(),
			"reference_set": ", ".join(feature_sets(features, defines)["birth_measures"])})
		if REPLOT:
			predictions = pd.read_parquet(folder / "predictions.parquet")
			null = pd.read_csv(folder / "permutation_null.csv")
			summary = pd.read_csv(folder / "metrics.csv", index_col=KEYS)
		else:
			part = table[keep]
			sets = feature_sets(features, defines)
			y = part[column].to_numpy(dtype=float)
			ids = part.index.to_numpy()
			data = {s: part[columns].to_numpy(dtype=float) for s, columns in sets.items()}
			print(f"\n=== {label}: {len(y)} babies", flush=True)
			jobs = [delayed(run_repeat)(s, data[s], y, ids, r) for s in SET_LABELS for r in range(REPEATS)]
			predictions = pd.concat(Parallel(n_jobs=-1, verbose=1)(jobs), ignore_index=True)
			predictions.to_parquet(result_path(name, "predictions.parquet"), index=False)
			jobs = [delayed(run_permutation)(s, data[s], y, i) for s in ACOUSTIC_SETS for i in range(PERMUTATIONS)]
			rows = [row for result in Parallel(n_jobs=-1, verbose=1)(jobs) for row in result]
			null = pd.DataFrame(rows, columns=["feature_set", "model", "permutation", "r", "mae"])
			null.to_csv(result_path(name, "permutation_null.csv"), index=False)
			summary, per_repeat = summarise(predictions, null)
			summary.to_csv(result_path(name, "metrics.csv"), float_format="%.5g")
			per_repeat.to_csv(result_path(name, "metrics_per_repeat.csv"), float_format="%.5g")
		results[name] = summary
		plot_performance(summary, name)
		plot_predicted_vs_actual(predictions, summary, name)
		plot_permutation(summary, null, name)
		pd.set_option("display.width", 240, "display.max_columns", 30)
		print(summary[["babies", "mae", "baseline_mae", "rmse", "pearson_r", "pearson_r_low", "pearson_r_high", "mae_skill",
			"r_perm_p", "r_perm_p_maxT"]].round(3).to_string(), flush=True)
		# Rewrite the overview after every target, so finished targets are usable before the whole run ends.
		pd.DataFrame(used).to_csv(OUTPUTS.path("overview", "regression_targets.csv",
			"Every regression target: column, unit, babies used, babies left out because their target value was imputed, "
			"mean and SD of the target, and the columns in its 'other birth measures' reference set."), index=False, float_format="%.4g")
		summary_table = overview(results)
		print(f"[{pd.Timestamp.now():%H:%M}] {label} done", flush=True)
	print("\n", summary_table[["target", "feature_set", "best_model", "mae", "baseline_mae", "pearson_r", "mae_skill", "r_perm_p_maxT"]].round(3).to_string(index=False))
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
