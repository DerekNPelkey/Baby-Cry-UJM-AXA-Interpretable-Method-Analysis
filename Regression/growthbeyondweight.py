"""Does the cry say anything about growth restriction beyond birth weight? Run trainregressors.py first.

The cry predicts growth restriction (weight-for-GA z, r = 0.39; SGA, ROC-AUC 0.69), and it also tracks birth weight.
Weight is measured on a scale at birth, so the cry is only useful for growth if it adds something weight does not.

Models, compared on the same cross-validation folds (20 repeats x 5 folds, one row per baby):
	cry only             the 99 selected acoustic features
	body size            birth weight and sex (what a scale and the birth record give for free)
	body size + cry      both
Growth z: ridge regression (penalty by leave-one-out inside each training fold). SGA: logistic regression (C = 0.1,
balanced class weights), the best models in the earlier runs. Metrics are computed on out-of-fold predictions.

Test of added value: the gain of 'body size + cry' over 'body size' (R2, MAE and Pearson r for growth z; ROC-AUC and
PR-AUC for SGA), with a 95% bootstrap interval over babies, against a null in which the cry features are shuffled
between babies while each baby's weight, sex and outcome stay together (500 permutations).

Pathway check: partial Spearman correlation between the cry-only prediction and the actual growth z, holding weight
and sex fixed. If the cry's growth signal runs only through body size, it is near 0.

Writes Regression/output/01_growth_beyond_weight/.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Feature Analysis"))
from eda import GRID, INK, INK_SECONDARY, SERIES, SURFACE, heading, load, style  # noqa: E402
from eda import save as save_figure  # noqa: E402
from featureengineering import load_feature_lists  # noqa: E402
from outputs import Outputs  # noqa: E402

QUICK = "--quick" in sys.argv
FOLDS = 5
REPEATS = 2 if QUICK else 20
PERMUTATIONS = 10 if QUICK else 500
BOOTSTRAPS = 50 if QUICK else 2000
SEED = 502
BODY = ["weight", "male"]
SETS = {"cry": "Cry only", "body": "Body size (weight, sex)", "body_cry": "Body size + cry"}
COLORS = {"cry": SERIES, "body": "#1baf7a", "body_cry": "#eda100"}
from trainregressors import OUTPUTS as REGRESSION_OUTPUTS  # noqa: E402  (shares the folder list, so the index stays complete)

OUTPUTS = Outputs(HERE / "output" / ("quick" if QUICK else ""), "Regression results", {
	**REGRESSION_OUTPUTS.folders,
	"beyond": ("01_growth_beyond_weight", "Does the cry add anything about growth beyond birth weight?",
		"Cry only, body size (birth weight and sex) and body size + cry, compared on the same folds for the growth "
		"z-score (ridge regression) and SGA (logistic regression). The gain from adding the cry is tested against "
		"shuffling the cry between babies. Written by growthbeyondweight.py."),
})


def regressor():
	return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-2, 4, 25)))])


def classifier():
	return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", LogisticRegression(C=0.1, max_iter=3000))])


def out_of_fold(X, y, task, seed):
	"""Out-of-fold predictions for one repeat."""
	predicted = np.zeros(len(y))
	splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=seed) if task == "sga" else KFold(FOLDS, shuffle=True, random_state=seed)
	for train, test in splitter.split(X, y):
		if task == "sga":
			model = classifier().fit(X[train], y[train], model__sample_weight=compute_sample_weight("balanced", y[train]))
			predicted[test] = model.predict_proba(X[test])[:, 1]
		else:
			predicted[test] = regressor().fit(X[train], y[train]).predict(X[test])
	return predicted


def scores(y, predicted, task):
	if task == "sga":
		return {"roc_auc": roc_auc_score(y, predicted), "pr_auc": average_precision_score(y, predicted)}
	error = y - predicted
	return {"r2": 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2), "mae": np.mean(np.abs(error)),
		"rmse": np.sqrt(np.mean(error ** 2)), "pearson_r": stats.pearsonr(y, predicted)[0]}


def run_repeat(blocks, y, task, repeat):
	return {name: out_of_fold(X, y, task, SEED + repeat) for name, X in blocks.items()}


def run_permutation(body, cry, y, task, index):
	"""Shuffle the cry rows between babies; weight, sex and outcome stay with each baby."""
	shuffled = cry[np.random.default_rng(SEED + 20000 + index).permutation(len(cry))]
	return scores(y, out_of_fold(np.hstack([body, shuffled]), y, task, SEED + index), task)


def partial_spearman(x, y, controls):
	"""Spearman correlation of x and y after removing the linear effect of the controls from both ranks."""
	design = np.column_stack([np.ones(len(x))] + [stats.rankdata(c) for c in controls.T])
	residual = lambda v: stats.rankdata(v) - design @ np.linalg.lstsq(design, stats.rankdata(v), rcond=None)[0]  # noqa: E731
	return stats.pearsonr(residual(x), residual(y))


def analyse(task, blocks, y, rng):
	runs = Parallel(n_jobs=-1)(delayed(run_repeat)(blocks, y, task, r) for r in range(REPEATS))
	per_repeat = pd.DataFrame([{"repeat": r, "set": name, **scores(y, run[name], task)} for r, run in enumerate(runs) for name in blocks])
	summary = per_repeat.groupby("set").mean(numeric_only=True).drop(columns="repeat").reindex(list(SETS))
	metrics = [c for c in summary.columns]

	predictions = {name: np.column_stack([run[name] for run in runs]) for name in blocks}
	draws = []
	for _ in range(BOOTSTRAPS):
		if task == "sga":
			cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
			sample = np.concatenate([rng.choice(cases, len(cases)), rng.choice(controls, len(controls))])
		else:
			sample = rng.integers(0, len(y), len(y))
		column = rng.integers(REPEATS)
		row = {f"{name}_{m}": v for name in blocks for m, v in scores(y[sample], predictions[name][sample, column], task).items()}
		row.update({f"gain_{m}": row[f"body_cry_{m}"] - row[f"body_{m}"] for m in metrics})
		draws.append(row)
	draws = pd.DataFrame(draws)
	for name in blocks:
		for m in metrics:
			summary.loc[name, f"{m}_low"], summary.loc[name, f"{m}_high"] = draws[f"{name}_{m}"].quantile([0.025, 0.975])

	gain = (summary.loc["body_cry", metrics] - summary.loc["body", metrics]).rename("gain")
	null = pd.DataFrame(Parallel(n_jobs=-1)(delayed(run_permutation)(blocks["body"], blocks["cry"], y, task, i) for i in range(PERMUTATIONS)))
	null_gain = null[metrics] - summary.loc["body", metrics]
	better = {m: (null_gain[m] <= gain[m]) if m in ("mae", "rmse") else (null_gain[m] >= gain[m]) for m in metrics}
	gains = pd.DataFrame({"gain": gain, "gain_low": [draws[f"gain_{m}"].quantile(0.025) for m in metrics],
		"gain_high": [draws[f"gain_{m}"].quantile(0.975) for m in metrics],
		"null_mean": null_gain.mean(), "perm_p": [(1 + better[m].sum()) / (PERMUTATIONS + 1) for m in metrics]})
	return summary, gains, null_gain, predictions


def plot(results, n):
	figure, axes = plt.subplots(2, 2, figsize=(13, 8.4), gridspec_kw={"hspace": 0.55, "wspace": 0.3})
	for column, (task, metric, label) in enumerate((("growth", "r2", "R² (out of fold)"), ("sga", "roc_auc", "ROC-AUC"))):
		summary, gains, null_gain, _ = results[task]
		axis = axes[0, column]
		for position, name in enumerate(SETS):
			axis.hlines(position, summary.loc[name, f"{metric}_low"], summary.loc[name, f"{metric}_high"], color=COLORS[name], linewidth=2.5, alpha=0.5)
			axis.scatter(summary.loc[name, metric], position, color=COLORS[name], s=50, zorder=3)
			axis.text(summary.loc[name, f"{metric}_high"], position, f"  {summary.loc[name, metric]:.3f}", va="center", fontsize=9, color=INK_SECONDARY)
		axis.set_yticks(range(len(SETS)), list(SETS.values()))
		axis.invert_yaxis()
		axis.axvline(0.5 if task == "sga" else 0, color=INK_SECONDARY, linewidth=0.9)
		axis.set_xlim(0.4 if task == "sga" else -0.05, 1.05)
		axis.set_xlabel(label)
		axis.set_title("Growth z-score (ridge regression)" if task == "growth" else "SGA label (logistic regression)")
		axis.grid(axis="x", color=GRID)
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)

		axis = axes[1, column]
		axis.hist(null_gain[metric], bins=30, color="#9ec5f4", edgecolor=SURFACE, linewidth=0.4)
		axis.axvline(gains.loc[metric, "gain"], color=INK, linewidth=2)
		axis.set_xlabel(f"Gain in {label} from adding the cry to body size")
		axis.set_yticks([])
		axis.spines["left"].set_visible(False)
		axis.set_title(f"Gain {gains.loc[metric, 'gain']:+.4f} (95% CI {gains.loc[metric, 'gain_low']:+.4f} to "
			f"{gains.loc[metric, 'gain_high']:+.4f}), permutation p = {gains.loc[metric, 'perm_p']:.3f}", fontsize=9.5)
	heading(figure, "Growth restriction: does the cry add anything beyond birth weight?",
		f"{n} babies, one row per baby; {REPEATS} repeats of {FOLDS}-fold cross-validation on the same folds for all three models. "
		"Top: dot = mean of repeats, line = 95% bootstrap interval.\nBottom: bars = gain when the cry features are shuffled "
		f"between babies ({PERMUTATIONS} runs; weight, sex and outcome kept together); black line = the real gain.", y=0.95)
	save_figure(figure, "beyond", "growth_beyond_weight.png",
		"Top: cry only vs. body size vs. body size + cry for growth z (R2) and SGA (ROC-AUC). Bottom: the real gain from "
		"adding the cry against the shuffled-cry null. Data: growth_beyond_weight_*.csv.", outputs=OUTPUTS)


def main():
	style()
	cries, babies, features = load()
	_, selected = load_feature_lists(features)
	table = babies.join(cries.groupby("baby")[selected].mean())
	table = table[~table["gestational_age_days_imputed"].astype(bool)] if "gestational_age_days_imputed" in table else table
	cry, body = table[selected].to_numpy(float), table[BODY].to_numpy(float)
	blocks = {"cry": cry, "body": body, "body_cry": np.hstack([body, cry])}
	rng = np.random.default_rng(SEED)
	results = {}
	for task, column in (("growth", "weight_for_ga_z"), ("sga", "sga")):
		y = table[column].to_numpy(float if task == "growth" else int)
		results[task] = analyse(task, blocks, y, rng)
		summary, gains, _, _ = results[task]
		summary.to_csv(OUTPUTS.path("beyond", f"growth_beyond_weight_{task}_models.csv",
			f"{'Growth z-score' if task == 'growth' else 'SGA label'}: each model (cry only, body size, body size + cry) with "
			"out-of-fold metrics (mean of repeats) and 95% bootstrap intervals."), float_format="%.5g")
		gains.to_csv(OUTPUTS.path("beyond", f"growth_beyond_weight_{task}_gain.csv",
			f"{'Growth z-score' if task == 'growth' else 'SGA label'}: gain of body size + cry over body size per metric (for "
			"MAE/RMSE a negative gain is better), 95% bootstrap interval, mean gain with shuffled cry, permutation p."),
			float_format="%.5g")
		print(f"\n=== {task}\n{summary.round(4).to_string()}\n{gains.round(4).to_string()}", flush=True)

	y = table["weight_for_ga_z"].to_numpy(float)
	cry_prediction = results["growth"][3]["cry"].mean(axis=1)
	controls = table[BODY].to_numpy(float)
	rho, p_value = partial_spearman(cry_prediction, y, controls)
	plain = stats.spearmanr(cry_prediction, y)
	weight_link = stats.spearmanr(cry_prediction, table["weight"])
	pathway = pd.DataFrame([
		{"quantity": "cry-only prediction vs. actual growth z", "spearman_rho": plain.statistic, "p": plain.pvalue},
		{"quantity": "cry-only prediction vs. birth weight", "spearman_rho": weight_link.statistic, "p": weight_link.pvalue},
		{"quantity": "cry-only prediction vs. actual growth z, holding weight and sex fixed (partial)", "spearman_rho": rho, "p": p_value},
	])
	pathway.to_csv(OUTPUTS.path("beyond", "growth_pathway_check.csv",
		"Does the cry's growth signal run through body size? Spearman correlation of the cry-only growth prediction "
		"(out of fold, averaged over repeats) with actual growth z, with birth weight, and with growth z holding weight "
		"and sex fixed. Near 0 in the last row = the signal is body size."), index=False, float_format="%.5g")
	print("\n", pathway.round(4).to_string(index=False))
	plot(results, len(table))
	print(f"Wrote {OUTPUTS.folder('beyond')}")


if __name__ == "__main__":
	main()
