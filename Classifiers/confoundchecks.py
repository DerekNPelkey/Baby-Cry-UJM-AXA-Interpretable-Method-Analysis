"""Three checks on the classifier results: site/recorder confound, excluded-baby bias, sex-normalised features.

1. Site / recorder confound. The cry predicts maternity site (ROC-AUC ~0.76) better than any clinical outcome, so
   room acoustics or microphone placement could pass for clinical signal. Each of the 7 recorders was used at both
   sites, so site and recorder effects can be separated. The 99 selected baby-mean features are z-scored within a
   group (site, recorder, or site x recorder), with the group means and SDs fitted on the training babies of each
   fold only, and then fed to the usual logistic regression. If the SGA signal were the recording environment, it
   would fall when the environment is normalised away; site is the positive control (within-site normalisation must
   remove it).
2. Excluded babies. 125 babies with at least one usable cry have fewer than the 15 eligible cries needed for the
   analysis set. Are they clinically different from the 873 kept? Raw (unimputed) values for both groups;
   Mann-Whitney or Fisher / chi-squared, FDR across all tests.
3. Sex-normalised features. Boys' and girls' cries differ (67 features). Z-scoring each feature within sex (fitted
   on training babies) removes that known difference; does it expose more SGA signal?

Every design uses the 20 repeats of 5-fold CV of trainclassifiers.py (same folds and seeds), logistic regression
with C = 0.1 and balanced weights, and a 500-shuffle permutation test redoing the normalisation in every shuffle.
Each design is compared with the raw features on the same folds (paired bootstrap of the ROC-AUC difference).

Usage: python Classifiers/confoundchecks.py   (about 20 minutes). Results: Classifiers/output_checks/.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "Preprocessing"))
import trainclassifiers as tc  # noqa: E402
from eda import DATA_DIR, GRID, INK_SECONDARY, MUTED, SERIES, heading, style  # noqa: E402
from outputs import Outputs  # noqa: E402
from uniformdata import ABNORMAL_HEARING, size_for_gestational_age  # noqa: E402

OUTPUTS = Outputs(HERE / "output_checks", "Confound and bias checks", {
	"site": ("01_site_recorder_confound", "Is the cry signal the recording environment?",
		"Logistic regression on the 99 cry features after z-scoring them within site, recorder, or site x recorder "
		"(fitted on training babies only), against the raw features on the same folds. Written by confoundchecks.py."),
	"excluded": ("02_excluded_babies", "Are the babies excluded for too few cries different?",
		"The 125 babies with 1-14 eligible cries against the 873 analysed, on raw clinical values. Written by "
		"confoundchecks.py."),
	"sex": ("03_sex_normalised", "Does removing the sex difference in the cry expose more signal?",
		"Logistic regression on the 99 cry features z-scored within sex (fitted on training babies only), against the "
		"raw features on the same folds. Written by confoundchecks.py."),
})

REPEATS, FOLDS, PERMUTATIONS, BOOTSTRAPS, SEED = tc.REPEATS, tc.OUTER_FOLDS, 500, 2000, tc.SEED
TARGETS = {"sga": "Small for GA (SGA)", "resuscitation": "Resuscitation", "site_b": "Maternity site B (positive control)"}
DESIGNS = {
	"raw": ("Raw features", None),
	"within_site": ("Z-scored within site", ["maternity"]),
	"within_recorder": ("Z-scored within recorder", ["recorder"]),
	"within_site_recorder": ("Z-scored within site x recorder", ["maternity", "recorder"]),
	"within_sex": ("Z-scored within sex", ["sex"]),
}
SUBJECT = {"raw": "site", "within_site": "site", "within_recorder": "site", "within_site_recorder": "site", "within_sex": "sex"}
MODEL = tc.make_pipeline("acoustic", tc.make_models()["Logistic Regression"])


def normalise(X, groups, train):
	"""Z-score each column within its group, with group means and SDs from the training rows only."""
	if groups is None:
		return X
	out = np.empty_like(X)
	frame = pd.DataFrame(X)
	for key in np.unique(groups):
		rows = groups == key
		fit_rows = rows & train
		mean, sd = frame[fit_rows].mean(), frame[fit_rows].std().replace(0, 1)
		out[rows] = ((frame[rows] - mean) / sd).to_numpy()
	return out


def cross_validate(X, y, groups, split_seed, labels=None):
	labels = y if labels is None else labels
	scores = np.zeros(len(labels))
	for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(X, labels):
		mask = np.zeros(len(labels), bool)
		mask[train] = True
		Xn = normalise(X, groups, mask)
		scores[test] = tc.fit(clone(MODEL), Xn[train], labels[train]).predict_proba(Xn[test])[:, 1]
	return scores


def group_labels(table, columns):
	return None if columns is None else table[columns].astype(str).agg("|".join, axis=1).to_numpy()


def permutation(X, y, groups, index):
	shuffled = np.random.default_rng(SEED + 10000 + index).permutation(y)
	return roc_auc_score(shuffled, cross_validate(X, y, groups, SEED + index, shuffled))


def paired_bootstrap(scores_a, scores_b, y, rng):
	"""95% interval of ROC-AUC(a) - ROC-AUC(b): babies resampled within class, a random repeat each time."""
	cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
	differences = []
	for _ in range(BOOTSTRAPS):
		sample = np.concatenate([rng.choice(cases, len(cases)), rng.choice(controls, len(controls))])
		r = rng.integers(scores_a.shape[1])
		differences.append(roc_auc_score(y[sample], scores_a[sample, r]) - roc_auc_score(y[sample], scores_b[sample, r]))
	return np.quantile(differences, [0.025, 0.975])


def classifier_checks(table, features):
	X = table[features].to_numpy(dtype=float)
	rng = np.random.default_rng(SEED)
	rows, all_scores = [], {}
	for target, target_name in TARGETS.items():
		y = table[target].to_numpy().astype(int)
		for design, (design_name, columns) in DESIGNS.items():
			groups = group_labels(table, columns)
			scores = np.column_stack(Parallel(n_jobs=8)(delayed(cross_validate)(X, y, groups, SEED + r) for r in range(REPEATS)))
			all_scores[target, design] = scores
			per_repeat = np.array([roc_auc_score(y, scores[:, r]) for r in range(REPEATS)])
			null = np.array(Parallel(n_jobs=8)(delayed(permutation)(X, y, groups, i) for i in range(PERMUTATIONS)))
			row = {"target": target, "design": design, "design_name": design_name, "cases": int(y.sum()), "roc_auc": per_repeat.mean(),
				"roc_auc_sd_over_repeats": per_repeat.std(), "null_roc_auc_mean": null.mean(),
				"roc_auc_perm_p": (1 + (null >= per_repeat.mean()).sum()) / (PERMUTATIONS + 1)}
			if design != "raw":
				raw = all_scores[target, "raw"]
				raw_repeat = np.array([roc_auc_score(y, raw[:, r]) for r in range(REPEATS)])
				low, high = paired_bootstrap(scores, raw, y, rng)
				row.update({"minus_raw": (per_repeat - raw_repeat).mean(), "minus_raw_low": low, "minus_raw_high": high,
					"repeats_better_than_raw": int((per_repeat > raw_repeat).sum())})
			rows.append(row)
			print(f"{target} / {design}: ROC-AUC {row['roc_auc']:.3f}, perm p {row['roc_auc_perm_p']:.4f}"
				+ (f", minus raw {row['minus_raw']:+.3f} ({row['minus_raw_low']:+.3f} to {row['minus_raw_high']:+.3f})" if design != "raw" else ""), flush=True)
	results = pd.DataFrame(rows)
	for target, group in results.groupby("target"):
		results.loc[group.index, "roc_auc_perm_p_holm"] = multipletests(group["roc_auc_perm_p"], method="holm")[1]
	for subject in ("site", "sex"):
		designs = [d for d, s in SUBJECT.items() if s == subject or d == "raw"]
		part = results[results["design"].isin(designs)]
		part.round(4).to_csv(OUTPUTS.path(subject, "normalised_vs_raw.csv",
			f"Per target and design: ROC-AUC (mean of {REPEATS} repeats of 5-fold CV), SD over repeats, permutation p "
			f"({PERMUTATIONS} shuffles, normalisation redone each time) and Holm p across the {len(DESIGNS)} designs of that "
			"target, and the difference from the raw features on the same folds with a paired 95% bootstrap interval."),
			index=False)
		plot(part, subject)
	return results


def plot(results, subject):
	style()
	designs = [d for d in DESIGNS if d in set(results["design"])]
	figure, axes = plt.subplots(1, len(TARGETS), figsize=(13, 0.55 * len(designs) + 1.6), sharey=True, gridspec_kw={"wspace": 0.1})
	for axis, (target, name) in zip(axes, TARGETS.items()):
		group = results[results["target"] == target].set_index("design").reindex(designs[::-1])
		positions = np.arange(len(group))
		axis.scatter(group["roc_auc"], positions, color=SERIES, s=40, zorder=3, edgecolor="white", linewidth=2)
		for position, (value, p) in zip(positions, zip(group["roc_auc"], group["roc_auc_perm_p_holm"])):
			axis.text(value, position + 0.2, f"{value:.2f}" + (" *" if p < 0.05 else ""), ha="center", va="bottom", fontsize=8.5, color=INK_SECONDARY)
		axis.axvline(0.5, color=MUTED, linewidth=0.9)
		axis.set_yticks(positions, [DESIGNS[d][0] for d in group.index])
		axis.set_title(name, fontsize=10)
		axis.set_xlabel("ROC-AUC")
		axis.set_xlim(0.35, 0.85)
		axis.set_ylim(-0.6, len(group) - 0.2)
		axis.grid(axis="x", color=GRID)
		axis.set_axisbelow(True)
	title = "Does the cry signal survive normalising away the recording environment?" if subject == "site" else \
		"Does removing the sex difference in the cry change what it predicts?"
	heading(figure, title, f"Logistic regression on the 99 cry features, 873 babies, mean of {REPEATS} repeats of 5-fold CV by baby; "
		"normalisation fitted on training babies only. * Holm p < 0.05 (500-shuffle permutation test). Gray line: chance.", y=1.0)
	figure.savefig(OUTPUTS.path(subject, "normalised_vs_raw.png", "ROC-AUC per target for the raw and normalised cry "
		"features. Data: normalised_vs_raw.csv."), dpi=170, bbox_inches="tight")
	plt.close(figure)


def excluded_babies(kept):
	babies = pd.read_csv(DATA_DIR / "babies_clean.csv", index_col="baby")
	babies = babies[babies["n_cries_usable"] > 0].copy()
	babies["excluded"] = ~babies.index.isin(kept)
	z, sga, _, _ = size_for_gestational_age(babies, babies)  # the analysis set's reference model and cut-offs
	babies["weight_for_ga_z"] = z
	babies["sga"] = sga.where(z.notna())
	babies["hearing_abnormal"] = babies["hearing_result"].isin(ABNORMAL_HEARING).astype(float).where(babies["hearing_result"].notna())
	babies["preterm"] = (babies["term_weeks"] < 37).astype(float).where(babies["term_weeks"].notna())
	continuous = ["n_cries_usable", "weight", "length", "head.circumference", "gestational_age_days", "weight_for_ga_z", "gravidity", "parity"]
	categorical = ["sex", "maternity", "delivery.method", "recorder", "resuscitation", "growth.delay", "hearing_abnormal", "sga", "preterm"]
	rows = []
	for column in continuous + categorical:
		values = babies[[column, "excluded"]].dropna()
		out, inn = values.loc[values["excluded"], column], values.loc[~values["excluded"], column]
		if column in continuous:
			u, p = stats.mannwhitneyu(out, inn)
			rows.append((column, "Mann-Whitney", len(out), len(inn), out.median(), inn.median(), 2 * u / (len(out) * len(inn)) - 1, p))
		else:
			table = pd.crosstab(values["excluded"], values[column])
			if table.shape == (2, 2):
				p = stats.fisher_exact(table)[1]
				test = "Fisher exact"
			else:
				p = stats.chi2_contingency(table, correction=False, method=stats.MonteCarloMethod(n_resamples=9999, rng=SEED)).pvalue
				test = "Chi-squared (Monte Carlo)"
			share = lambda s: s.mean() if set(s.unique()) <= {0, 1} else ", ".join(f"{k} {v:.0%}" for k, v in s.value_counts(normalize=True).sort_index().items())  # noqa: E731
			rows.append((column, test, len(out), len(inn), share(out), share(inn), np.nan, p))
	result = pd.DataFrame(rows, columns=["variable", "test", "n_excluded", "n_kept", "excluded_median_or_share", "kept_median_or_share", "rank_biserial", "p"])
	result["p_fdr"] = multipletests(result["p"], method="fdr_bh")[1]
	result.to_csv(OUTPUTS.path("excluded", "excluded_vs_kept.csv",
		"Each clinical variable for the 125 excluded babies (1-14 eligible cries) and the 873 kept: n per group, median "
		"(continuous) or share (labels), rank-biserial effect (excluded minus kept), p and FDR p. Raw values, nothing "
		"imputed; SGA uses the analysis set's weight-for-GA reference and cut-off."), index=False, float_format="%.4g")
	growth = babies.groupby("excluded")["growth.delay"].agg(["sum", "count"])
	print(result.round(4).to_string(index=False))
	print("growth delay cases (excluded / kept):", growth.to_dict())
	return result


def main():
	cries, babies, features = tc.load()
	table = tc.build_table(cries, babies, features)
	selected = tc.feature_sets(features)["acoustic"]
	excluded_babies(table.index)
	classifier_checks(table, selected)
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
