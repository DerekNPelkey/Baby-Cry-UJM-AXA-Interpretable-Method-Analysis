"""Correlation heatmaps: clinical labels vs. top acoustic features, clinical only, acoustic only.

Everything is one row per baby, the unit the clinical labels are measured on: each acoustic feature is
the mean of that baby's usable cries. Correlations are Spearman, which treats a 0/1 label as two tied
ranks, so binary labels sit beside continuous ones without a separate method.

The candidate acoustic features are the non-redundant set from featureengineering.py (|rho| < 0.90 at
the cry level), so the heatmaps do not repeat near-identical features. The top features are those with
the strongest absolute correlation with any clinical label. Because they are picked by that correlation,
the FDR correction covers every candidate x label pair, not only the pairs shown.

Run eda.py and featureengineering.py first. Writes to Feature Analysis/output/.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from eda import DIVERGING, INK, INK_SECONDARY, OUTPUTS, analysable_labels, clustered_order, load, plot_heatmap, save, style
from featureengineering import build_pipeline, load_feature_lists


TOP_N = 20
PCA_VARIANCE = 0.90  # as in the classifiers' acoustic_pca set
LOADING_LABEL = 0.25  # loadings at least this large are written in the cell
FDR = 0.05

# Display order groups the labels: birth size, gestation, pregnancy history, delivery, conditions.
CLINICAL = {
	"weight": "Birth weight",
	"length": "Birth length",
	"head.circumference": "Head circumference",
	"weight_for_ga_z": "Weight-for-GA z",
	"gestational_age_days": "Gestational age",
	"preterm": "Preterm (<37 wk)",
	"gravidity": "Gravidity",
	"parity": "Parity",
	"male": "Male sex",
	"site_b": "Maternity site B",
	"assisted": "Assisted delivery",
	"c_section": "C-section",
	"resuscitation": "Resuscitation",
	"sga": "Small for GA (inferred)",
	"growth.delay": "Growth delay",
	"hearing_abnormal": "Abnormal hearing",
	"asphyxial.encephalopathy": "Asphyxial encephalopathy",
}


def clinical_table(babies):
	"""Clinical variables, one row per baby; binary labels without enough cases (uniformdata.py) are dropped."""
	table = babies[[column for column in CLINICAL]].astype(float)
	binary = [column for column in table if table[column].isin([0, 1]).all()]
	dropped = [column for column in binary if column not in analysable_labels()]
	return table[[column for column in CLINICAL if column not in dropped]], dropped


def spearman_with_p(left, right):
	"""Pairwise-complete Spearman rho and p for every column of left against every column of right."""
	rho = pd.DataFrame(index=left.columns, columns=right.columns, dtype=float)
	p = rho.copy()
	n = rho.copy()
	for a in left:
		for b in right:
			pair = pd.concat([left[a], right[b]], axis=1).dropna()
			result = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
			rho.loc[a, b], p.loc[a, b], n.loc[a, b] = result.statistic, result.pvalue, len(pair)
	return rho, p, n


def fdr(p):
	adjusted = multipletests(p.to_numpy().ravel(), method="fdr_bh")[1]
	return pd.DataFrame(adjusted.reshape(p.shape), index=p.index, columns=p.columns)


def long_table(rho, p, p_fdr, n, names):
	table = pd.DataFrame({"spearman_rho": rho.stack(), "p": p.stack(), "p_fdr": p_fdr.stack(), "babies": n.stack().astype(int)})
	table.index.names = names
	return table.reset_index().sort_values("p")


def draw(axis, matrix, limit, significant=None):
	"""Heatmap with the value in each cell; bold marks a pair that passes FDR."""
	image = axis.imshow(matrix.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit, interpolation="nearest", aspect="auto")
	axis.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=90)
	axis.set_yticks(range(matrix.shape[0]), matrix.index)
	axis.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
	axis.set_yticks(np.arange(matrix.shape[0] + 1) - 0.5, minor=True)
	axis.grid(which="minor", color="#fcfcfb", linewidth=1.5)
	axis.tick_params(which="minor", length=0)
	for side in axis.spines.values():
		side.set_visible(False)
	for row in range(matrix.shape[0]):
		for column in range(matrix.shape[1]):
			value = matrix.iat[row, column]
			if np.isnan(value):
				continue
			bold = significant is not None and significant.iat[row, column]
			color = "white" if abs(value) > 0.55 * limit else INK
			axis.text(column, row, f"{value:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
				fontsize=7, color=color, fontweight="bold" if bold else "normal")
	return image


def titles(axis, title, subtitle, clearance=0):
	"""Title and subtitle anchored to the axis top, so tall figures keep them together."""
	axis.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, clearance + 8), textcoords="offset points",
		ha="left", va="bottom", fontsize=9, color=INK_SECONDARY)
	lines = subtitle.count("\n") + 1
	axis.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, clearance + 14 + 12 * lines), textcoords="offset points",
		ha="left", va="bottom", fontsize=13, color=INK)


def baby_pca(means):
	"""PCA of baby means. Each component's sign is set so its largest loading is positive."""
	pipeline = build_pipeline(PCA_VARIANCE).fit(means)
	pca = pipeline.named_steps["pca"]
	names = [f"PC{index + 1}" for index in range(pca.n_components_)]
	loadings = pd.DataFrame(pca.components_.T, index=means.columns, columns=names)
	signs = np.sign([loadings.loc[loadings[name].abs().idxmax(), name] for name in names])
	loadings *= signs
	scores = pd.DataFrame(pipeline.transform(means) * signs, index=means.index, columns=names)
	variance = pd.Series(pca.explained_variance_ratio_, index=names)
	return scores, loadings, variance


def top_features(loadings, n=3):
	return {name: ", ".join(loadings[name].abs().nlargest(n).index) for name in loadings}


def plot_loadings(loadings, variance):
	"""Every candidate feature on every component; rows grouped by the component each loads on most."""
	home = loadings.abs().idxmax(axis=1)
	order = sorted(loadings.index, key=lambda f: (loadings.columns.get_loc(home[f]), -abs(loadings.loc[f, home[f]])))
	matrix = loadings.loc[order]
	limit = np.ceil(matrix.abs().max().max() * 10) / 10
	figure, axis = plt.subplots(figsize=(0.42 * matrix.shape[1] + 4, 0.16 * matrix.shape[0] + 2))
	image = axis.imshow(matrix.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
	axis.set_xticks(range(matrix.shape[1]), [f"{c}\n{v:.0%}" for c, v in variance.items()], fontsize=7)
	axis.xaxis.tick_top()
	axis.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=6.5)
	axis.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
	axis.grid(which="minor", axis="x", color="#fcfcfb", linewidth=1.2)
	axis.tick_params(which="minor", length=0)
	for side in axis.spines.values():
		side.set_visible(False)
	for row, column in zip(*np.nonzero(matrix.abs().to_numpy() >= LOADING_LABEL)):
		value = matrix.iat[row, column]
		axis.text(column, row, f"{value:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.5,
			color="white" if abs(value) > 0.55 * limit else INK)
	figure.colorbar(image, ax=axis, shrink=0.25, pad=0.02, aspect=30, label=f"Loading (scale ±{limit:.1f})")
	titles(axis, f"PCA loadings: {matrix.shape[0]} candidate features on the {matrix.shape[1]} components that keep {variance.sum():.0%} of variance",
		f"Baby means. Rows grouped by the component each feature loads on most; values shown where |loading| ≥ {LOADING_LABEL}.\n"
		"Under each component: its share of variance. Signs set so each component's largest loading is positive.", clearance=26)
	save(figure, "heatmaps", "heatmap_pca_loadings_baby_means.png",
		"Loading of every candidate feature on every PCA component of baby means (components keeping 90% of variance). "
		"Data: pca_baby_loadings.csv, pca_baby_components.csv.")


def plot_clinical_vs_pcs(rho, significant, variance, loadings, labels):
	tops = top_features(loadings)
	shown = rho.set_axis(labels, axis=1).set_axis([f"{c} ({variance[c]:.0%}): {tops[c]}" for c in rho.index], axis=0)
	significant = significant.set_axis(labels, axis=1).set_axis(shown.index, axis=0)
	limit = max(0.1, np.ceil(shown.abs().max().max() * 20) / 20)
	figure, axis = plt.subplots(figsize=(0.55 * len(labels) + 6, 0.36 * len(shown) + 1.8))
	image = draw(axis, shown, limit, significant)
	axis.tick_params(axis="y", labelsize=8)
	figure.colorbar(image, ax=axis, shrink=0.5, pad=0.02, label=f"Spearman ρ (scale ±{limit:.2f})")
	titles(axis, "Clinical labels vs. PCA components of the candidate features",
		f"Baby means. Row label: component (share of variance): its three largest loadings.\n"
		f"Bold: FDR < {FDR} across all {rho.size} pairs. Colour scale ±{limit:.2f}, not ±1.")
	save(figure, "heatmaps", "heatmap_clinical_vs_pca_components.png",
		"Spearman rho between each clinical variable and each PCA component of baby means; bold = FDR < 0.05. "
		"Data: corr_clinical_vs_pca_components.csv.")


def plot_all_candidates(rho):
	order = clustered_order(rho)
	figure, axis = plt.subplots(figsize=(15, 14))
	image = plot_heatmap(axis, rho.loc[order, order].where(~np.eye(len(order), dtype=bool)))
	axis.tick_params(labelsize=5.5)
	figure.colorbar(image, ax=axis, shrink=0.4, label="Spearman ρ", pad=0.02)
	upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1)).stack().abs()
	titles(axis, f"All {len(rho)} candidate features, baby means, clustered by |ρ|",
		f"After the family rule. Pairs with |ρ| ≥ 0.9: {(upper >= 0.9).sum()} of {len(upper):,}; median |ρ| {upper.median():.2f}. "
		"Remaining dark blocks are different measures that move together (e.g. amMsFreq and amMsPurity).")
	save(figure, "heatmaps", "heatmap_candidate_features_baby_means.png",
		"All candidate features (after the family rule) against each other, Spearman on baby means, clustered. "
		"Compare with heatmap_acoustic_all_features.png (per cry).")


def pca_heatmaps(cries, clinical, candidate_list, labels):
	means = cries.groupby("baby")[candidate_list].mean().reindex(clinical.index)
	scores, loadings, variance = baby_pca(means)
	loadings.round(4).to_csv(OUTPUTS.path("heatmaps", "pca_baby_loadings.csv",
		"Loadings of each candidate feature on each PCA component of baby means (standardised, signs set so each "
		"component's largest loading is positive). Data for heatmap_pca_loadings_baby_means.png."), index_label="feature")
	tops = top_features(loadings, 5)
	pd.DataFrame({"explained_variance": variance, "cumulative": variance.cumsum(), "top_loadings": pd.Series(tops)}).round(4).to_csv(
		OUTPUTS.path("heatmaps", "pca_baby_components.csv",
			"Each PCA component of baby means: share and cumulative share of variance and its five largest loadings."),
		index_label="component")

	rho, p, n = spearman_with_p(scores, clinical)
	p_fdr = fdr(p)
	long_table(rho, p, p_fdr, n, ["component", "clinical"]).to_csv(OUTPUTS.path("heatmaps", "corr_clinical_vs_pca_components.csv",
		"Every clinical variable x PCA component pair: Spearman rho, p, FDR p (across all pairs), babies. Data for "
		"heatmap_clinical_vs_pca_components.png. Sorted by p."), index=False, float_format="%.6g")

	plot_loadings(loadings, variance)
	plot_clinical_vs_pcs(rho, p_fdr < FDR, variance, loadings, labels)
	candidate_rho = means.corr(method="spearman")
	plot_all_candidates(candidate_rho)
	return rho, p_fdr, variance, loadings, candidate_rho


def main():
	cries, babies, features = load()
	clinical, dropped = clinical_table(babies)
	candidate_list, selected = load_feature_lists(features)
	candidates = selected  # the top acoustic features are chosen from the selected (non-redundant) set
	acoustic = cries.groupby("baby")[candidates].mean().reindex(clinical.index)

	rho, p, n = spearman_with_p(acoustic, clinical)
	p_fdr = fdr(p)
	long_table(rho, p, p_fdr, n, ["acoustic", "clinical"]).to_csv(OUTPUTS.path("heatmaps", "corr_clinical_vs_acoustic_all_pairs.csv",
		"EVERY selected acoustic feature x analysable clinical variable pair (not only the 20 in the heatmap): Spearman "
		"rho on baby means, p, FDR p across all pairs, babies. Unadjusted for sex or site. Sorted by p."),
		index=False, float_format="%.6g")

	top = rho.abs().max(axis=1).sort_values(ascending=False).head(TOP_N).index
	acoustic_rho = acoustic[top].corr(method="spearman")
	clinical_rho, clinical_p, clinical_n = spearman_with_p(clinical, clinical)
	upper = np.triu(np.ones(clinical_p.shape, dtype=bool), k=1)
	adjusted = np.ones(clinical_p.shape)
	adjusted[upper] = multipletests(clinical_p.to_numpy()[upper], method="fdr_bh")[1]
	adjusted = np.minimum(adjusted, adjusted.T)
	clinical_p_fdr = pd.DataFrame(adjusted, index=clinical.columns, columns=clinical.columns)

	acoustic_order = clustered_order(acoustic_rho)
	labels = [CLINICAL[column] for column in clinical.columns]
	cross = rho.loc[acoustic_order].set_axis(labels, axis=1)
	cross_significant = (p_fdr.loc[acoustic_order] < FDR).set_axis(labels, axis=1)
	cross.round(4).to_csv(OUTPUTS.path("heatmaps", "corr_clinical_vs_top20_acoustic.csv",
		"Data for heatmap_clinical_vs_top20_acoustic.png: Spearman rho, 20 acoustic features (rows) x clinical "
		"variables (columns), baby means. p-values are in corr_clinical_vs_acoustic_all_pairs.csv."), index_label="feature")
	clinical_rho.round(4).to_csv(OUTPUTS.path("heatmaps", "corr_clinical_vs_clinical.csv",
		"Data for heatmap_clinical_vs_clinical.png: Spearman rho between clinical variables, one row per baby."))
	acoustic_rho.loc[acoustic_order, acoustic_order].round(4).to_csv(OUTPUTS.path("heatmaps", "corr_top20_acoustic_vs_acoustic.csv",
		"Data for heatmap_top20_acoustic_vs_acoustic.png: Spearman rho among the same 20 acoustic features, baby means."))

	style()
	limit = max(0.1, np.ceil(cross.abs().max().max() * 20) / 20)
	figure, axis = plt.subplots(figsize=(0.55 * len(labels) + 3, 0.36 * len(top) + 1.5))
	image = draw(axis, cross, limit, cross_significant)
	figure.colorbar(image, ax=axis, shrink=0.6, pad=0.02, label=f"Spearman ρ (scale ±{limit:.2f})")
	figure.suptitle(f"Clinical labels vs. the {TOP_N} acoustic features most related to them", x=0.02, y=1.0, ha="left", fontsize=13, color=INK)
	axis.set_title(f"Spearman ρ on baby means (mean of all cries), n = {len(clinical):,} babies. Unadjusted for sex or site. "
		f"Bold: FDR < {FDR} across all {rho.size:,} pairs tested.\nColour scale ±{limit:.2f}, not ±1.",
		fontsize=9, color=INK_SECONDARY, pad=8, loc="left")
	save(figure, "heatmaps", "heatmap_clinical_vs_top20_acoustic.png",
		"The 20 selected acoustic features most correlated with any clinical variable vs. every analysable clinical "
		"variable; bold = FDR < 0.05. Data: corr_clinical_vs_top20_acoustic.csv (all pairs with p in "
		"corr_clinical_vs_acoustic_all_pairs.csv).")

	figure, axis = plt.subplots(figsize=(9, 8))
	shown = clinical_rho.set_axis(labels, axis=0).set_axis(labels, axis=1)
	significant = (clinical_p_fdr < FDR).set_axis(labels, axis=0).set_axis(labels, axis=1)
	image = draw(axis, shown.where(~np.eye(len(labels), dtype=bool)), 1, significant)
	figure.colorbar(image, ax=axis, shrink=0.6, pad=0.02, label="Spearman ρ")
	figure.suptitle("Clinical labels against each other", x=0.02, y=0.98, ha="left", fontsize=13, color=INK)
	axis.set_title(f"Spearman ρ, one row per baby (n = {len(clinical):,}). Bold: FDR < {FDR}. Binary labels are 0/1.",
		fontsize=9, color=INK_SECONDARY, pad=8, loc="left")
	save(figure, "heatmaps", "heatmap_clinical_vs_clinical.png",
		"Clinical variables against each other (Spearman, one row per baby); bold = FDR < 0.05. Data: corr_clinical_vs_clinical.csv.")

	figure, axis = plt.subplots(figsize=(10, 9))
	image = draw(axis, acoustic_rho.loc[acoustic_order, acoustic_order].where(~np.eye(len(top), dtype=bool)), 1)
	figure.colorbar(image, ax=axis, shrink=0.6, pad=0.02, label="Spearman ρ")
	figure.suptitle(f"The same {TOP_N} acoustic features against each other", x=0.02, y=0.98, ha="left", fontsize=13, color=INK)
	axis.set_title(f"Spearman ρ on baby means (n = {len(clinical):,}), clustered by |ρ|. Chosen from the selected "
		"(non-redundant) set, so cry-level |ρ| < 0.90.", fontsize=9, color=INK_SECONDARY, pad=8, loc="left")
	save(figure, "heatmaps", "heatmap_top20_acoustic_vs_acoustic.png",
		"The same 20 acoustic features as heatmap_clinical_vs_top20_acoustic.png against each other (baby means). "
		"Data: corr_top20_acoustic_vs_acoustic.csv.")

	pc_rho, pc_p_fdr, variance, loadings, candidate_rho = pca_heatmaps(cries, clinical, candidate_list, labels)

	pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 80)
	print(f"PCA of {len(candidate_list)} candidates (baby means): {len(variance)} components keep {variance.sum():.1%}")
	print(f"Clinical x component pairs passing FDR {FDR}: {(pc_p_fdr < FDR).sum().sum()} of {pc_p_fdr.size}")
	pairs = pd.DataFrame({"rho": pc_rho.stack(), "p_fdr": pc_p_fdr.stack()})
	pairs = pairs[pairs["p_fdr"] < FDR].reindex(pairs["rho"].abs().sort_values(ascending=False).index).dropna().head(15)
	pairs["top_loadings"] = [top_features(loadings)[c] for c, _ in pairs.index]
	print(pairs.round(4).to_string())
	upper = candidate_rho.where(np.triu(np.ones(candidate_rho.shape, dtype=bool), k=1)).stack()
	print(f"Candidates, baby level: |rho| >= 0.9 in {(upper.abs() >= 0.9).sum()} pairs; largest:")
	print(upper.reindex(upper.abs().sort_values(ascending=False).index).head(6).round(3).to_string())
	print()
	print(f"{len(clinical):,} babies, {len(candidates)} selected features as top-feature pool, labels dropped (too few cases): {dropped}")
	print(f"Clinical x acoustic pairs passing FDR {FDR}: {(p_fdr < FDR).sum().sum()} of {p_fdr.size}")
	print("Per label, max |rho| and pairs passing FDR:")
	print(pd.DataFrame({"max_abs_rho": rho.abs().max(), "n_fdr": (p_fdr < FDR).sum()}).round(3).set_axis(labels).to_string())
	print("\nTop features:")
	strongest = rho.loc[top].abs().idxmax(axis=1)
	print(pd.DataFrame({"label": strongest.map(CLINICAL), "rho": [rho.loc[f, c] for f, c in strongest.items()],
		"p_fdr": [p_fdr.loc[f, c] for f, c in strongest.items()]}).round(4).to_string())
	upper = acoustic_rho.where(np.triu(np.ones(acoustic_rho.shape, dtype=bool), k=1)).stack()
	print(f"\nAcoustic-only baby-level |rho|: median {upper.abs().median():.2f}, max {upper.abs().max():.2f}")
	upper = clinical_rho.where(np.triu(np.ones(clinical_rho.shape, dtype=bool), k=1)).stack()
	print("Clinical-only strongest pairs:")
	print(upper.reindex(upper.abs().sort_values(ascending=False).index).head(10).round(3).to_string())
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
