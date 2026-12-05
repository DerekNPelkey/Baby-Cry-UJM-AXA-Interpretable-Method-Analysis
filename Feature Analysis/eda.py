"""Exploratory analysis of the uniform analysis set, by variable type.

Run Preprocessing/cleanmetadata.py and Preprocessing/uniformdata.py first. Every analysis script loads the
data through load() below, so all of them use the same babies, every eligible cry of each (at least 15)
and no missing clinical values. Baby-level analyses use one mean per baby over all its cries, so babies
weigh equally. Statistics pooled over cries (feature redundancy, cry-level PCA, distributions) use
balanced_cries(): an equal number of cries from every baby, so babies who cried most do not dominate. Binary labels are analysed only where uniformdata.py found enough cases (80% power for
d = 0.5); analysable_labels() gives that list.

Clinical variables are analysed with one row per baby, the unit they were measured on. Acoustic
variables are analysed per cry, with the intraclass correlation (ICC) showing how much of each
feature's variance lies between babies rather than between one baby's cries.

Categories are kept as recorded, with one exception: hearing_abnormal groups the three non-normal
hearing results, which all mean the baby did not clearly pass. Sparse tables get a Monte Carlo p-value
instead of merged categories, because merging would need a clinical reason for each pair.

Writes tables and figures to Feature Analysis/output/, one folder per subject (see OUTPUTS below).
"""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import offset_copy
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests

from outputs import Outputs


HERE = Path(__file__).resolve().parent
CLEAN_DIR = HERE.parent / "Preprocessing" / "output"
DATA_DIR = CLEAN_DIR / "data"
LABEL_POWER_FILE = CLEAN_DIR / "05_label_power" / "label_power.csv"
OUTPUT_DIR = HERE / "output"
OUTPUTS = Outputs(OUTPUT_DIR, "Feature Analysis results", {
	"clinical": ("01_clinical_variables", "Clinical variables",
		"One row per baby. Birth measures, pregnancy history, delivery and conditions: distributions, counts and the "
		"associations between them. Written by eda.py."),
	"acoustic": ("02_acoustic_features", "Acoustic features and recordings",
		"Per-cry acoustic features: distributions, when the cries were recorded, how many cries each baby has, and how "
		"baby-specific each feature is (ICC). Written by eda.py."),
	"conditions": ("03_conditions_vs_rest", "Clinical conditions vs. the rest",
		"Each analysable condition (resuscitation, inferred SGA) compared with all other babies on birth measures and "
		"every acoustic feature (baby means, Mann-Whitney, FDR). Written by eda.py."),
	"selection": ("04_feature_selection", "Feature reduction and cry-level PCA",
		"How 160 acoustic features become the candidate and selected sets (family rule, then correlation-based "
		"selection), and the exploratory PCA of cries. Written by eda.py and featureengineering.py."),
	"questions": ("05_research_questions", "Research questions",
		"The five research questions (pitch vs. weight, HNR vs. head size, CPP vs. HNR, sex, age): mixed models on all "
		"cries and correlations of baby means. Written by researchquestions.py."),
	"heatmaps": ("06_correlation_heatmaps", "Correlation heatmaps",
		"Every heatmap with the correlation tables behind it: acoustic features among themselves, clinical variables "
		"among themselves, clinical vs. acoustic features, and clinical vs. PCA components of baby means. Written by "
		"eda.py and correlationheatmaps.py."),
	"forest": ("07_random_forest", "Random Forest on the PCA data",
		"Cross-validated Random Forest AUC for each analysable label, and Gini importance of each PCA component against "
		"a shuffled-label null. Written by pcamethods.py."),
	"clusters": ("08_clustering", "Clustering of babies",
		"X-means and DBSCAN on the PCA data of baby means: assignments, parameter choices, agreement, and how clusters "
		"relate to clinical variables. Written by pcamethods.py."),
})

SERIES = "#2a78d6"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CONTINUOUS = ["weight", "length", "head.circumference", "gestational_age_days", "weight_for_ga_z", "gravidity", "parity",
	"age_mean", "n_cries_eligible"]
CLINICAL_LABELS = {
	"weight": "Birth weight (g)",
	"length": "Birth length (cm)",
	"head.circumference": "Head circumference (cm)",
}
CATEGORICAL = ["sex", "maternity", "delivery.method", "term_band", "hearing_result", "recorder"]
# Clinical conditions, the candidate targets. Only the analysable ones are tested or modelled.
CONDITION_LABELS = ["resuscitation", "sga", "hearing_abnormal", "preterm", "growth.delay", "asphyxial.encephalopathy"]
BINARY = CONDITION_LABELS
# term_band and hearing_result are not tested: their rare levels (2 postterm, 1 doubtful_both) cannot support a
# test; gestational age (continuous) and the analysable binary labels carry the same information.
TESTED_BASE = ["sex", "maternity", "delivery.method"]
MONTE_CARLO_RESAMPLES = 99999
SEED = 502
KEY_ACOUSTIC = {
	"duration": "Duration (s)",
	"duration_noSilence": "Duration, no silence (s)",
	"pitch_mean": "Pitch mean (Hz)",
	"HNR_mean": "HNR mean (dB)",
	"CPP_mean": "CPP mean (dB)",
	"specCentroid_mean": "Spectral centroid (Hz)",
	"harmEnergy_mean": "Harmonic energy (dB)",
	"ampl_mean": "Amplitude (RMS)",
	"dom_mean": "Dominant frequency (Hz)",
}
REDUNDANT_RHO = 0.95
SIGNIFICANT = "%.6g"  # amplitude features are around 1e-12, so fixed decimal rounding would zero them
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f2b3b2", "#e34948", "#8e2322"])
BOX_STYLE = {
	"vert": False, "widths": 0.55, "patch_artist": True, "flierprops": {"marker": "o", "markersize": 2, "markerfacecolor": MUTED, "markeredgewidth": 0},
	"boxprops": {"facecolor": "#cde2fb", "edgecolor": SERIES, "linewidth": 1}, "medianprops": {"color": SERIES, "linewidth": 2},
	"whiskerprops": {"color": SERIES, "linewidth": 1}, "capprops": {"color": SERIES, "linewidth": 1},
}


def load():
	"""The uniform analysis set from Preprocessing/uniformdata.py: (cries, babies, acoustic feature names)."""
	cries = pd.read_parquet(DATA_DIR / "uniform_cries.parquet")
	babies = pd.read_csv(DATA_DIR / "uniform_babies.csv", index_col="baby")
	assert set(cries["baby"]) == set(babies.index), "uniform cries and babies cover different babies"
	counts = cries.groupby("baby").size()
	assert (counts == babies["n_cries"].reindex(counts.index)).all(), "uniform_cries.parquet must hold every eligible cry"
	assert (counts >= babies["min_cries"].iloc[0]).all(), "a baby has fewer cries than the minimum"
	roles = pd.read_csv(DATA_DIR / "column_roles.csv")
	return cries, babies, roles.loc[roles["role"] == "acoustic", "column"].tolist()


def balanced_cries(cries):
	"""The same number of cries from every baby (the smallest count, drawn at random), for statistics pooled
	over cries. Baby means and mixed models use all cries instead."""
	k = cries.groupby("baby").size().min()
	return cries.groupby("baby", group_keys=False).sample(n=k, random_state=SEED).sort_values(["baby", "start.window"])


def label_power():
	return pd.read_csv(LABEL_POWER_FILE, index_col="label")


def analysable_labels():
	"""Binary labels with at least 80% power to detect d = 0.5 (see uniformdata.py)."""
	power = label_power()
	return power.index[power["analysable"]].tolist()


def tested_variables():
	return TESTED_BASE + [label for label in CONDITION_LABELS if label in analysable_labels()]


def summarise_continuous(series):
	values = series.dropna()
	return {
		"n": len(values), "missing_pct": series.isna().mean() * 100, "mean": values.mean(), "median": values.median(),
		"sd": values.std(), "min": values.min(), "q1": values.quantile(0.25), "q3": values.quantile(0.75),
		"max": values.max(), "skew": values.skew(),
	}


def compare_groups(table, in_group, columns):
	"""Compare two groups of babies on each column: Mann-Whitney p, effect sizes and FDR-adjusted p."""
	first, second = table[in_group], table[~in_group]
	rows = []
	for column in columns:
		a, b = first[column].dropna(), second[column].dropna()
		u_statistic, p_value = stats.mannwhitneyu(a, b)
		pooled_sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
		rows.append((column, len(a), len(b), a.median(), b.median(), (a.mean() - b.mean()) / pooled_sd,
			2 * u_statistic / (len(a) * len(b)) - 1, p_value))
	results = pd.DataFrame(rows, columns=["variable", "n_group", "n_other", "median_group", "median_other", "cohens_d", "rank_biserial", "p"])
	results["p_fdr"] = multipletests(results["p"], method="fdr_bh")[1]
	return results.sort_values("p")


def clinical_tables(babies):
	continuous = pd.DataFrame({column: summarise_continuous(babies[column]) for column in CONTINUOUS}).T
	continuous.round(3).to_csv(OUTPUTS.path("clinical", "clinical_continuous_summary.csv",
		"Summary statistics of each continuous clinical variable over all babies: n, % missing (0 after imputation), "
		"mean, median, sd, quartiles, range, skew."), index_label="variable")

	rows = []
	for column in CATEGORICAL + BINARY:
		counts = babies[column].value_counts(dropna=False)
		for level, n in counts.items():
			rows.append((column, "missing" if pd.isna(level) else level, n, n / len(babies) * 100))
	frequency = pd.DataFrame(rows, columns=["variable", "level", "babies", "pct"])
	frequency.round(2).to_csv(OUTPUTS.path("clinical", "clinical_category_counts.csv",
		"Number and percentage of babies at each level of every categorical variable and condition."), index=False)

	spearman = babies[CONTINUOUS].corr(method="spearman")
	spearman.round(3).to_csv(OUTPUTS.path("clinical", "clinical_continuous_spearman.csv",
		"Spearman correlation matrix of the continuous clinical variables (one row per baby). Includes cry count and "
		"mean age at cry."))
	return continuous, spearman


def association_tests(babies):
	"""Fisher's exact on 2x2 tables; chi-squared otherwise, with a Monte Carlo p-value when counts are low."""
	rows = []
	for first, second in combinations(tested_variables(), 2):
		table = pd.crosstab(babies[first], babies[second])
		expected = stats.contingency.expected_freq(table)
		if table.shape == (2, 2):
			test, p_value = "Fisher exact", stats.fisher_exact(table)[1]
		elif expected.min() < 5:
			method = stats.MonteCarloMethod(n_resamples=MONTE_CARLO_RESAMPLES, rng=SEED)
			test, p_value = "Chi-squared (Monte Carlo)", stats.chi2_contingency(table, correction=False, method=method).pvalue
		else:
			test, p_value = "Chi-squared", stats.chi2_contingency(table)[1]
		n = table.to_numpy().sum()
		chi2 = stats.chi2_contingency(table, correction=False)[0]
		cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
		rows.append((first, second, test, int(n), cramers_v, expected.min(), p_value))
	results = pd.DataFrame(rows, columns=["variable_a", "variable_b", "test", "babies", "cramers_v", "min_expected", "p"])
	results["p_fdr"] = multipletests(results["p"], method="fdr_bh")[1]
	results = results.sort_values("p")
	results.round(4).to_csv(OUTPUTS.path("clinical", "clinical_associations.csv",
		"Association between every pair of tested categorical variables (sex, site, delivery, analysable conditions): "
		"test used, Cramer's V, smallest expected count, p and FDR p."), index=False)
	return results


def condition_outcomes(babies, cries, features):
	"""Class balance and power for each condition; each analysable condition vs. the rest on baby means."""
	balance = label_power().loc[CONDITION_LABELS].reset_index()
	balance.round(3).to_csv(OUTPUTS.path("conditions", "condition_case_counts_and_power.csv",
		"Cases, controls, prevalence with exact 95% interval, and power to detect d = 0.5 for every condition; "
		"'analysable' marks the ones with at least 80% power."), index=False)

	table = babies.join(cries.groupby("baby")[features].mean())
	columns = ["weight", "length", "head.circumference", "gestational_age_days"] + features
	comparisons = []
	for label in CONDITION_LABELS:
		if label in analysable_labels():
			comparisons.append(compare_groups(table, table[label] == 1, columns).assign(label=label))
	comparison = pd.concat(comparisons, ignore_index=True)
	comparison.to_csv(OUTPUTS.path("conditions", "condition_vs_rest_comparison.csv",
		"For each analysable condition (column 'label'): babies with the condition vs. all others on birth measures and "
		"all 160 acoustic features (baby means over all cries). Medians, Cohen's d, rank-biserial, Mann-Whitney p and "
		"FDR p across the 164 tests per condition. Sorted by p."), index=False, float_format=SIGNIFICANT)
	return balance, comparison


def intraclass_correlation(cries, features):
	"""ICC(1) per feature, one-way ANOVA with unequal group sizes: the between-baby share of variance."""
	results = {}
	for feature in features:
		present = cries[["baby", feature]].dropna()
		groups = present.groupby("baby")[feature]
		sizes, means = groups.size(), groups.mean()
		total, k = sizes.sum(), len(sizes)
		grand_mean = present[feature].mean()
		between = (sizes * (means - grand_mean) ** 2).sum() / (k - 1)
		within = ((present[feature] - present["baby"].map(means)) ** 2).sum() / (total - k)
		n0 = (total - (sizes ** 2).sum() / total) / (k - 1)
		results[feature] = (between - within) / (between + (n0 - 1) * within)
	return pd.Series(results)


def acoustic_summary_file():
	return OUTPUTS.path("acoustic", "acoustic_feature_summary.csv",
		"Per acoustic feature: distribution over balanced cries (15 per baby; n, mean, median, sd, quartiles, range, "
		"skew, kurtosis, % IQR outliers), ICC on all cries, and its summary statistic (mean/median/sd). "
		"featureengineering.py reads the ICC from here.")


def acoustic_tables(cries, features):
	"""Distributions and correlations on balanced cries; ICC on all cries (it allows unequal group sizes)."""
	balanced = balanced_cries(cries)
	summary = pd.DataFrame({feature: summarise_continuous(balanced[feature]) for feature in features}).T
	summary["kurtosis"] = balanced[features].kurt()
	q1, q3 = balanced[features].quantile(0.25), balanced[features].quantile(0.75)
	spread = (q3 - q1) * 1.5
	summary["iqr_outlier_pct"] = ((balanced[features] < q1 - spread) | (balanced[features] > q3 + spread)).mean() * 100
	summary["icc"] = intraclass_correlation(cries, features)
	summary["statistic"] = [next((s for s in ("mean", "median", "sd") if f.endswith("_" + s)), "other") for f in features]
	summary.to_csv(acoustic_summary_file(), index_label="feature", float_format=SIGNIFICANT)

	rho = balanced[features].rank().corr()
	pearson = balanced[features].corr()
	rho.round(4).to_csv(OUTPUTS.path("heatmaps", "acoustic_all_features_spearman.csv",
		"Data for heatmap_acoustic_all_features.png: Spearman correlation between all 160 acoustic features, per cry "
		"(balanced: 15 random cries per baby)."))
	pearson.round(4).to_csv(OUTPUTS.path("heatmaps", "acoustic_all_features_pearson.csv",
		"Pearson version of acoustic_all_features_spearman.csv (same cries)."))
	upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1)).stack()
	redundant = upper[upper.abs() >= REDUNDANT_RHO].rename("spearman_rho").reset_index()
	redundant.columns = ["feature_a", "feature_b", "spearman_rho"]
	redundant["pearson_r"] = [pearson.loc[a, b] for a, b in zip(redundant["feature_a"], redundant["feature_b"])]
	redundant = redundant.reindex(redundant["spearman_rho"].abs().sort_values(ascending=False).index)
	redundant.round(4).to_csv(OUTPUTS.path("selection", "acoustic_redundant_pairs.csv",
		f"Every pair of acoustic features with |Spearman rho| >= {REDUNDANT_RHO} per cry (balanced cries): near-duplicate "
		"measurements, the reason feature reduction is needed."), index=False)
	return summary, redundant, rho


def style():
	plt.rcParams.update({
		"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
		"savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_SECONDARY,
		"axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
		"xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_SECONDARY, "ytick.labelcolor": INK_SECONDARY,
		"xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.7,
	})


def histogram(axis, values, bins=30):
	axis.hist(values, bins=bins, color=SERIES, edgecolor=SURFACE, linewidth=0.6)
	axis.grid(axis="y")
	axis.set_axisbelow(True)
	axis.spines["left"].set_visible(False)


def heading(figure, title, subtitle="", x=0.125, y=0.98):
	"""Figure title with a smaller subtitle under it (data basis: unit, n, test). The subtitle's bottom sits at y."""
	lines = subtitle.count("\n") + 1 if subtitle else 0
	if subtitle:
		figure.text(x, y, subtitle, ha="left", va="bottom", fontsize=9, color=INK_SECONDARY, linespacing=1.35)
	shift = offset_copy(figure.transFigure, fig=figure, y=lines * 13 + 4 if subtitle else 0, units="points")
	figure.text(x, y, title, ha="left", va="bottom", fontsize=13, color=INK, transform=shift)


def save(figure, subject, name, description, outputs=None, dpi=170):
	"""Save a figure into its subject folder and record what it shows in that folder's README."""
	figure.savefig((outputs or OUTPUTS).path(subject, name, description), dpi=dpi, bbox_inches="tight")
	plt.close(figure)


def plot_distributions(panels, n_columns, title, subtitle, name, subject, description):
	"""Per variable: histogram with density curve, boxplot of all values below. Axes span the middle 99.8%."""
	n_rows = -(-len(panels) // n_columns)
	figure = plt.figure(figsize=(3.4 * n_columns, 3 * n_rows))
	outer = figure.add_gridspec(n_rows, n_columns, hspace=0.42, wspace=0.16)
	for index, (label, series) in enumerate(panels):
		values = series.dropna()
		low, high = values.quantile([0.001, 0.999])
		shown = values[values.between(low, high)]
		inner = outer[index].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
		top = figure.add_subplot(inner[0])
		bottom = figure.add_subplot(inner[1], sharex=top)

		top.hist(shown, bins=36, density=True, color="#9ec5f4", edgecolor=SURFACE, linewidth=0.5)
		grid = np.linspace(low, high, 240)
		top.plot(grid, stats.gaussian_kde(shown)(grid), color=SERIES, linewidth=2)
		top.set_title(label)
		top.set_yticks([])
		top.spines["left"].set_visible(False)
		top.tick_params(labelbottom=False)

		bottom.boxplot(values, **BOX_STYLE)
		bottom.set_xlim(low, high)
		bottom.set_yticks([])
		bottom.spines["left"].set_visible(False)
		off_axis = len(values) - len(shown)
		if off_axis:
			top.text(1, 0.97, f"{off_axis:,} beyond axis", transform=top.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
	heading(figure, title, subtitle + "\nTop: histogram (density) with smoothed curve. Bottom: boxplot of all values. "
		"Axis spans the middle 99.8%.", y=0.93 if n_rows > 1 else 1.0)
	save(figure, subject, name, description)


def plot_heatmap(axis, matrix):
	image = axis.imshow(matrix.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
	axis.set_xticks(range(len(matrix)), matrix.columns, rotation=90)
	axis.set_yticks(range(len(matrix)), matrix.index)
	for side in axis.spines.values():
		side.set_visible(False)
	return image


def clustered_order(matrix):
	distance = squareform(1 - matrix.abs().to_numpy(), checks=False).clip(0)
	return matrix.index[leaves_list(linkage(distance, method="average"))]


def plot_all_features_heatmap(rho, n_cries, n_babies):
	order = clustered_order(rho)
	figure, axis = plt.subplots(figsize=(15, 14))
	image = plot_heatmap(axis, rho.loc[order, order])
	axis.tick_params(labelsize=4.5)
	figure.colorbar(image, ax=axis, shrink=0.4, label="Spearman ρ (per cry)", pad=0.02)
	heading(figure, f"All {len(rho)} acoustic features against each other: blocks on the diagonal are redundant groups",
		f"Spearman ρ between per-cry values; {n_cries:,} balanced cries (15 per baby, {n_babies:,} babies). "
		"Rows and columns ordered by hierarchical clustering on |ρ|.", x=0.1, y=0.9)
	save(figure, "heatmaps", "heatmap_acoustic_all_features.png",
		"All 160 acoustic features against each other (Spearman, per cry, balanced cries), clustered so redundant "
		"groups form blocks. Data: acoustic_all_features_spearman.csv.", dpi=220)


def plot_key_heatmaps(cries, babies):
	"""Pearson and Spearman on one row per baby, so clinical and acoustic variables share a unit."""
	acoustic = list(KEY_ACOUSTIC)
	table = babies[list(CLINICAL_LABELS)].join(cries.groupby("baby")[acoustic].mean())
	spearman = table.corr(method="spearman")
	pearson = table.corr()
	spearman.round(3).to_csv(OUTPUTS.path("heatmaps", "key_variables_spearman.csv",
		"Data for heatmap_key_variables.png (right panel): Spearman correlation of birth weight, length, head "
		"circumference and nine key acoustic measures, baby means over all cries."))
	pearson.round(3).to_csv(OUTPUTS.path("heatmaps", "key_variables_pearson.csv",
		"Data for heatmap_key_variables.png (left panel): Pearson version of key_variables_spearman.csv."))

	order = clustered_order(spearman)
	figure, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"wspace": 0.42})
	for axis, matrix, title in ((axes[0], pearson, "Pearson r"), (axes[1], spearman, "Spearman ρ")):
		image = plot_heatmap(axis, matrix.loc[order, order])
		axis.set_title(title)
	figure.colorbar(image, ax=axes, shrink=0.7, label="Correlation", pad=0.02)
	heading(figure, "Birth size vs. key acoustic measures: nearly unrelated",
		f"One row per baby (n = {len(table):,}); acoustic values are each baby's mean over all its cries. "
		"Order: hierarchical clustering on |Spearman ρ|.", y=0.9)
	save(figure, "heatmaps", "heatmap_key_variables.png",
		"Birth weight, length and head circumference vs. nine key acoustic measures (pitch, HNR, CPP, centroid, ...), "
		"Pearson and Spearman, baby means. Data: key_variables_pearson.csv, key_variables_spearman.csv.")


def plot_clinical_categorical(babies):
	panels = [
		("Sex", babies["sex"].map({"F": "Female", "M": "Male"}).value_counts()),
		("Maternity site", babies["maternity"].value_counts()),
		("Delivery method", babies["delivery.method"].value_counts()),
		("Term band", babies["term_band"].value_counts().reindex(["Preterm", "Early term", "Full term", "Late term", "Postterm"]).dropna()),
	]
	rare = pd.Series({
		"Small for GA (inferred)": babies["sga"].sum(),
		"Resuscitation": babies["resuscitation"].sum(),
		"Abnormal hearing test": babies["hearing_abnormal"].sum(),
		"Preterm (<37 wk)": babies["preterm"].sum(),
		"Growth delay": babies["growth.delay"].sum(),
		"Asphyxial encephalopathy": babies["asphyxial.encephalopathy"].sum(),
	}).sort_values(ascending=False).astype(int)
	panels.append(("Conditions (babies affected)", rare))

	figure, axes = plt.subplots(1, 5, figsize=(16, 3.1), gridspec_kw={"wspace": 0.75, "width_ratios": [1, 1, 1.1, 1.1, 1.3]})
	for axis, (title, counts) in zip(axes, panels):
		labels = counts.index.astype(str)[::-1]
		values = counts.to_numpy()[::-1]
		axis.barh(labels, values, color=SERIES, height=0.11 * len(values))
		for position, value in enumerate(values):
			axis.text(value, position, f" {int(value):,}", va="center", color=INK_SECONDARY, fontsize=9)
		axis.set_title(title)
		axis.set_xticks([])
		axis.spines["bottom"].set_visible(False)
		axis.set_xlim(0, values.max() * 1.22)
		axis.set_xlabel("Babies")
	needed = int(label_power()["cases_needed"].iloc[0])
	heading(figure, "Babies by sex, site, delivery, term and condition: rare conditions leave few cases",
		f"Counts of babies (n = {len(babies):,}). A condition is analysed only with at least {needed} cases "
		"(80% power for d = 0.5): SGA and resuscitation are; hearing, preterm, growth delay and asphyxia are not.", y=1.08)
	save(figure, "clinical", "clinical_category_counts.png",
		"Bar charts of babies by sex, maternity site, delivery method, term band and each condition. Data: "
		"clinical_category_counts.csv.")


def plot_timing(cries, babies):
	figure, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"wspace": 0.22})
	age = cries["age_days"].dropna()
	histogram(axes[0], age[age <= 6], bins=48)
	axes[0].set_title("Age at cry")
	axes[0].set_xlabel("Days since birth")
	axes[0].set_ylabel("Cries")

	hours = cries.loc[~cries["age_corrected"] & (cries["baby"] != 210), "start.window"].dt.hour.value_counts().reindex(range(24), fill_value=0)
	axes[1].bar(hours.index, hours.to_numpy(), color=SERIES, width=0.8)
	axes[1].grid(axis="y")
	axes[1].set_axisbelow(True)
	axes[1].spines["left"].set_visible(False)
	axes[1].set_xticks(range(0, 24, 4))
	axes[1].set_title("Hour of day the cry started")
	axes[1].set_xlabel("Hour (0-23)")
	axes[1].set_ylabel("Cries")

	histogram(axes[2], babies["n_cries"], bins=40)
	axes[2].set_title("Cries per baby (all are used)")
	axes[2].set_xlabel("Eligible cries")
	axes[2].set_ylabel("Babies")
	k = int(babies["min_cries"].iloc[0])
	axes[2].axvline(k, color=INK_SECONDARY, linewidth=1)
	axes[2].text(0.97, 0.92, f"line: minimum {k}\nmedian {int(babies['n_cries'].median())}", transform=axes[2].transAxes,
		ha="right", va="top", color=INK_SECONDARY, fontsize=9)
	axes[0].set_title("Age at cry")
	heading(figure, "When the cries were recorded, and how many each baby has",
		f"{len(cries):,} cries from {len(babies):,} babies. Each baby's acoustic profile is the mean of all its cries "
		f"(at least {k}). Hour of day excludes babies whose recorder clock was corrected.", y=1.0)
	save(figure, "acoustic", "recording_timing_and_cry_counts.png",
		"Histograms of age at cry (days since birth), hour of day of each cry, and number of cries per baby.")


def plot_icc(summary):
	ranked = summary["icc"].sort_values()
	figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, gridspec_kw={"wspace": 0.45})
	for axis, part, title in ((axes[0], ranked.tail(15), "Most baby-specific"), (axes[1], ranked.head(15)[::-1], "Least baby-specific")):
		axis.barh(part.index, part.to_numpy(), color=SERIES, height=0.55)
		for position, value in enumerate(part.to_numpy()):
			axis.text(value, position, f" {value:.2f}", va="center", color=INK_SECONDARY, fontsize=9)
		axis.set_title(title)
		axis.grid(axis="x")
		axis.set_axisbelow(True)
		axis.spines["bottom"].set_visible(False)
		axis.set_xlabel("ICC: share of variance between babies")
	axes[0].set_xlim(0, ranked.max() * 1.15)
	heading(figure, f"How baby-specific is each acoustic feature? Median ICC {ranked.median():.2f}: most variance is within a baby",
		f"ICC(1) from a one-way ANOVA on all cries (unequal cries per baby allowed); the 15 highest and 15 lowest of "
		f"{len(ranked)} features. 0 = cries of one baby vary as much as cries of different babies.", y=0.94)
	save(figure, "acoustic", "acoustic_icc_most_and_least_baby_specific.png",
		"The 15 most and 15 least baby-specific acoustic features by ICC. Data: acoustic_feature_summary.csv (column icc).")


def main():
	cries, babies, features = load()
	continuous, spearman = clinical_tables(babies)
	associations = association_tests(babies)
	summary, redundant, rho = acoustic_tables(cries, features)
	balance, conditions = condition_outcomes(babies, cries, features)

	style()
	clinical_panels = [(label, babies[column]) for column, label in CLINICAL_LABELS.items()]
	clinical_panels.append(("Gestational age (weeks)", babies["gestational_age_days"] / 7))
	plot_distributions(clinical_panels, 4, "Distributions of birth measures: close to symmetric",
		f"One value per baby, n = {len(babies):,} (missing values imputed).", "clinical_birth_measure_distributions.png",
		"clinical", "Distribution of birth weight, length, head circumference and gestational age. Data: "
		"clinical_continuous_summary.csv.")
	balanced = balanced_cries(cries)
	plot_distributions([(label, balanced[column]) for column, label in KEY_ACOUSTIC.items()], 3,
		"Distributions of nine key acoustic measures, per cry: duration and pitch have long right tails",
		f"One value per cry; {len(balanced):,} balanced cries (15 per baby, {len(babies):,} babies).",
		"acoustic_key_measure_distributions.png", "acoustic",
		"Per-cry distribution of nine key acoustic measures (duration, pitch, HNR, CPP, centroid, ...). Data: "
		"acoustic_feature_summary.csv.")
	plot_clinical_categorical(babies)
	plot_timing(cries, babies)
	plot_icc(summary)
	plot_all_features_heatmap(rho, len(balanced), len(babies))
	plot_key_heatmaps(cries, babies)

	print(f"{len(cries):,} cries, {len(babies):,} babies, {len(features)} features\n")
	print(continuous.round(2).to_string())
	print("\nSpearman (weight, head, length, GA):")
	print(spearman.loc[["weight", "length", "head.circumference", "gestational_age_days"], ["weight", "length", "head.circumference", "gestational_age_days"]].round(2).to_string())
	print("\nAssociations with FDR < 0.05:")
	print(associations[associations["p_fdr"] < 0.05].round(4).to_string(index=False))
	print(f"\nAll tests: {len(associations)}; by method: {associations['test'].value_counts().to_dict()}")
	print("\nICC:", summary["icc"].describe().round(3).to_dict())
	print(summary["icc"].sort_values().tail(8).round(3).to_dict())
	print("ICC by statistic:", summary.groupby("statistic")["icc"].median().round(3).to_dict())
	print(f"\n|skew| > 2: {(summary['skew'].abs() > 2).sum()} of {len(summary)}; median IQR outlier % {summary['iqr_outlier_pct'].median():.2f}; max {summary['iqr_outlier_pct'].max():.2f}")
	print(f"Pairs with |rho| >= {REDUNDANT_RHO}: {len(redundant)}; features involved: {len(set(redundant['feature_a']) | set(redundant['feature_b']))}")
	print(redundant.head(6).to_string(index=False))
	print("\nKey acoustic summary:")
	print(summary.loc[list(KEY_ACOUSTIC), ["mean", "median", "sd", "min", "q1", "q3", "max", "skew", "iqr_outlier_pct"]].round(2).to_string())
	print("\nConditions:")
	print(balance.round(3).to_string(index=False))
	for label, group in conditions.groupby("label"):
		print(f"\n{label} vs. rest: {(group['p_fdr'] < 0.05).sum()} of {len(group)} pass FDR 0.05")
		print(group.head(6).round(4).to_string(index=False))
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
