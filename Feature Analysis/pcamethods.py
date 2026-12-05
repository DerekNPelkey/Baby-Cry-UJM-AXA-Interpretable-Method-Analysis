"""Random Forest Gini importance, DBSCAN and X-means on the PCA data.

PCA data: one row per baby, the mean of its usable cries for the candidate acoustic features (after the
family rule in featureengineering.py), median-imputed, standardised and reduced by PCA to the components
that keep 90% of the variance. This is the same "acoustic_pca" set the classifiers use.

Random Forest (supervised). For each binary clinical label with enough cases, a forest predicts the label
from the components. Cross-validated ROC-AUC shows whether there is any signal at all, with PCA refitted
inside every fold. The same forest on the selected features (no PCA) is the comparison. Gini importance
(mean decrease in impurity) is then taken from a forest fitted on every baby. A forest that predicts
nothing still spreads its importance across the components, so each component's importance is compared
with a null from forests fitted on shuffled labels.

DBSCAN and X-means (unsupervised). Both cluster the component scores without seeing any label. DBSCAN uses
min_samples = 2 x components and eps at the knee of the k-distance curve; an eps sweep shows how much the
result depends on that choice. X-means is k-means that keeps splitting a cluster in two while the split
raises the BIC (Pelleg and Moore, 2000), so it chooses k itself. Each clustering is then compared with
the other and with the clinical labels and cry count.

Run eda.py and featureengineering.py first. Writes pm_* files to Feature Analysis/output/.
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from correlationheatmaps import CLINICAL, clinical_table
from eda import CONDITION_LABELS, GRID, INK, INK_SECONDARY, MUTED, OUTPUTS, SERIES, SURFACE, analysable_labels, heading, load, save, style
from featureengineering import build_pipeline, load_feature_lists


warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

SEED = 502
PCA_VARIANCE = 0.90
FOLDS = 5
REPEATS = 5
NULL_FITS = 50
FDR = 0.05
FOREST = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED)
XMEANS_MAX_K = 20
MIN_SPLIT_SIZE = 10
EPS_SWEEP = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
MONTE_CARLO_RESAMPLES = 9999
CATEGORICAL = ["sex", "maternity", "recorder", "delivery.method"] + [label for label in CONDITION_LABELS if label in analysable_labels()]
CONTINUOUS = ["weight", "length", "head.circumference", "gestational_age_days", "weight_for_ga_z", "gravidity", "parity", "n_cries_eligible", "age_mean"]
CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER_COLOR = "#c3c2b7"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
VARIABLE_LABELS = {**CLINICAL, "sex": "Sex", "maternity": "Maternity site", "recorder": "Recorder", "delivery.method": "Delivery method",
	"n_cries_eligible": "Eligible cries", "age_mean": "Age at cry"}


# ---------- data ----------

def build_data(cries, babies, features):
	means = cries.groupby("baby")[features].mean().reindex(babies.index)
	pipeline = build_pipeline(PCA_VARIANCE).fit(means)
	n_components = pipeline.named_steps["pca"].n_components_
	names = [f"PC{index + 1}" for index in range(n_components)]
	scores = pd.DataFrame(pipeline.transform(means), index=babies.index, columns=names)
	loadings = pd.DataFrame(pipeline.named_steps["pca"].components_.T, index=features, columns=names)
	variance = pd.Series(pipeline.named_steps["pca"].explained_variance_ratio_, index=names)
	return means, scores, loadings, variance


# ---------- random forest ----------

def forest_pipeline(use_pca):
	if use_pca:
		return Pipeline([("prepare", build_pipeline(PCA_VARIANCE)), ("model", clone(FOREST))])
	return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", clone(FOREST))])


def cross_validated_auc(X, y, use_pca):
	"""Out-of-fold ROC-AUC per repeat; preprocessing (and PCA) is refitted on each training fold."""
	aucs = []
	for repeat in range(REPEATS):
		scores = np.zeros(len(y))
		for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + repeat).split(X, y):
			scores[test] = forest_pipeline(use_pca).fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])[:, 1]
		aucs.append(roc_auc_score(y, scores))
	return np.mean(aucs), np.min(aucs), np.max(aucs)


def gini_importance(scores, y):
	"""Mean decrease in Gini impurity on every baby, with a shuffled-label null for each component."""
	observed = clone(FOREST).fit(scores, y).feature_importances_
	rng = np.random.default_rng(SEED)
	null = np.array([clone(FOREST).set_params(random_state=SEED + i).fit(scores, rng.permutation(y)).feature_importances_ for i in range(NULL_FITS)])
	return observed, np.quantile(null, 0.95, axis=0), null.mean(axis=0)


def run_forests(clinical, means, scores, selected, loadings):
	labels = [c for c in clinical if clinical[c].isin([0, 1]).all()]  # clinical_table keeps only analysable labels
	performance, importance = [], []
	for label in labels:
		present = clinical[label].notna()
		y = clinical.loc[present, label].astype(int).to_numpy()
		pca_auc = cross_validated_auc(means.loc[present], y, use_pca=True)
		raw_auc = cross_validated_auc(means.loc[present, selected], y, use_pca=False)
		performance.append((label, int(y.sum()), len(y), *pca_auc, *raw_auc))
		observed, null_95, null_mean = gini_importance(scores.loc[present], y)
		for component, value, cutoff, mean in zip(scores.columns, observed, null_95, null_mean):
			top = loadings[component].abs().nlargest(3).index
			importance.append((label, component, value, mean, cutoff, value > cutoff, ", ".join(top)))
		print(f"  {label}: PCA AUC {pca_auc[0]:.3f}, selected-features AUC {raw_auc[0]:.3f}", flush=True)
	performance = pd.DataFrame(performance, columns=["label", "cases", "babies", "pca_auc", "pca_auc_min", "pca_auc_max",
		"selected_auc", "selected_auc_min", "selected_auc_max"])
	importance = pd.DataFrame(importance, columns=["label", "component", "gini_importance", "null_mean", "null_95", "above_null", "top_loading_features"])
	return performance, importance


# ---------- clustering ----------

def knee(values):
	"""Index of the point furthest from the straight line joining the ends of a sorted curve (Kneedle)."""
	x = np.linspace(0, 1, len(values))
	y = (values - values[0]) / (values[-1] - values[0])
	return int(np.argmax(x - y))


def run_dbscan(scores):
	min_samples = 2 * scores.shape[1]
	distances = NearestNeighbors(n_neighbors=min_samples).fit(scores).kneighbors(scores)[0][:, -1]
	ordered = np.sort(distances)
	eps = ordered[knee(ordered)]
	sweep = []
	for factor in EPS_SWEEP:
		labels = DBSCAN(eps=eps * factor, min_samples=min_samples).fit_predict(scores)
		sizes = pd.Series(labels[labels >= 0]).value_counts()
		sweep.append((factor, eps * factor, len(sizes), (labels == -1).mean() * 100, sizes.max() if len(sizes) else 0))
	sweep = pd.DataFrame(sweep, columns=["eps_factor", "eps", "clusters", "noise_pct", "largest_cluster"])
	labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scores)
	return labels, eps, min_samples, ordered, sweep


def bic(X, labels, centers):
	"""BIC of a k-means fit read as spherical Gaussians with one shared variance (higher is better)."""
	n, d = X.shape
	k = len(centers)
	if n <= k:
		return -np.inf
	sse = ((X - centers[labels]) ** 2).sum()
	variance = sse / (d * (n - k))
	sizes = np.bincount(labels, minlength=k)
	sizes = sizes[sizes > 0]
	log_likelihood = (sizes * np.log(sizes / n)).sum() - n * d / 2 * np.log(2 * np.pi * variance) - d * (n - k) / 2
	parameters = (k - 1) + k * d + 1
	return log_likelihood - parameters / 2 * np.log(n)


def xmeans(X, max_k=XMEANS_MAX_K):
	"""Start from one cluster; split each cluster in two when its local BIC improves, refit globally, repeat."""
	centers = X.mean(axis=0, keepdims=True)
	history = []
	while True:
		model = KMeans(n_clusters=len(centers), init=centers, n_init=1, random_state=SEED).fit(X)
		centers, labels = model.cluster_centers_, model.labels_
		history.append((len(centers), bic(X, labels, centers)))
		new_centers = []
		for cluster in range(len(centers)):
			members = X[labels == cluster]
			total_if_split = len(new_centers) + 2 + (len(centers) - cluster - 1)
			if len(members) < MIN_SPLIT_SIZE or total_if_split > max_k:
				new_centers.append(centers[cluster])
				continue
			parent = bic(members, np.zeros(len(members), dtype=int), centers[[cluster]])
			child = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(members)
			if bic(members, child.labels_, child.cluster_centers_) > parent:
				new_centers.extend(child.cluster_centers_)
			else:
				new_centers.append(centers[cluster])
		new_centers = np.array(new_centers)
		if len(new_centers) == len(centers):
			return labels, pd.DataFrame(history, columns=["k", "bic"])
		centers = new_centers


def cramers_v(table):
	chi2 = stats.chi2_contingency(table, correction=False)[0]
	return np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))


def compare_with_clinical(groups, babies, method):
	"""Each variable against the cluster labels: Cramer's V for categories, epsilon-squared for numbers."""
	rows = []
	for variable in CATEGORICAL:
		table = pd.crosstab(groups, babies[variable])
		table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
		if min(table.shape) < 2:
			continue
		expected = stats.contingency.expected_freq(table)
		if expected.min() < 5:
			method_mc = stats.MonteCarloMethod(n_resamples=MONTE_CARLO_RESAMPLES, rng=SEED)
			p_value = stats.chi2_contingency(table, correction=False, method=method_mc).pvalue
		else:
			p_value = stats.chi2_contingency(table, correction=False)[1]
		present = babies[variable].notna()
		nmi = normalized_mutual_info_score(groups[present], babies.loc[present, variable].astype(str))
		rows.append((method, variable, "Cramer's V", cramers_v(table), nmi, p_value))
	for variable in CONTINUOUS:
		samples = [babies.loc[groups == g, variable].dropna() for g in sorted(groups.unique())]
		samples = [s for s in samples if len(s)]
		h, p_value = stats.kruskal(*samples)
		n = sum(len(s) for s in samples)
		rows.append((method, variable, "epsilon squared", max(0.0, (h - len(samples) + 1) / (n - len(samples))), np.nan, p_value))
	result = pd.DataFrame(rows, columns=["method", "variable", "effect_measure", "effect", "nmi", "p"])
	result["p_fdr"] = multipletests(result["p"], method="fdr_bh")[1]
	return result


def cluster_profiles(groups, babies, scores, method):
	frame = pd.DataFrame({"cluster": groups})
	frame["babies"] = 1
	for column in ("weight", "gestational_age_days", "n_cries_eligible", "age_mean"):
		frame[column] = babies[column]
	frame["male_pct"] = (babies["sex"] == "M") * 100
	frame["site_b_pct"] = (babies["maternity"] == "B") * 100
	frame = frame.join(scores[["PC1", "PC2", "PC3"]])
	profile = frame.groupby("cluster").agg({"babies": "sum", **{c: "mean" for c in frame.columns if c not in ("cluster", "babies")}})
	return profile.assign(method=method).reset_index()


# ---------- plots ----------

def plot_forest(performance, importance, variance, n_selected):
	labels = [VARIABLE_LABELS[label] for label in performance["label"]]
	matrix = importance.pivot(index="label", columns="component", values="gini_importance").loc[performance["label"], variance.index]
	flagged = importance.pivot(index="label", columns="component", values="above_null").loc[performance["label"], variance.index]
	ratio = matrix * len(variance.index)  # 1.0 = an equal share for every component

	figure = plt.figure(figsize=(16, 0.5 * len(labels) + 2.8))
	grid = figure.add_gridspec(1, 2, width_ratios=[1, 3.6], wspace=0.05)
	left, right = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])
	positions = np.arange(len(labels))
	for column, color, offset, name in (("pca_auc", SERIES, -0.14, "PCA data"), ("selected_auc", "#eb6834", 0.14, f"{n_selected} selected features")):
		left.hlines(positions + offset, performance[f"{column}_min"], performance[f"{column}_max"], color=color, linewidth=2, alpha=0.45)
		left.scatter(performance[column], positions + offset, color=color, s=40, zorder=3, edgecolor=SURFACE, linewidth=1, label=name)
	left.axvline(0.5, color=INK_SECONDARY, linewidth=0.9)
	left.set_yticks(positions, [f"{l}  ({c})" for l, c in zip(labels, performance["cases"])])
	left.set_ylim(len(labels) - 0.5, -0.5)
	left.set_xlim(0.35, max(0.85, performance[["pca_auc_max", "selected_auc_max"]].max().max() + 0.03))
	left.grid(axis="x", color=GRID)
	left.set_axisbelow(True)
	left.spines["left"].set_visible(False)
	left.set_xlabel("Cross-validated ROC-AUC (dot: mean of repeats, line: range)")
	left.set_title("Can the label be predicted?")
	left.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.5)

	image = right.imshow(ratio.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=max(3, np.ceil(ratio.max().max())), aspect="auto", interpolation="nearest")
	right.set_xticks(range(len(variance)), [f"{c}\n{v:.0%}" for c, v in variance.items()], fontsize=6.5)
	right.set_yticks(positions, [])
	right.set_xticks(np.arange(len(variance) + 1) - 0.5, minor=True)
	right.set_yticks(positions[:-1] + 0.5, minor=True)
	right.grid(which="minor", color=SURFACE, linewidth=1.5)
	right.tick_params(which="minor", length=0)
	for side in right.spines.values():
		side.set_visible(False)
	rows, columns = np.nonzero(flagged.to_numpy())
	right.scatter(columns, rows, marker="o", s=14, facecolor="white", edgecolor=INK, linewidth=0.8)
	n_tests = ratio.size
	right.set_title(f"      Gini importance per component, ×1 = equal share. ○ = above the 95th percentile of {NULL_FITS} shuffled-label forests\n"
		f"      (uncorrected: about {n_tests * 0.05:.0f} of {n_tests} cells would pass by chance)", fontsize=10)
	figure.colorbar(image, ax=right, shrink=0.8, pad=0.01, label="Importance ÷ equal share")
	heading(figure, "Random Forest on the PCA data: weak prediction, so Gini importance is mostly spread evenly",
		f"One row per baby (n = {int(performance['babies'].iloc[0]):,}); label (cases). Left: {REPEATS}x repeated "
		f"{FOLDS}-fold cross-validation, PCA refitted in every fold. Right: forest fitted on all babies; "
		"under each component its share of variance.", y=1.03)
	save(figure, "forest", "random_forest_auc_and_gini_importance.png",
		"Left: cross-validated ROC-AUC per analysable label, PCA data vs. selected features. Right: Gini importance of "
		"each PCA component per label, relative to an equal share; circles = above the shuffled-label 95th percentile. "
		"Data: random_forest_auc.csv, random_forest_gini_importance.csv.")


def scatter_clusters(axis, scores, groups, title):
	counts = groups[groups >= 0].value_counts()
	colors = {cluster: CATEGORICAL_COLORS[i] if i < len(CATEGORICAL_COLORS) else OTHER_COLOR for i, cluster in enumerate(counts.index)}
	noise = groups == -1
	axis.scatter(scores.loc[noise, "PC1"], scores.loc[noise, "PC2"], s=10, color=MUTED, alpha=0.5, linewidths=0, label=f"Noise ({noise.sum()})")
	for cluster in counts.index[::-1]:
		member = groups == cluster
		label = f"Cluster {cluster} ({member.sum()})" if colors[cluster] != OTHER_COLOR else None
		axis.scatter(scores.loc[member, "PC1"], scores.loc[member, "PC2"], s=12, color=colors[cluster], alpha=0.8, linewidths=0.3, edgecolors=SURFACE, label=label)
	if (counts.index.size > len(CATEGORICAL_COLORS)):
		axis.scatter([], [], s=12, color=OTHER_COLOR, label=f"{counts.index.size - len(CATEGORICAL_COLORS)} smaller clusters")
	axis.set_xlabel("PC1")
	axis.set_ylabel("PC2")
	axis.grid(True, color=GRID)
	axis.set_axisbelow(True)
	axis.set_title(title)
	handles, labels = axis.get_legend_handles_labels()
	if noise.sum() == 0:
		handles, labels = handles[1:], labels[1:]
	axis.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, markerscale=1.5)


def plot_clusters(scores, xm, db, k_distances, eps, min_samples, history):
	figure, axes = plt.subplots(2, 2, figsize=(13, 11.5), gridspec_kw={"hspace": 0.62, "wspace": 0.22})
	best_k = int(history.loc[history["bic"].idxmax(), "k"])
	if xm.nunique() >= XMEANS_MAX_K and history["bic"].is_monotonic_increasing:
		capped = " (the cap: BIC never stopped rising)"
	elif best_k != xm.nunique():
		capped = f" (global BIC peaks at k = {best_k}; local splits continued)"
	else:
		capped = ""
	scatter_clusters(axes[0, 0], scores, xm, f"X-means: k = {xm.nunique()}{capped}")
	scatter_clusters(axes[0, 1], scores, db, f"DBSCAN: {db[db >= 0].nunique()} cluster(s), {(db == -1).mean():.0%} noise")

	axes[1, 0].plot(history["k"], history["bic"], color=SERIES, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE)
	axes[1, 0].set_xlabel("k after each X-means round")
	axes[1, 0].set_ylabel("BIC (higher is better)")
	axes[1, 0].set_title("X-means: BIC as clusters are split")
	axes[1, 0].grid(True, color=GRID)
	axes[1, 0].set_axisbelow(True)

	axes[1, 1].plot(np.arange(len(k_distances)), k_distances, color=SERIES, linewidth=2)
	axes[1, 1].axhline(eps, color=INK_SECONDARY, linewidth=0.9)
	axes[1, 1].text(0, eps, f" eps = {eps:.2f} (knee)", va="bottom", color=INK_SECONDARY, fontsize=9)
	axes[1, 1].set_xlabel("Babies, sorted")
	axes[1, 1].set_ylabel(f"Distance to {min_samples}th neighbour")
	axes[1, 1].set_title("DBSCAN: k-distance curve used to pick eps")
	axes[1, 1].grid(True, color=GRID)
	axes[1, 1].set_axisbelow(True)
	heading(figure, "Unsupervised clustering of babies on the PCA data (shown on PC1 and PC2)",
		f"One point per baby (n = {len(scores):,}); clustering uses all {scores.shape[1]} components that keep 90% of "
		"the variance of baby means, PC1 and PC2 are only the view. No label is seen.", y=0.93)
	save(figure, "clusters", "clusters_xmeans_dbscan.png",
		"Top: X-means and DBSCAN clusters on PC1/PC2. Bottom: X-means BIC per round and the DBSCAN k-distance curve "
		"used to choose eps. Data: cluster_assignments.csv, xmeans_bic_by_round.csv, dbscan_eps_sweep.csv.")


def plot_cluster_clinical(comparison):
	matrix = comparison.pivot(index="variable", columns="method", values="effect")
	significant = comparison.pivot(index="variable", columns="method", values="p_fdr") < FDR
	order = CATEGORICAL + CONTINUOUS
	order = [v for v in order if v in matrix.index]
	matrix, significant = matrix.loc[order], significant.loc[order]
	figure, axis = plt.subplots(figsize=(5.6, 0.42 * len(order) + 1.6))
	limit = max(0.3, matrix.max().max())
	image = axis.imshow(matrix.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=limit, aspect="auto", interpolation="nearest")
	axis.set_xticks(range(matrix.shape[1]), matrix.columns)
	axis.set_yticks(range(len(order)), [f"{VARIABLE_LABELS.get(v, v)}  ({'V' if v in CATEGORICAL else 'ε²'})" for v in order])
	axis.xaxis.tick_top()
	for side in axis.spines.values():
		side.set_visible(False)
	for row in range(matrix.shape[0]):
		for column in range(matrix.shape[1]):
			value = matrix.iat[row, column]
			if np.isnan(value):
				continue
			axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8.5,
				color="white" if value > 0.6 * limit else INK, fontweight="bold" if significant.iat[row, column] else "normal")
	figure.colorbar(image, ax=axis, shrink=0.6, pad=0.03, label="Effect size")
	figure.suptitle("Do the clusters line up with clinical labels?", x=0.02, y=1.0, ha="left", fontsize=13, color=INK)
	axis.set_title(f"V: Cramér's V; ε²: Kruskal-Wallis. Bold: FDR < {FDR}.\nV grows with the number of clusters, so X-means and DBSCAN are not on equal footing.",
		fontsize=9, color=INK_SECONDARY, pad=26)
	save(figure, "clusters", "clusters_vs_clinical_variables.png",
		"Effect size of each clinical variable across the X-means and DBSCAN clusters; bold = FDR < 0.05. "
		"Data: clusters_vs_clinical_variables.csv.")


# ---------- main ----------

def main():
	cries, babies, features = load()
	clinical, _ = clinical_table(babies)
	candidates, selected = load_feature_lists(features)
	means, scores, loadings, variance = build_data(cries, babies, candidates)
	print(f"{len(scores):,} babies; {scores.shape[1]} components keep {variance.sum():.1%} of the variance", flush=True)

	print("Random Forest:", flush=True)
	performance, importance = run_forests(clinical, means, scores, selected, loadings)
	performance.round(4).to_csv(OUTPUTS.path("forest", "random_forest_auc.csv",
		f"Per analysable label: cases, babies, and cross-validated ROC-AUC (mean, min, max over {REPEATS} repeats) on "
		"the PCA data and on the selected features."), index=False)
	importance.round(5).to_csv(OUTPUTS.path("forest", "random_forest_gini_importance.csv",
		f"Per label and PCA component: Gini importance, mean and 95th percentile over {NULL_FITS} shuffled-label forests, "
		"whether it beats that percentile (uncorrected), and the component's three largest loadings."), index=False)

	X = scores.to_numpy()
	xm_labels, history = xmeans(X)
	db_labels, eps, min_samples, k_distances, sweep = run_dbscan(X)
	xm = pd.Series(xm_labels, index=scores.index, name="xmeans")
	db = pd.Series(db_labels, index=scores.index, name="dbscan")
	pd.concat([xm, db], axis=1).to_csv(OUTPUTS.path("clusters", "cluster_assignments.csv",
		"Cluster of every baby under X-means and DBSCAN (-1 = DBSCAN noise)."))
	sweep.round(4).to_csv(OUTPUTS.path("clusters", "dbscan_eps_sweep.csv",
		"DBSCAN at multiples of the chosen eps: clusters found, % noise, largest cluster. Shows how much the result "
		"depends on eps."), index=False)
	history.round(2).to_csv(OUTPUTS.path("clusters", "xmeans_bic_by_round.csv",
		"X-means: number of clusters and global BIC after each splitting round (higher BIC is better)."), index=False)

	clustered = db >= 0
	agreement = {
		"xmeans_k": xm.nunique(), "dbscan_clusters": db[clustered].nunique(), "dbscan_noise_pct": (~clustered).mean() * 100,
		"dbscan_eps": eps, "dbscan_min_samples": min_samples,
		"xmeans_silhouette": silhouette_score(X, xm) if xm.nunique() > 1 else np.nan,
		"dbscan_silhouette_non_noise": silhouette_score(X[clustered], db[clustered]) if db[clustered].nunique() > 1 else np.nan,
		"ari_all_noise_as_group": adjusted_rand_score(xm, db), "nmi_all_noise_as_group": normalized_mutual_info_score(xm, db),
		"ari_non_noise": adjusted_rand_score(xm[clustered], db[clustered]) if clustered.any() else np.nan,
	}
	pd.Series(agreement).round(4).to_csv(OUTPUTS.path("clusters", "cluster_quality_and_agreement.csv",
		"Clusters found, DBSCAN parameters and noise, silhouette scores (near 0 = no separation), and agreement between "
		"X-means and DBSCAN (adjusted Rand index, normalised mutual information; 0 = no agreement)."), header=["value"])

	comparison = pd.concat([compare_with_clinical(xm, babies, "X-means"), compare_with_clinical(db.astype(str).replace("-1", "noise"), babies, "DBSCAN")])
	comparison.to_csv(OUTPUTS.path("clusters", "clusters_vs_clinical_variables.csv",
		"Each clinical variable vs. cluster membership: Cramer's V (categorical) or epsilon squared (continuous, "
		"Kruskal-Wallis), NMI, p and FDR p."), index=False, float_format="%.6g")
	profiles = pd.concat([cluster_profiles(xm, babies, scores, "X-means"), cluster_profiles(db, babies, scores, "DBSCAN")])
	profiles.round(3).to_csv(OUTPUTS.path("clusters", "cluster_profiles.csv",
		"Per cluster: babies, mean weight (g), gestational age (days), eligible cries, age at cry (days), % male, "
		"% site B, and mean PC1-PC3 scores."), index=False)

	style()
	plot_forest(performance, importance, variance, len(selected))
	plot_clusters(scores, xm, db, k_distances, eps, min_samples, history)
	plot_cluster_clinical(comparison)

	pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 70)
	print("\n", performance.round(3).to_string(index=False))
	above = importance[importance["above_null"]].sort_values(["label", "gini_importance"], ascending=[True, False])
	print("\nComponents above the shuffled-label null:")
	print(above.round(4).to_string(index=False))
	print("\nAgreement:", {k: round(v, 3) if isinstance(v, float) else v for k, v in agreement.items()})
	print("\nDBSCAN eps sweep:\n", sweep.round(3).to_string(index=False))
	print("\nX-means BIC:\n", history.round(1).to_string(index=False))
	print("\nClusters vs clinical (FDR < 0.05):")
	print(comparison[comparison["p_fdr"] < FDR].round(4).to_string(index=False))
	print("\nProfiles:\n", profiles.round(2).to_string(index=False))
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
