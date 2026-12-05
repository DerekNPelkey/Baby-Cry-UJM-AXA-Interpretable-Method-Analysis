"""Reduce the 160 acoustic features: family rule, correlation-based selection and PCA.

Many features are versions of one measure: computed on all frames, on voiced frames or with silence
removed, and summarised by mean, median or sd. These are reduced first by a fixed rule, so each measure
is described the same way and no family counts several times in the PCA:

1. Frames. Of the versions of one measure and statistic, the voiced one is kept (then no-silence, then
   all frames): the cry's phonation is in its voiced frames, and all-frames amplitude mostly measures
   silence and background (between-baby share of variance, ICC, 0.04 against 0.33 voiced). Another
   version is kept as well only if its cry-level |Spearman rho| with every kept version is below 0.90,
   because then it measures something different.
2. Statistic. Of mean and median, the mean is kept (as in the research questions); the median is kept as
   well only if |rho| < 0.90, which happens where outlier frames pull the mean. The sd is a different
   statistic (spread) and always goes on to step 3.

The survivors are the "candidate" features. Feature selection then takes candidates from highest ICC
down, the ones that say most about the baby, and keeps each only if its absolute Spearman correlation
with everything already kept stays below the threshold. No outcome labels are used; selection against
an outcome must run inside cross-validation, or the test babies influence the chosen features.

Correlations and the cry-level PCA use balanced cries (the same number from every baby, eda.balanced_cries),
so babies who cried most do not dominate them.

PCA runs on the candidates. The PCA in this script is exploratory and fitted on balanced cries. For modelling,
call build_pipeline() and fit it on the training babies only, so that imputation, scaling and PCA never
see the test babies.
"""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eda import DATA_DIR, GRID, INK, INK_SECONDARY, OUTPUTS, SERIES, acoustic_summary_file, balanced_cries, heading, intraclass_correlation, load, save, style


SECOND_SERIES = "#eb6834"
THIRD_SERIES = "#1baf7a"
THRESHOLDS = [0.95, 0.90, 0.80, 0.70]
SELECTION_RHO = 0.90
FAMILY_RHO = 0.90
FRAME_PREFERENCE = ["voiced", "no_silence", "all"]
PREFERRED_STATISTIC = "mean"
VARIANCE_TARGETS = [0.80, 0.90, 0.95]
LOADINGS_SHOWN = 8
COMPONENTS_REPORTED = 10


def build_pipeline(n_components=None):
	"""Median imputation, scaling and PCA. An n_components below 1 is a share of variance to keep."""
	return Pipeline([
		("impute", SimpleImputer(strategy="median")),
		("scale", StandardScaler()),
		("pca", PCA(n_components=n_components, svd_solver="full")),
	])


def selection_file():
	return OUTPUTS.path("selection", "feature_selection_decisions.csv",
		"MASTER FEATURE LIST, read by every later script. One row per acoustic feature (160): its measure, frames "
		"(all / voiced / no_silence) and statistic; 'candidate' = survived the family rule, with the step that dropped "
		"it otherwise and the version that replaced it (and their rho); 'selected' = kept by the greedy |rho| < 0.90 "
		"selection; ICC; and the selected feature that represents it.")


def load_feature_lists(features):
	"""Candidate (after the family rule) and selected features, in the original column order."""
	selection = pd.read_csv(selection_file(), index_col="feature").reindex(features)
	assert selection["candidate"].notna().all(), "feature_selection_decisions.csv is out of date; rerun featureengineering.py"
	candidates = [f for f in features if selection.loc[f, "candidate"]]
	selected = [f for f in features if selection.loc[f, "selected"]]
	return candidates, selected


def parse(feature):
	"""(measure, frames, statistic): specCentroidVoiced_mean -> (specCentroid, voiced, mean)."""
	match = re.fullmatch(r"(.+?)_(mean|median|sd)", feature)
	stem, statistic = (match.group(1), match.group(2)) if match else (feature, "")
	if stem.endswith("_noSilence"):
		return stem[:-len("_noSilence")], "no_silence", statistic
	if stem.endswith("Voiced"):
		return stem[:-len("Voiced")], "voiced", statistic
	return stem, "all", statistic


def keep_preferred(members, rho, step, decisions):
	"""Keep the first member; keep each later one only if |rho| with every kept member is below FAMILY_RHO."""
	kept = [members[0]]
	for feature in members[1:]:
		closest = rho.loc[feature, kept].abs().idxmax()
		if abs(rho.loc[feature, closest]) < FAMILY_RHO:
			kept.append(feature)
		else:
			decisions.loc[feature, ["candidate", "family_step", "replaced_by", "rho_with_replacement"]] = [False, step, closest, rho.loc[feature, closest]]
	return kept


def family_rule(features, rho):
	parts = pd.DataFrame([parse(f) for f in features], index=features, columns=["measure", "frames", "statistic"])
	decisions = parts.assign(candidate=True, family_step="", replaced_by="", rho_with_replacement=np.nan)

	for _, group in parts.groupby(["measure", "statistic"]):
		if len(group) > 1:
			ordered = group.sort_values("frames", key=lambda s: s.map(FRAME_PREFERENCE.index)).index.tolist()
			keep_preferred(ordered, rho, "frames", decisions)

	survivors = parts[decisions["candidate"]]
	for _, group in survivors[survivors["statistic"].isin(["mean", "median"])].groupby(["measure", "frames"]):
		if len(group) > 1:
			ordered = group.sort_values("statistic", key=lambda s: s != PREFERRED_STATISTIC).index.tolist()
			keep_preferred(ordered, rho, "statistic", decisions)
	return decisions


def greedy_selection(rho, icc, threshold):
	"""Walk features from highest ICC down, keeping each one that stays below the threshold with all kept."""
	kept = []
	for feature in icc.sort_values(ascending=False).index:
		if not kept or rho.loc[feature, kept].abs().max() < threshold:
			kept.append(feature)
	return kept


def select_features(rho, icc, decisions):
	candidates = decisions.index[decisions["candidate"]]
	sweep = []
	for threshold in THRESHOLDS:
		kept = greedy_selection(rho.loc[candidates, candidates], icc[candidates], threshold)
		residual = rho.loc[kept, kept].abs().to_numpy()
		np.fill_diagonal(residual, 0)
		assert residual.max() < threshold
		sweep.append((threshold, len(kept), residual.max()))
	sweep = pd.DataFrame(sweep, columns=["spearman_threshold", "features_kept", "max_abs_rho_among_kept"])
	sweep.round(3).to_csv(OUTPUTS.path("selection", "selection_threshold_sweep.csv",
		"How many candidate features the greedy selection keeps at |rho| thresholds 0.95, 0.90 (used), 0.80 and 0.70, "
		"and the largest |rho| left among the kept ones."), index=False)

	kept = greedy_selection(rho.loc[candidates, candidates], icc[candidates], SELECTION_RHO)
	selection = decisions.assign(icc=icc, selected=icc.index.isin(kept))
	selection["represented_by"] = rho[kept].abs().idxmax(axis=1)  # a kept feature correlates 1.0 with itself
	selection["rho_with_representative"] = [rho.loc[f, r] for f, r in zip(selection.index, selection["represented_by"])]
	selection["group_size"] = selection.groupby("represented_by")["icc"].transform("size")
	selection = selection.sort_values(["group_size", "represented_by", "selected"], ascending=[False, True, False])
	selection.round(4).to_csv(selection_file(), index_label="feature")
	return sweep, selection


def run_pca(cries, features):
	pipeline = build_pipeline().fit(cries[features])
	pca = pipeline.named_steps["pca"]
	cumulative = np.cumsum(pca.explained_variance_ratio_)
	needed = {target: int(np.searchsorted(cumulative, target) + 1) for target in VARIANCE_TARGETS}
	return pipeline, cumulative, needed


def describe_components(cries, features, pipeline, cumulative):
	pca = pipeline.named_steps["pca"]
	names = [f"PC{index + 1}" for index in range(COMPONENTS_REPORTED)]
	loadings = pd.DataFrame(pca.components_[:COMPONENTS_REPORTED].T, index=features, columns=names)
	loadings.round(4).to_csv(OUTPUTS.path("selection", "cry_pca_loadings.csv",
		"Loadings of every candidate feature on the first 10 components of the cry-level PCA (balanced cries, "
		"standardised features). Data for cry_pca_top_loadings.png."), index_label="feature")

	scores = pd.DataFrame(pipeline.transform(cries[features])[:, :COMPONENTS_REPORTED], columns=names, index=cries.index)
	scores["baby"] = cries["baby"]
	variance = pd.DataFrame({
		"component": names,
		"explained_variance": pca.explained_variance_ratio_[:COMPONENTS_REPORTED],
		"cumulative": cumulative[:COMPONENTS_REPORTED],
		"icc": intraclass_correlation(scores, names).to_numpy(),
		"top_features": [", ".join(loadings[name].abs().nlargest(5).index) for name in names],
	})
	variance.round(4).to_csv(OUTPUTS.path("selection", "cry_pca_components.csv",
		"First 10 components of the cry-level PCA of candidate features: share and cumulative share of variance, ICC "
		"of the component scores (how baby-specific), and the five largest loadings."), index=False)
	return loadings, variance


def plot_variance(curves, n_cries):
	figure, axis = plt.subplots(figsize=(8, 4))
	longest = max(len(values) for _, values, _ in curves)
	for label, values, color in curves:
		axis.plot(np.arange(1, len(values) + 1), values, color=color, linewidth=2, label=label)
	axis.axhline(0.9, color=INK_SECONDARY, linewidth=0.8)
	axis.text(longest, 0.905, "90%", ha="right", va="bottom", color=INK_SECONDARY, fontsize=9)
	axis.set_xlabel("Number of components")
	axis.set_ylabel("Cumulative share of variance")
	axis.set_ylim(0, 1.02)
	axis.grid(True, color=GRID)
	axis.set_axisbelow(True)
	axis.legend(frameon=False, loc="lower right")
	heading(figure, "Cry-level PCA: components needed to keep a given share of variance",
		f"PCA of standardised features on {n_cries:,} balanced cries (15 per baby). One curve per feature set.", y=0.93)
	save(figure, "selection", "cry_pca_cumulative_variance.png",
		"Cumulative share of variance vs. number of components for the cry-level PCA of all 160 features, the "
		"candidates and the selected features.")


def plot_funnel(selection, roles):
	"""Bar chart of how many features remain after each step, with the reason for each removal."""
	notes = roles.loc[roles["role"] == "excluded", "note"].fillna("")
	duplicates = notes.str.startswith("exact duplicate").sum()
	dead = notes.str.contains("100% missing|all zero", regex=True).sum()
	n_final = len(selection)
	frames = (selection["family_step"] == "frames").sum()
	statistic = (selection["family_step"] == "statistic").sum()
	candidates = int(selection["candidate"].sum())
	selected = int(selection["selected"].sum())
	steps = [
		("Raw acoustic columns", n_final + dead + duplicates, ""),
		("After cleaning", n_final, f"−{dead} dead (all zero or 100% missing), −{duplicates} exact duplicates"),
		("Candidates (family rule)", candidates, f"−{frames} other frame versions, −{statistic} medians (|ρ| ≥ 0.90 with the kept version)"),
		("Selected", selected, f"−{candidates - selected} redundant with a more baby-specific feature (|ρ| ≥ 0.90)"),
	]
	figure, axis = plt.subplots(figsize=(11, 3.2))
	positions = np.arange(len(steps))[::-1]
	axis.barh(positions, [count for _, count, _ in steps], color=SERIES, height=0.55)
	for position, (_, count, reason) in zip(positions, steps):
		axis.text(count, position, f" {count}   {reason}", va="center", color=INK_SECONDARY, fontsize=9)
	axis.set_yticks(positions, [name for name, _, _ in steps])
	axis.set_xlim(0, steps[0][1] * 2.3)
	axis.set_xlabel("Acoustic features")
	axis.grid(axis="x")
	axis.set_axisbelow(True)
	axis.spines["left"].set_visible(False)
	heading(figure, "From raw acoustic columns to the selected features",
		"No clinical label is used at any step. Correlations are per cry on balanced cries (15 per baby). "
		"Details per feature: feature_selection_decisions.csv.", y=0.95)
	save(figure, "selection", "feature_reduction_steps.png",
		"How many acoustic features remain after cleaning, the family rule and greedy selection, and why each group "
		"was removed. Data: feature_selection_decisions.csv and Preprocessing/output/data/column_roles.csv.")


FAMILY_KEPT = SERIES
FAMILY_FRAMES = "#eb6834"
FAMILY_STATISTIC = "#eda100"
FRAME_LABELS = {"voiced": "Voiced frames", "no_silence": "Silence removed", "all": "All frames"}
STATISTICS = ["mean", "median", "sd"]


def plot_family_rule(selection, example="ampl"):
	"""The family rule as a frames x statistic grid: a worked example on one measure, then counts for all features."""
	figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"wspace": 0.12, "width_ratios": [1.25, 1]})
	rows = FRAME_PREFERENCE

	axis = axes[0]
	family = selection[selection["measure"] == example]
	for i, frames in enumerate(rows):
		for j, statistic in enumerate(STATISTICS):
			match = family[(family["frames"] == frames) & (family["statistic"] == statistic)]
			if match.empty:
				continue
			name, row = match.index[0], match.iloc[0]
			if row["candidate"]:
				color, verdict = FAMILY_KEPT, "kept"
			elif row["family_step"] == "frames":
				color, verdict = FAMILY_FRAMES, f"dropped, step 1\nρ = {row['rho_with_replacement']:.2f} with\n{row['replaced_by']}"
			else:
				color, verdict = FAMILY_STATISTIC, f"dropped, step 2\nρ = {row['rho_with_replacement']:.2f} with\n{row['replaced_by']}"
			axis.add_patch(plt.Rectangle((j + 0.04, -i - 0.96), 0.92, 0.92, color=color, alpha=1 if row["candidate"] else 0.22, linewidth=0))
			text_color = "white" if row["candidate"] else INK
			axis.text(j + 0.5, -i - 0.3, name, ha="center", va="center", fontsize=9, color=text_color, weight="bold")
			axis.text(j + 0.5, -i - 0.62, verdict, ha="center", va="center", fontsize=8, color=text_color, linespacing=1.2)
	axis.set_title(f"Worked example: the {len(family)} amplitude versions ({len(family[family['candidate']])} kept)", pad=10)

	axis = axes[1]
	for i, frames in enumerate(rows):
		for j, statistic in enumerate(STATISTICS):
			cell = selection[(selection["frames"] == frames) & (selection["statistic"] == statistic)]
			before, after = len(cell), int(cell["candidate"].sum())
			if before == 0:
				continue
			axis.add_patch(plt.Rectangle((j + 0.04, -i - 0.96), 0.92, 0.92, color=SERIES, alpha=0.15 + 0.85 * after / before, linewidth=0))
			text_color = "white" if after / before > 0.5 else INK
			axis.text(j + 0.5, -i - 0.42, f"{before} → {after}", ha="center", va="center", fontsize=13, color=text_color, weight="bold")
			axis.text(j + 0.5, -i - 0.7, f"{before - after} dropped", ha="center", va="center", fontsize=8.5, color=text_color)
	other = selection[~selection["statistic"].isin(STATISTICS)]
	axis.set_title(f"All features: {len(selection)} → {int(selection['candidate'].sum())} candidates", pad=10)
	if len(other):
		axis.text(0, -3.08, f"Not in the grid: {len(other)} single-value features (MFCCs V1-V12, duration, voiced share) → "
			f"{int(other['candidate'].sum())}; step 1 only: {', '.join(other.index[~other['candidate']])} dropped for "
			f"{', '.join(other.loc[~other['candidate'], 'replaced_by'])}.", fontsize=8.5, color=INK_SECONDARY, va="top")

	for axis in axes:
		axis.set_xlim(0, 3)
		axis.set_ylim(-3, 0)
		axis.set_xticks([0.5, 1.5, 2.5], ["mean", "median", "sd"])
		axis.xaxis.tick_top()
		axis.set_yticks([-0.5, -1.5, -2.5], [FRAME_LABELS[f] for f in rows])
		axis.tick_params(length=0)
		for spine in axis.spines.values():
			spine.set_visible(False)
	axes[1].set_yticklabels([])
	handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_KEPT), plt.Rectangle((0, 0), 1, 1, color=FAMILY_FRAMES, alpha=0.35),
		plt.Rectangle((0, 0), 1, 1, color=FAMILY_STATISTIC, alpha=0.35)]
	figure.legend(handles, ["kept (candidate)", "dropped in step 1: frames", "dropped in step 2: statistic"], loc="lower left",
		bbox_to_anchor=(0.125, -0.04), ncol=3, frameon=False, fontsize=9)
	heading(figure, "The family rule: one version of each measure, unless another version measures something different",
		"Step 1, frames (down each column): keep the voiced version, then silence removed, then all frames; a later version stays only if "
		f"|Spearman ρ| < {FAMILY_RHO:.2f} with every kept one.\n"
		f"Step 2, statistic (across mean and median in each row): keep the mean; the median stays only if |ρ| < {FAMILY_RHO:.2f}. "
		"The sd measures spread, so it always goes on. ρ per cry on balanced cries (15 per baby); no clinical label used.", y=1.0)
	save(figure, "selection", "family_rule.png",
		"How the family rule reduces the versions of each measure (frames x statistic). Left: the amplitude family, each version "
		"kept or dropped with the version that replaced it and their rho. Right: features before -> after in each cell, over all "
		"features. Data: feature_selection_decisions.csv.")


def plot_loadings(loadings, variance, n_features, n_cries):
	figure, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"wspace": 0.75})
	for axis, name, share in zip(axes, loadings.columns, variance["explained_variance"]):
		column = loadings[name]
		top = column.reindex(column.abs().sort_values(ascending=False).index).head(LOADINGS_SHOWN)[::-1]
		axis.barh(top.index, top.to_numpy(), color=SERIES, height=0.55)
		axis.axvline(0, color=INK_SECONDARY, linewidth=0.8)
		axis.grid(axis="x")
		axis.set_axisbelow(True)
		axis.spines["left"].set_visible(False)
		axis.set_title(f"{name}: {share:.0%} of variance")
		axis.set_xlabel("Loading")
	heading(figure, f"Cry-level PCA: the features that define the first three components ({n_features} candidate features)",
		f"{LOADINGS_SHOWN} largest |loadings| per component; standardised features, {n_cries:,} balanced cries (15 per baby). "
		"A component's sign is arbitrary.", y=1.0)
	save(figure, "selection", "cry_pca_top_loadings.png",
		"The largest loadings on cry-level PC1-PC3 (PC1 spectral quartiles/centroid, PC2 roughness/HNR, PC3 pitch). "
		"Data: cry_pca_loadings.csv.")


def main():
	cries, _, features = load()
	cries = balanced_cries(cries)
	rho = cries[features].rank().corr()
	icc = pd.read_csv(acoustic_summary_file(), index_col="feature")["icc"].reindex(features)
	decisions = family_rule(features, rho)
	sweep, selection = select_features(rho, icc, decisions)
	candidates, selected = load_feature_lists(features)

	_, all_cumulative, all_needed = run_pca(cries, features)
	pipeline, candidate_cumulative, candidate_needed = run_pca(cries, candidates)
	_, selected_cumulative, selected_needed = run_pca(cries, selected)
	loadings, variance = describe_components(cries, candidates, pipeline, candidate_cumulative)

	style()
	plot_variance([
		(f"All {len(features)} features", all_cumulative, SERIES),
		(f"{len(candidates)} candidates (family rule)", candidate_cumulative, SECOND_SERIES),
		(f"{len(selected)} selected features", selected_cumulative, THIRD_SERIES),
	], len(cries))
	plot_loadings(loadings, variance, len(candidates), len(cries))
	plot_funnel(selection, pd.read_csv(DATA_DIR / "column_roles.csv"))
	plot_family_rule(selection.fillna({"statistic": ""}))

	pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 90)
	dropped = selection[~selection["candidate"]]
	print(f"Family rule: {len(features)} -> {len(candidates)} candidates; dropped by step: {dropped['family_step'].value_counts().to_dict()}")
	print("Kept beside the preferred version (|rho| < 0.90):")
	parts = selection.loc[candidates]
	for keys, group in parts.groupby(["measure", "statistic"]):
		if len(group) > 1:
			print("  frames:", list(group.index))
	for keys, group in parts[parts["statistic"].isin(["mean", "median"])].groupby(["measure", "frames"]):
		if len(group) > 1:
			print("  statistic:", list(group.index))
	print()
	print(sweep.round(3).to_string(index=False))
	print(f"\nSelected at |rho| >= {SELECTION_RHO}: {len(selected)} features, median ICC {selection.loc[selected, 'icc'].median():.3f}")
	print("Frames of selected features:", selection.loc[selected, "frames"].value_counts().to_dict())
	print("Named features kept?", {name: bool(selection.loc[name, "selected"]) for name in ("pitch_mean", "HNRVoiced_mean", "CPP_mean", "duration_noSilence", "amplVoiced_mean")})
	print(f"\nComponents needed, all {len(features)}: {all_needed}; candidates: {candidate_needed}; selected: {selected_needed}")
	print(variance.round(3).to_string(index=False))
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
