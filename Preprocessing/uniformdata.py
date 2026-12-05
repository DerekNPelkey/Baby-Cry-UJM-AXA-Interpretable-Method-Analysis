"""Build the uniform analysis set: the same babies everywhere, every eligible cry kept, no missing values.

Every later script reads only these files, so every analysis describes the same babies on the same
footing. Each rule is backed by a statistical test or estimate, written beside the data:

1. Eligible cries. A cry is eligible if every acoustic feature was computed, its timestamp lies inside its
   baby's logged session (a cry outside it may belong to another baby) and its age is known.
2. Cries per baby. A baby's acoustic profile is the mean of ALL its eligible cries; each baby is one row,
   so babies weigh equally. The reliability of a mean of k cries follows from the intraclass correlation
   (ICC) by the Spearman-Brown formula k ICC / (1 + (k - 1) ICC). MIN_CRIES = 15 is the smallest k that
   gives a median reliability of 0.80 across the 160 features; babies with fewer eligible cries are
   excluded. Babies with more cries have more reliable means. That unequal precision can only bias a
   result if cry count is related to the clinical variables, or changes the spread of the baby means;
   both are tested (uniform_cry_count.csv, uniform_cry_count_dispersion.csv).
3. Missing clinical values. Little's MCAR test, and a test of each variable's missingness against every
   other variable, check that values are missing at random. Continuous values are then imputed by chained
   equations (Bayesian ridge, 20 posterior draws, averaged), with acoustic principal components as auxiliary
   predictors so that imputed values keep their relation to the cry. The fraction of missing information
   (Rubin's rules) bounds how much imputation can move any correlation. Categorical values take the
   prediction of the method with the best cross-validated accuracy, but only if it beats always guessing
   the majority class (binomial test); otherwise the majority class.
4. Rare labels. A binary label is analysed only if a two-sample test has at least 80% power to detect a
   medium effect (Cohen's d = 0.5) at alpha = 0.05. Labels below that are reported as not analysable.
5. Inferred label. Growth delay has too few cases. Small for gestational age (SGA: birth weight below the
   10th percentile for gestational age and sex in this cohort) is inferred from weight and gestational age
   as a better-powered stand-in, and validated against the recorded growth-delay cases.

Run after cleanmetadata.py. Writes the analysis set to Preprocessing/output/data/ and the evidence for each rule
to one numbered folder per subject (each with a README.md).
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Feature Analysis"))
from eda import GRID, INK_SECONDARY, MUTED, SERIES, heading, intraclass_correlation, save, style  # noqa: E402
from outputs import PREPROCESSING_OUTPUTS as OUTPUTS  # noqa: E402


MIN_CRIES = 15
DISPERSION_BINS = 4
TARGET_RELIABILITY = 0.80
MAX_K = 60
SEED = 502
IMPUTATIONS = 20
AUX_COMPONENTS = 10
CV_FOLDS = 5
EFFECT_SIZE = 0.5
ALPHA = 0.05
POWER = 0.80
SGA_PERCENTILE = 10
MONTE_CARLO_RESAMPLES = 9999
SPEARMAN_VARIANCE = 1.06  # Fieller et al.: var(atanh(rho)) is about 1.06 / (n - 3)

CONTINUOUS_IMPUTED = ["length", "head.circumference", "gestational_age_days", "gravidity", "parity"]
INTEGER = {"gravidity", "parity"}
CATEGORICAL_IMPUTED = ["site_b", "resuscitation", "hearing_abnormal"]
MISSINGNESS_CONTINUOUS = ["weight", "length", "head.circumference", "gestational_age_days", "gravidity", "parity", "age_mean", "n_cries_eligible"]
MISSINGNESS_CATEGORICAL = ["sex", "maternity", "delivery.method", "recorder", "resuscitation", "hearing_abnormal", "growth.delay"]
LITTLE_VARIABLES = ["weight", "length", "head.circumference", "gestational_age_days", "gravidity", "parity", "age_mean",
	"male", "site_b", "resuscitation", "hearing_abnormal", "assisted", "c_section"]
# Binary labels whose case count decides whether they can be analysed.
LABELS = ["male", "site_b", "assisted", "c_section", "resuscitation", "sga", "hearing_abnormal", "preterm",
	"growth.delay", "asphyxial.encephalopathy"]
ABNORMAL_HEARING = ["one_ear", "doubtful_both", "ent_referral"]
# Pairs related by construction, not by a missingness mechanism: a variable against its own recoding, and
# "lost at least one cry to incomplete features" against the number of cries (more cries, more chances).
MECHANICAL_PAIRS = {("hearing_result", "hearing_abnormal"), ("maternity", "site_b"), ("acoustic", "n_cries_eligible")}


# ---------- cries ----------

def eligible_cries(cries, features, log):
	def record(step, keep, rule):
		kept = cries[keep]
		log.append((step, len(kept), kept["baby"].nunique(), rule))
		return kept

	log.append(("cleaned cries (cleanmetadata.py)", len(cries), cries["baby"].nunique(), ""))
	cries = record("all acoustic features present", cries[features].notna().all(axis=1),
		"incomplete cries dropped; missingness test in uniform_missingness.csv (variable 'acoustic')")
	cries = record("inside the logged session", ~cries["outside_session"], "a cry outside its session may belong to another baby")
	cries = record("age known", cries["age_days"].notna(), "baby 210: timestamps offset by an unknown amount")
	return cries


def reliability_table(icc, counts, babies):
	rows = []
	for k in range(1, MAX_K + 1):
		reliability = k * icc / (1 + (k - 1) * icc)
		kept = counts.index[counts >= k]
		rows.append((k, reliability.median(), reliability.quantile(0.25), reliability.quantile(0.75), reliability.min(),
			len(kept), int(babies.loc[kept, "growth.delay"].sum())))
	return pd.DataFrame(rows, columns=["k", "median_reliability", "q25_reliability", "q75_reliability", "min_reliability",
		"babies_with_k", "growth_delay_cases_with_k"])


def keep_babies(cries, counts, log):
	"""All eligible cries of every baby with at least MIN_CRIES of them."""
	kept = counts.index[counts >= MIN_CRIES]
	sample = cries[cries["baby"].isin(kept)].sort_values(["baby", "start.window"]).reset_index(drop=True)
	log.append((f"at least {MIN_CRIES} eligible cries (all kept)", len(sample), sample["baby"].nunique(), "Spearman-Brown: see uniform_reliability.csv"))
	return sample


def auxiliary_components(sample, features):
	"""Principal components of the baby means, used only as auxiliary predictors for imputation."""
	means = sample.groupby("baby")[features].mean()
	scores = PCA(n_components=AUX_COMPONENTS, random_state=SEED).fit_transform(StandardScaler().fit_transform(means))
	return means, pd.DataFrame(scores, index=means.index, columns=[f"aux_PC{i + 1}" for i in range(AUX_COMPONENTS)])


# ---------- babies ----------

def baby_frame(babies, sample):
	frame = babies.copy()
	frame["male"] = (frame["sex"] == "M").astype(float)
	frame["site_b"] = (frame["maternity"] == "B").astype(float).where(frame["maternity"].notna())
	frame["assisted"] = (frame["delivery.method"] == "Assisted").astype(float)
	frame["c_section"] = (frame["delivery.method"] == "C-section").astype(float)
	frame["hearing_abnormal"] = frame["hearing_result"].isin(ABNORMAL_HEARING).astype(float).where(frame["hearing_result"].notna())
	frame["age_mean"] = sample.groupby("baby")["age_days"].mean()
	return frame


def compare_missing(indicator, values, categorical):
	"""p-value for 'missingness of one variable is unrelated to this variable'."""
	present = values.notna()
	indicator, values = indicator[present], values[present]
	if indicator.sum() == 0 or indicator.all():
		return np.nan, ""
	if not categorical:
		return stats.mannwhitneyu(values[indicator], values[~indicator]).pvalue, "Mann-Whitney"
	table = pd.crosstab(indicator, values)
	if table.shape[1] < 2:
		return np.nan, ""
	if table.shape == (2, 2):
		return stats.fisher_exact(table)[1], "Fisher exact"
	method = stats.MonteCarloMethod(n_resamples=MONTE_CARLO_RESAMPLES, rng=SEED)
	return stats.chi2_contingency(table, correction=False, method=method).pvalue, "Chi-squared (Monte Carlo)"


def missingness_tests(frame, eligible_all, features, kept):
	"""Is a value's missingness related to any other variable? FDR across all tests."""
	rows = []
	targets = {column: frame[column].isna() for column in CONTINUOUS_IMPUTED + ["maternity", "resuscitation", "hearing_result"]}
	targets = {column: missing for column, missing in targets.items() if missing.any()}
	incomplete = eligible_all[features].isna().any(axis=1).groupby(eligible_all["baby"]).mean().reindex(kept)
	targets["acoustic"] = incomplete > 0  # the baby lost at least one cry to incomplete features
	for target, missing in targets.items():
		for variable in MISSINGNESS_CONTINUOUS + MISSINGNESS_CATEGORICAL:
			if variable == target or (target, variable) in MECHANICAL_PAIRS:
				continue
			p_value, test = compare_missing(missing, frame[variable], variable in MISSINGNESS_CATEGORICAL)
			if test:
				rows.append((target, int(missing.sum()), variable, test, p_value))
	result = pd.DataFrame(rows, columns=["variable", "n_missing", "compared_with", "test", "p"])
	result["p_fdr"] = multipletests(result["p"], method="fdr_bh")[1]
	return result.sort_values("p")


def em_normal(X, iterations=2000, tolerance=1e-9):
	"""Maximum-likelihood mean and covariance of a multivariate normal with missing values (EM)."""
	n, p = X.shape
	observed = ~np.isnan(X)
	mu = np.nanmean(X, axis=0)
	sigma = np.diag(np.nanvar(X, axis=0))
	keys =["".join(row) for row in observed.astype(int).astype(str)]
	groups = pd.Series(range(n)).groupby(keys).apply(list)
	for _ in range(iterations):
		filled = np.where(observed, X, 0.0)
		correction = np.zeros((p, p))
		for rows in groups:
			o = observed[rows[0]]
			m = ~o
			if not m.any():
				continue
			coefficient = sigma[np.ix_(m, o)] @ np.linalg.inv(sigma[np.ix_(o, o)])
			filled[np.ix_(rows, m)] = mu[m] + (X[np.ix_(rows, o)] - mu[o]) @ coefficient.T
			correction[np.ix_(m, m)] += len(rows) * (sigma[np.ix_(m, m)] - coefficient @ sigma[np.ix_(o, m)])
		new_mu = filled.mean(axis=0)
		centred = filled - new_mu
		new_sigma = (centred.T @ centred + correction) / n
		change = max(np.abs(new_mu - mu).max(), np.abs(new_sigma - sigma).max())
		mu, sigma = new_mu, new_sigma
		if change < tolerance:
			break
	return mu, sigma, groups, observed


def little_mcar(frame):
	"""Little's (1988) chi-squared test that the data are missing completely at random."""
	X = frame[LITTLE_VARIABLES].to_numpy(dtype=float)
	scale = np.nanstd(X, axis=0)
	X = (X - np.nanmean(X, axis=0)) / scale
	mu, sigma, groups, observed = em_normal(X)
	statistic, df = 0.0, 0
	for rows in groups:
		o = observed[rows[0]]
		difference = np.nanmean(X[np.ix_(rows, o)], axis=0) - mu[o]
		statistic += len(rows) * difference @ np.linalg.inv(sigma[np.ix_(o, o)]) @ difference
		df += o.sum()
	df -= X.shape[1]
	return {"test": "Little's MCAR", "variables": len(LITTLE_VARIABLES), "patterns": len(groups), "chi2": statistic,
		"df": df, "p": stats.chi2.sf(statistic, df)}


def impute_continuous(frame, auxiliary, acoustic_means):
	"""Chained equations, IMPUTATIONS posterior draws; returns the averaged values and the FMI report."""
	data = frame[LITTLE_VARIABLES].join(auxiliary)
	draws = []
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", ConvergenceWarning)
		for m in range(IMPUTATIONS):
			imputer = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=30, random_state=SEED + m)
			draws.append(pd.DataFrame(imputer.fit_transform(data), index=data.index, columns=data.columns))
	filled = frame.copy()
	report = []
	for column in CONTINUOUS_IMPUTED:
		missing = frame[column].isna()
		if not missing.any():
			continue
		values = np.mean([draw.loc[missing, column] for draw in draws], axis=0)
		filled.loc[missing, column] = np.round(values) if column in INTEGER else values
		filled[f"{column}_imputed"] = missing

		partners = acoustic_means.join(frame[[c for c in MISSINGNESS_CONTINUOUS if c in frame and c != column]])
		z = np.array([np.arctanh(partners.corrwith(draw[column], method="spearman").clip(-0.999999, 0.999999)) for draw in draws])
		between = z.var(axis=0, ddof=1)
		within = SPEARMAN_VARIANCE / (len(frame) - 3)
		fmi = (1 + 1 / IMPUTATIONS) * between / (within + (1 + 1 / IMPUTATIONS) * between)
		pooled = np.tanh(z.mean(axis=0))
		complete_case = partners.corrwith(frame[column], method="spearman").to_numpy()
		report.append({"variable": column, "n_missing": int(missing.sum()), "method": f"chained equations, {IMPUTATIONS} draws averaged",
			"fmi_median": np.median(fmi), "fmi_max": fmi.max(), "max_abs_rho_change_vs_complete_case": np.nanmax(np.abs(pooled - complete_case)),
			"correlations_checked": len(fmi)})
	return filled, report


def nearest_session_site(babies_all, targets):
	"""Site of the baby recorded closest in time on the same recorder (all cleaned babies with a known site)."""
	pool = babies_all[babies_all["maternity"].notna()]
	start = pd.to_datetime(babies_all["datetime.start.recording"], format="mixed")
	predictions = {}
	for baby in targets:
		same = pool[(pool["recorder"] == babies_all.loc[baby, "recorder"]) & (pool.index != baby)]
		gap = (start[same.index] - start[baby]).abs()
		predictions[baby] = float(same.loc[gap.idxmin(), "maternity"] == "B")
	return pd.Series(predictions)


def impute_categorical(frame, auxiliary, babies_all):
	predictors = frame[["weight"] + CONTINUOUS_IMPUTED + ["male", "assisted", "c_section", "age_mean"]].join(
		pd.get_dummies(frame["recorder"], prefix="recorder", dtype=float)).join(auxiliary)
	filled = frame.copy()
	report = []
	for column in CATEGORICAL_IMPUTED:
		missing = frame[column].isna()
		if not missing.any():
			continue
		known = ~missing
		y = frame.loc[known, column].astype(int)
		majority = int(y.mode()[0])
		baseline = (y == majority).mean()
		candidates = {}
		model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
		folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
		candidates["logistic regression"] = pd.Series(cross_val_predict(model, predictors[known], y, cv=folds), index=y.index)
		if column == "site_b":
			candidates["nearest session on same recorder"] = nearest_session_site(babies_all, y.index)
		row = {"variable": column, "n_missing": int(missing.sum()), "majority_class": majority, "majority_accuracy": baseline}
		best, best_accuracy, best_p = "majority class", baseline, np.nan
		for name, predicted in candidates.items():
			correct = int((predicted.reindex(y.index) == y).sum())
			accuracy = correct / len(y)
			p_value = stats.binomtest(correct, len(y), baseline, alternative="greater").pvalue
			row[f"{name}_accuracy"], row[f"{name}_p_vs_majority"] = accuracy, p_value
			if p_value < ALPHA and accuracy > best_accuracy:
				best, best_accuracy, best_p = name, accuracy, p_value
		if best == "logistic regression":
			values = model.fit(predictors[known], y).predict(predictors[missing])
		elif best == "nearest session on same recorder":
			values = nearest_session_site(babies_all, frame.index[missing]).to_numpy()
		else:
			values = majority
		filled.loc[missing, column] = values
		filled[f"{column}_imputed"] = missing
		row.update({"method": best, "chosen_accuracy": best_accuracy, "chosen_p_vs_majority": best_p,
			"imputed_values": ", ".join(f"{b}:{int(v)}" for b, v in filled.loc[missing, column].items())})
		report.append(row)

	filled["maternity"] = np.where(filled["site_b"] == 1, "B", "A")
	hearing_missing = frame["hearing_result"].isna()
	filled.loc[hearing_missing, "hearing_result"] = np.where(filled.loc[hearing_missing, "hearing_abnormal"] == 1, "abnormal_imputed", "normal")
	if "site_b_imputed" in filled:
		filled["maternity_imputed"] = filled.pop("site_b_imputed")
	if "hearing_abnormal_imputed" in filled:
		filled["hearing_imputed"] = filled.pop("hearing_abnormal_imputed")
	return filled, report


# ---------- labels ----------

def quadratic_design(gestational_age_days):
	ga = np.asarray(gestational_age_days, dtype=float) - 280
	return np.column_stack([np.ones(len(ga)), ga, ga ** 2])


def size_for_gestational_age(babies_all, frame):
	"""Weight-for-GA z-score per sex, fitted on all cleaned babies.

	Mean: log weight on GA and GA squared. Spread: the absolute residual on the same terms, times sqrt(pi/2)
	(for a normal residual E|e| = sd sqrt(2/pi)), so the z-score stays valid where the spread changes with
	GA. Breusch-Pagan is reported before and after this correction.
	"""
	reference = babies_all.dropna(subset=["weight", "gestational_age_days", "sex"])
	z = pd.Series(np.nan, index=frame.index)
	reference_z = pd.Series(np.nan, index=reference.index)
	cutoffs, diagnostics = {}, []
	for sex, group in reference.groupby("sex"):
		design = quadratic_design(group["gestational_age_days"])
		coefficient, *_ = np.linalg.lstsq(design, np.log(group["weight"]), rcond=None)
		residual = np.log(group["weight"]) - design @ coefficient
		spread, *_ = np.linalg.lstsq(design, np.abs(residual), rcond=None)
		sd_at = lambda d: np.clip(d @ spread, 1e-6, None) * np.sqrt(np.pi / 2)  # noqa: E731
		reference_z[group.index] = residual / sd_at(design)
		cutoffs[sex] = np.percentile(reference_z[group.index], SGA_PERCENTILE)
		diagnostics.append({"sex": sex, "reference_babies": len(group), "residual_sd_log_weight": residual.std(ddof=3),
			"breusch_pagan_p_constant_sd": het_breuschpagan(residual, design)[1],
			"breusch_pagan_p_modelled_sd": het_breuschpagan(reference_z[group.index], design)[1],
			"z_cutoff": cutoffs[sex], "shapiro_p_z": stats.shapiro(reference_z[group.index]).pvalue})
		members = frame.index[frame["sex"] == sex]
		member_design = quadratic_design(frame.loc[members, "gestational_age_days"])
		z[members] = (np.log(frame.loc[members, "weight"]) - member_design @ coefficient) / sd_at(member_design)
	sga = pd.Series([z[b] < cutoffs[frame.loc[b, "sex"]] for b in frame.index], index=frame.index).astype(float)

	with_cries = reference[reference["n_cries_usable"] > 0]
	label = with_cries["growth.delay"].astype(int)
	reference_sga = pd.Series([reference_z[b] < cutoffs[with_cries.loc[b, "sex"]] for b in with_cries.index], index=with_cries.index)
	table = pd.crosstab(reference_sga, label)
	validation = {
		"babies": len(with_cries), "growth_delay_cases": int(label.sum()),
		"auc_low_z_for_growth_delay": roc_auc_score(label, -reference_z[with_cries.index]),
		"mann_whitney_p": stats.mannwhitneyu(reference_z[with_cries.index][label == 1], reference_z[with_cries.index][label == 0]).pvalue,
		"growth_delay_cases_flagged_sga": int((reference_sga & (label == 1)).sum()),
		"sga_babies": int(reference_sga.sum()),
		"fisher_p_sga_vs_growth_delay": stats.fisher_exact(table)[1],
		"growth_delay_median_z": reference_z[with_cries.index][label == 1].median(),
	}
	return z, sga, pd.DataFrame(diagnostics), validation


def label_power(frame):
	analysis = TTestIndPower()
	n = len(frame)
	needed = next(m for m in range(2, n // 2) if analysis.power(EFFECT_SIZE, m, ALPHA, ratio=(n - m) / m) >= POWER)
	rows = []
	for label in LABELS:
		cases = int(frame[label].sum())
		controls = n - cases
		power = analysis.power(EFFECT_SIZE, cases, ALPHA, ratio=controls / cases) if cases else 0.0
		try:
			detectable = float(np.squeeze(analysis.solve_power(None, nobs1=cases, alpha=ALPHA, power=POWER, ratio=controls / cases)))
		except Exception:
			detectable = np.nan
		interval = stats.binomtest(cases, n).proportion_ci(method="exact")
		rows.append((label, cases, controls, cases / n * 100, interval.low * 100, interval.high * 100, power, detectable, needed, power >= POWER))
	return pd.DataFrame(rows, columns=["label", "cases", "controls", "pct", "ci_low_pct", "ci_high_pct",
		f"power_d{EFFECT_SIZE}", "detectable_d_at_80pct_power", "cases_needed", "analysable"])


# ---------- unequal cry counts ----------

CRY_COUNT_CONTINUOUS = ["weight", "length", "head.circumference", "gestational_age_days", "weight_for_ga_z", "gravidity", "parity", "age_mean"]


def cry_count_tests(frame, power):
	"""Is the number of cries related to any clinical variable? If not, unequal precision cannot bias them."""
	log_count = np.log(frame["n_cries"])
	rows = []
	for column in CRY_COUNT_CONTINUOUS:
		rho, p_value = stats.spearmanr(log_count, frame[column])
		rows.append((column, "Spearman", rho, np.nan, np.nan, p_value))
	for label in power.index[power["analysable"]]:
		group = frame[label] == 1
		u_statistic, p_value = stats.mannwhitneyu(frame.loc[group, "n_cries"], frame.loc[~group, "n_cries"])
		rows.append((label, "Mann-Whitney", 2 * u_statistic / (group.sum() * (~group).sum()) - 1,
			frame.loc[group, "n_cries"].median(), frame.loc[~group, "n_cries"].median(), p_value))
	result = pd.DataFrame(rows, columns=["variable", "test", "effect", "median_cries_group", "median_cries_other", "p"])
	result["p_fdr"] = multipletests(result["p"], method="fdr_bh")[1]
	return result.sort_values("p")


def dispersion_tests(acoustic_means, counts, icc):
	"""Brown-Forsythe test: do baby means spread more among babies with fewer cries (cry-count quartiles)?

	Spearman-Brown gives the expected size of the effect: the variance of a k-cry mean is proportional to
	1 + (1 - ICC) / (ICC k), so the ratio between the fewest and the most cries is the largest it can be.
	"""
	bins = pd.qcut(counts.reindex(acoustic_means.index), DISPERSION_BINS, labels=False)
	rows = []
	for feature in acoustic_means.columns:
		groups = [acoustic_means.loc[bins == b, feature] for b in range(DISPERSION_BINS)]
		statistic, p_value = stats.levene(*groups, center="median")
		sds = [g.std() for g in groups]
		inflation = lambda k: 1 + (1 - icc[feature]) / (icc[feature] * k)  # noqa: E731
		rows.append((feature, icc[feature], sds[0] / sds[-1], inflation(counts.min()) / inflation(counts.max()), statistic, p_value))
	result = pd.DataFrame(rows, columns=["feature", "icc", "sd_ratio_fewest_vs_most_quartile", "expected_max_variance_ratio", "brown_forsythe_W", "p"])
	result["p_fdr"] = multipletests(result["p"], method="fdr_bh")[1]
	return result.sort_values("p")


# ---------- figure ----------

def plot_reliability(reliability, n_features):
	figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.28})
	axis = axes[0]
	axis.fill_between(reliability["k"], reliability["q25_reliability"], reliability["q75_reliability"], color="#cde2fb", linewidth=0, label="middle 50% of features")
	axis.plot(reliability["k"], reliability["median_reliability"], color=SERIES, linewidth=2, label="median feature")
	axis.axhline(TARGET_RELIABILITY, color=INK_SECONDARY, linewidth=0.9)
	axis.axvline(MIN_CRIES, color=MUTED, linewidth=0.9)
	axis.text(MIN_CRIES, 0.05, f" minimum = {MIN_CRIES}", color=INK_SECONDARY, fontsize=9)
	axis.set_xlabel("Cries averaged per baby (k)")
	axis.set_ylabel("Reliability of the baby mean")
	axis.set_ylim(0, 1)
	axis.legend(frameon=False, loc="lower right", fontsize=8.5)
	axis.set_title("Spearman-Brown reliability")

	axis = axes[1]
	axis.plot(reliability["k"], reliability["babies_with_k"], color=SERIES, linewidth=2)
	row = reliability.set_index("k").loc[MIN_CRIES]
	axis.axvline(MIN_CRIES, color=MUTED, linewidth=0.9)
	axis.text(MIN_CRIES, row["babies_with_k"], f"  {int(row['babies_with_k'])} babies,\n  {int(row['growth_delay_cases_with_k'])} growth-delay cases",
		color=INK_SECONDARY, fontsize=9, va="bottom")
	axis.set_xlabel("Minimum eligible cries (k)")
	axis.set_ylabel("Babies kept")
	axis.set_title("Babies with at least k eligible cries")
	for axis in axes:
		axis.grid(True, color=GRID)
		axis.set_axisbelow(True)
	heading(figure, f"Why at least {MIN_CRIES} cries per baby",
		f"Left: reliability of a baby's mean of k cries, k ICC / (1 + (k-1) ICC), with ICC from all eligible cries "
		f"({n_features} features). {MIN_CRIES} is the smallest k reaching {TARGET_RELIABILITY}.\n"
		"Right: babies (and growth-delay cases) that have at least k eligible cries. Every eligible cry of a kept baby is used.", y=1.0)
	save(figure, "cries", "reliability_and_minimum_cries.png",
		"Spearman-Brown reliability of a baby mean vs. number of cries (median and middle 50% of features), and babies "
		"kept at each minimum. Data: reliability_by_cries_per_baby.csv.", outputs=OUTPUTS)


def plot_power(power, n):
	figure, axis = plt.subplots(figsize=(7.5, 4.2))
	analysis = TTestIndPower()
	cases = np.arange(1, 200)
	axis.plot(cases, [analysis.power(EFFECT_SIZE, m, ALPHA, ratio=(n - m) / m) for m in cases], color=SERIES, linewidth=2)
	axis.axhline(POWER, color=INK_SECONDARY, linewidth=0.9)
	for _, label in power[power["cases"] < 200].iterrows():
		color = SERIES if label["analysable"] else "#e34948"
		axis.scatter(label["cases"], label[f"power_d{EFFECT_SIZE}"], color=color, s=30, zorder=3)
		axis.annotate(f"{label['label']} ({label['cases']})", (label["cases"], label[f"power_d{EFFECT_SIZE}"]), xytext=(4, -10),
			textcoords="offset points", fontsize=8, color=INK_SECONDARY)
	axis.set_xlabel(f"Cases among {n} babies")
	axis.set_ylabel(f"Power to detect d = {EFFECT_SIZE}")
	axis.set_ylim(0, 1.02)
	axis.grid(True, color=GRID)
	axis.set_axisbelow(True)
	heading(figure, "Which binary labels have enough cases to analyse",
		f"Power of a two-sample t-test at alpha = {ALPHA} to detect d = {EFFECT_SIZE}, vs. number of cases. Line at "
		f"{POWER:.0%}. Blue: analysed; red: too few cases, not analysed. (cases) after each label.\n"
		"Labels with more than 200 cases (male, site B) have power 1.0 and are off the axis.", y=0.93)
	save(figure, "power", "label_power.png", "Power to detect a medium effect vs. number of cases, with each binary "
		"label marked. Data: label_power.csv.", outputs=OUTPUTS)


def plot_cry_count(cry_count, dispersion, n):
	figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1.1]})
	axis = axes[0]
	ordered = cry_count.sort_values("effect")
	colors = [SERIES if p < ALPHA else "#9ec5f4" for p in ordered["p_fdr"]]
	names = {"gestational_age_days": "Gestational age", "assisted": "Assisted delivery", "resuscitation": "Resuscitation",
		"age_mean": "Age at cry", "weight": "Birth weight", "length": "Birth length", "male": "Male sex",
		"head.circumference": "Head circumference", "c_section": "C-section", "weight_for_ga_z": "Weight-for-GA z",
		"site_b": "Maternity site B", "parity": "Parity", "gravidity": "Gravidity", "sga": "Small for GA (inferred)"}
	axis.barh([f"{names.get(v, v)} ({'ρ' if t == 'Spearman' else 'r_rb'})" for v, t in zip(ordered["variable"], ordered["test"])],
		ordered["effect"], color=colors, height=0.6)
	axis.axvline(0, color=INK_SECONDARY, linewidth=0.8)
	axis.set_xlabel("Association with log(cry count)")
	axis.set_title("Cry count vs. clinical variables (dark: FDR < 0.05)", fontsize=10)
	axis.grid(axis="x", color=GRID)
	axis.set_axisbelow(True)

	axis = axes[1]
	significant = dispersion["p_fdr"] < ALPHA
	axis.scatter(dispersion.loc[~significant, "icc"], dispersion.loc[~significant, "sd_ratio_fewest_vs_most_quartile"], s=14,
		color="#9ec5f4", label=f"n.s. ({(~significant).sum()})")
	axis.scatter(dispersion.loc[significant, "icc"], dispersion.loc[significant, "sd_ratio_fewest_vs_most_quartile"], s=14,
		color=SERIES, label=f"FDR < 0.05 ({significant.sum()})")
	axis.axhline(1, color=INK_SECONDARY, linewidth=0.8)
	axis.set_xlabel("ICC of the feature")
	axis.set_ylabel("SD of baby means: fewest-cry ÷ most-cry quartile")
	axis.set_title("Spread of baby means by cry count (Brown-Forsythe)", fontsize=10)
	axis.legend(frameon=False, fontsize=8.5)
	axis.grid(True, color=GRID)
	axis.set_axisbelow(True)
	heading(figure, "Babies have 15-727 cries: does unequal cry count bias anything?",
		f"n = {n} babies. Left: Spearman ρ (continuous) or rank-biserial r_rb (labels) of cry count with each variable. "
		"Right: features whose baby means spread more\nwhen babies have few cries; expected (Spearman-Brown) and "
		"concentrated in low-ICC features. Harmless when cry count is unrelated to the label groups (left).", y=1.0)
	save(figure, "cry_count", "cry_count_checks.png",
		"Left: association of log cry count with each clinical variable. Right: per feature, ratio of the spread of baby "
		"means in the fewest-cry vs. most-cry quartile, against the feature's ICC. Data: cry_count_vs_clinical.csv, "
		"baby_mean_spread_by_cry_count.csv.", outputs=OUTPUTS)


# ---------- main ----------

def main():
	data = OUTPUTS.folder("data")
	cries = pd.read_parquet(data / "cries_clean.parquet")
	babies_all = pd.read_csv(data / "babies_clean.csv", index_col="baby")
	roles = pd.read_csv(data / "column_roles.csv")
	features = roles.loc[roles["role"] == "acoustic", "column"].tolist()

	log = []
	eligible = eligible_cries(cries, features, log)
	icc = intraclass_correlation(eligible, features)
	counts = eligible.groupby("baby").size()
	reliability = reliability_table(icc, counts, babies_all)
	minimum_k = int(reliability.loc[reliability["median_reliability"] >= TARGET_RELIABILITY, "k"].min())
	assert MIN_CRIES >= minimum_k, f"MIN_CRIES = {MIN_CRIES} is below the {minimum_k} cries needed for median reliability {TARGET_RELIABILITY}"
	sample = keep_babies(eligible, counts, log)
	kept = pd.Index(sorted(sample["baby"].unique()), name="baby")

	acoustic_means, auxiliary = auxiliary_components(sample, features)
	frame = baby_frame(babies_all.loc[kept], sample)
	frame["n_cries_eligible"] = counts.reindex(kept)
	frame["n_cries"] = counts.reindex(kept)  # every eligible cry is used
	frame["min_cries"] = MIN_CRIES
	baby_reliability = pd.DataFrame({k: k * icc / (1 + (k - 1) * icc) for k in frame["n_cries"]}).T.median(axis=1)
	frame["reliability_median_feature"] = frame["n_cries"].map(baby_reliability)

	missingness = missingness_tests(frame, cries[cries["baby"].isin(kept)], features, kept)
	little = little_mcar(frame)
	frame, continuous_report = impute_continuous(frame, auxiliary, acoustic_means)
	frame, categorical_report = impute_categorical(frame, auxiliary, babies_all)

	frame["term_weeks"] = frame["gestational_age_days"] // 7
	frame["term_band"] = pd.cut(frame["term_weeks"], [0, 36, 38, 40, 41, 50], labels=["Preterm", "Early term", "Full term", "Late term", "Postterm"]).astype(object)
	frame["preterm"] = (frame["term_weeks"] < 37).astype(float)
	frame["weight_for_ga_z"], frame["sga"], sga_model, sga_validation = size_for_gestational_age(babies_all, frame)
	power = label_power(frame).set_index("label", drop=False)
	cry_count = cry_count_tests(frame, power)
	dispersion = dispersion_tests(acoustic_means, counts.reindex(kept), icc)
	power = power.reset_index(drop=True)

	clinical = ["weight", "length", "head.circumference", "gestational_age_days", "gravidity", "parity", "maternity",
		"resuscitation", "hearing_result", "sex", "delivery.method"] + LABELS
	assert not frame[clinical].isna().any().any(), "missing values remain in the uniform baby table"
	assert (sample.groupby("baby").size() == frame["n_cries"]).all() and (frame["n_cries"] >= MIN_CRIES).all()

	sample.to_parquet(OUTPUTS.path("data", "uniform_cries.parquet",
		f"THE ANALYSIS SET, cries: every eligible cry of the {len(frame)} kept babies (one row per cry). Read through "
		"eda.load()."), index=False)
	frame.to_csv(OUTPUTS.path("data", "uniform_babies.csv",
		f"THE ANALYSIS SET, babies: {len(frame)} babies, no missing clinical values (<variable>_imputed flags imputed "
		"values), derived labels (sga, weight_for_ga_z, preterm, ...), n_cries and the reliability of each baby's mean."))
	pd.DataFrame(log, columns=["step", "cries_left", "babies_left", "rule"]).to_csv(OUTPUTS.path("cries", "inclusion_steps.csv",
		"Cries and babies left after each inclusion rule, from the cleaned data to the analysis set, with the reason."), index=False)
	reliability.round(4).to_csv(OUTPUTS.path("cries", "reliability_by_cries_per_baby.csv",
		"For k = 1-60 cries per baby: Spearman-Brown reliability of a baby mean (median, quartiles and minimum over "
		"features), and babies and growth-delay cases with at least k eligible cries."), index=False)
	missingness.to_csv(OUTPUTS.path("missing", "missingness_tests.csv",
		"Is a variable's missingness related to another variable? One row per pair: missing count, test, p, FDR p "
		"across all pairs. Sorted by p."), index=False, float_format="%.6g")
	pd.DataFrame([little]).to_csv(OUTPUTS.path("missing", "little_mcar_test.csv",
		"Little's test that values are missing completely at random: chi2, df, p (p < 0.05 = not MCAR)."),
		index=False, float_format="%.6g")
	pd.concat([pd.DataFrame(continuous_report), pd.DataFrame(categorical_report)]).to_csv(OUTPUTS.path("missing", "imputation_methods_and_evidence.csv",
		"Per imputed variable: missing count and method. Continuous: FMI median/max and the largest change in any "
		"correlation vs. complete cases. Categorical: accuracy of each candidate method vs. always guessing the majority, "
		"binomial p, and the imputed values by baby."), index=False, float_format="%.6g")
	power.to_csv(OUTPUTS.path("power", "label_power.csv",
		"Per binary label: cases, controls, % with exact 95% interval, power to detect d = 0.5, smallest detectable d "
		"at 80% power, cases needed, and 'analysable'. Read by every later script."), index=False, float_format="%.6g")
	sga_model.to_csv(OUTPUTS.path("sga", "sga_reference_model.csv",
		"Per sex: reference babies, residual SD of log weight, Breusch-Pagan p with constant and modelled spread, "
		"the z cut-off at the 10th percentile, and Shapiro p of the z-scores."), index=False, float_format="%.6g")
	pd.Series(sga_validation).to_csv(OUTPUTS.path("sga", "sga_validation_vs_growth_delay.csv",
		"SGA vs. recorded growth delay over all babies with cries: AUC of low z, Mann-Whitney p, cases flagged, "
		"Fisher p, median z of growth-delay cases."), header=["value"], float_format="%.6g")
	cry_count.to_csv(OUTPUTS.path("cry_count", "cry_count_vs_clinical.csv",
		"log(cry count) vs. each clinical variable: Spearman rho (continuous) or rank-biserial (analysable labels, "
		"with median cries per group), p and FDR p."), index=False, float_format="%.6g")
	dispersion.to_csv(OUTPUTS.path("cry_count", "baby_mean_spread_by_cry_count.csv",
		f"Per acoustic feature: ICC, SD ratio of baby means in the fewest- vs. most-cry quartile, the largest variance "
		"ratio Spearman-Brown predicts, Brown-Forsythe W, p and FDR p."), index=False, float_format="%.6g")
	style()
	plot_reliability(reliability, len(features))
	plot_power(power, len(frame))
	plot_cry_count(cry_count, dispersion, len(frame))

	pd.set_option("display.width", 240, "display.max_columns", 30, "display.max_colwidth", 80)
	print(pd.DataFrame(log, columns=["step", "cries_left", "babies_left", "rule"]).drop(columns="rule").to_string(index=False))
	print(f"\nICC median {icc.median():.3f}; smallest k for median reliability {TARGET_RELIABILITY}: {minimum_k}; minimum {MIN_CRIES} gives "
		f"{reliability.set_index('k').loc[MIN_CRIES, 'median_reliability']:.3f}")
	print("Cries per baby:", frame["n_cries"].describe().round(1).to_dict())
	print("Baby reliability (median feature):", frame["reliability_median_feature"].describe().round(3).to_dict())
	print(f"\nCry count vs. clinical: {(cry_count['p_fdr'] < ALPHA).sum()} of {len(cry_count)} pass FDR {ALPHA}")
	print(cry_count.round(4).to_string(index=False))
	print(f"\nDispersion of baby means by cry-count quartile: {(dispersion['p_fdr'] < ALPHA).sum()} of {len(dispersion)} features pass FDR {ALPHA}; "
		f"median expected max variance ratio {dispersion['expected_max_variance_ratio'].median():.3f}")
	print(dispersion.head(8).round(4).to_string(index=False))
	print("\nLittle's MCAR:", {k: round(v, 4) if isinstance(v, float) else v for k, v in little.items()})
	print(f"Missingness tests: {len(missingness)}, passing FDR {ALPHA}: {(missingness['p_fdr'] < ALPHA).sum()}; smallest p:")
	print(missingness.head(6).round(4).to_string(index=False))
	print("\nImputation:")
	print(pd.concat([pd.DataFrame(continuous_report), pd.DataFrame(categorical_report)]).round(4).to_string(index=False))
	print("\nSGA model:\n", sga_model.round(4).to_string(index=False))
	print("SGA validation:", {k: round(v, 4) if isinstance(v, float) else v for k, v in sga_validation.items()})
	print("\nLabel power:\n", power.round(3).to_string(index=False))
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
