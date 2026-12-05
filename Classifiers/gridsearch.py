"""Nested grid search for the classifiers, run in resumable sections.

Why sections: a valid tuned analysis must repeat the grid search inside every outer training fold AND inside every
shuffled-label permutation (otherwise a tuned model is tested against untuned nulls). That is days of computing, so
the work is split into sections that can be run one at a time, stopped, and resumed.

A SECTION is one target x acoustic feature set x model (2 x 2 x 5 = 20). Each section has two kinds of work:
	repeats       20 repeats of outer stratified 5-fold CV, the same folds (seeds 502 + r) as trainclassifiers.py, so
	              tuned and fixed results are compared fold for fold. In every outer training fold: GridSearchCV with
	              inner stratified 4-fold CV picks the settings (ROC-AUC, balanced sample weights); the inner Youden
	              cutoff and calibration are then fitted for the chosen settings, exactly as in trainclassifiers.py.
	permutations  shuffled-label runs (same shuffles as trainclassifiers.py) with the WHOLE nested search redone.
Every finished repeat, and every chunk of permutations, is saved at once; finished work is skipped on the next run.
Nothing in Classifiers/output/ is read for training or overwritten.

Usage (from the repository root):
	python Classifiers/gridsearch.py --list                                  status of every section
	python Classifiers/gridsearch.py --repeats                               all repeats of all sections
	python Classifiers/gridsearch.py --repeats --section "sga/*"            only SGA (glob on target/set/model)
	python Classifiers/gridsearch.py --permutations 100 --section "sga/acoustic/*" --hours 8
	                                                                          tuned null, up to 100 per section, stop after 8 h
	python Classifiers/gridsearch.py --summarise                             combine whatever is finished
Results: Classifiers/output_gridsearch/ (sections/ holds the raw pieces).
"""

import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trainclassifiers as tc  # noqa: E402  (same data, models, folds, seeds and metrics)

OUT = HERE / "output_gridsearch"
SECTIONS = OUT / "sections"
TARGETS = ("sga", "resuscitation")
FEATURE_SETS = ("acoustic", "acoustic_pca")
REPEATS = tc.REPEATS
INNER_FOLDS = 4
# Each grid contains the fixed setting used in trainclassifiers.py, so "tuned" can always fall back to it.
# A trial run chose edge values (C 0.01, leaf 10, learning rate 0.03, depth 1), so the grids extend past them;
# summarise() reports how often each search still picks an edge value (edge_choice_share).
GRIDS = {
	"Logistic Regression": {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
	"Decision Tree": {"model__max_depth": [1, 2, 3, 5], "model__min_samples_leaf": [5, 10, 20, 40]},
	"Random Forest": {"model__min_samples_leaf": [2, 5, 10, 20, 40], "model__max_features": ["sqrt", 0.33]},
	"Extra Trees": {"model__min_samples_leaf": [2, 5, 10, 20, 40], "model__max_features": ["sqrt", 0.33]},
	"Gradient Boosting": {"model__learning_rate": [0.01, 0.03, 0.05, 0.1], "model__max_depth": [1, 2, 3], "model__n_estimators": [100, 300]},
}
# Grid edges that would mean "the best value may lie outside the grid" (depth 1 and max_features are natural limits).
EDGES = {
	"Logistic Regression": {"C": (0.001, 1.0)}, "Decision Tree": {"min_samples_leaf": (5, 40), "max_depth": (None, 5)},
	"Random Forest": {"min_samples_leaf": (2, 40)}, "Extra Trees": {"min_samples_leaf": (2, 40)},
	"Gradient Boosting": {"learning_rate": (0.01, 0.1), "max_depth": (None, 3), "n_estimators": (None, 300)},
}


def slug(model):
	return model.lower().replace(" ", "_")


def sections():
	return [(t, s, m) for t in TARGETS for s in FEATURE_SETS for m in tc.make_models()]


def folder(target, feature_set, model):
	return SECTIONS / target / feature_set / slug(model)


def load_data():
	cries, babies, features = tc.load()
	table = tc.build_table(cries, babies, features)
	assert table.index.is_unique, "expected one row per baby"
	sets = tc.feature_sets(features)
	return table, sets


def search(template, grid, X, y, seed):
	"""Inner grid search on the training babies only."""
	finder = GridSearchCV(template, grid, scoring="roc_auc", cv=StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed),
		n_jobs=1, refit=True, error_score="raise")
	# Sample-aligned fit parameters are sliced per inner fold by GridSearchCV.
	return finder.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))


def run_repeat(target, feature_set, model, X, y, babies, repeat):
	seed = tc.SEED + repeat
	template = tc.make_pipeline(feature_set, tc.make_models()[model])
	rows = []
	for fold, (train, test) in enumerate(StratifiedKFold(tc.OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y)):
		assert not set(babies[train]) & set(babies[test]), "a baby is in both train and test"
		found = search(template, GRIDS[model], X[train], y[train], seed)
		chosen = clone(found.best_estimator_)
		scores = tc.inner_scores(chosen, X[train], y[train], seed)
		threshold = tc.youden_threshold(y[train], scores)
		calibration = LogisticRegression(C=1e6, max_iter=3000).fit(tc.logit(scores), y[train])
		probability = found.best_estimator_.predict_proba(X[test])[:, 1]
		train_auc = roc_auc_score(y[train], found.best_estimator_.predict_proba(X[train])[:, 1])
		rows.append(pd.DataFrame({
			"target": target, "feature_set": feature_set, "model": model, "repeat": repeat, "fold": fold, "baby": babies[test],
			"label": y[test], "score": probability, "predicted": (probability >= threshold).astype(int),
			"risk": calibration.predict_proba(tc.logit(probability))[:, 1],
			"best_params": json.dumps({k.removeprefix("model__"): v for k, v in found.best_params_.items()}),
			"inner_auc": found.best_score_, "train_auc": train_auc,
		}))
	return pd.concat(rows, ignore_index=True)


def run_permutation(model, feature_set, X, y, index):
	"""One shuffled-label run with the whole nested search redone (same shuffle and folds as trainclassifiers.py)."""
	shuffled = np.random.default_rng(tc.SEED + 10000 + index).permutation(y)
	template = tc.make_pipeline(feature_set, tc.make_models()[model])
	scores = np.zeros(len(y))
	for train, test in StratifiedKFold(tc.OUTER_FOLDS, shuffle=True, random_state=tc.SEED + index).split(X, shuffled):
		scores[test] = search(template, GRIDS[model], X[train], shuffled[train], tc.SEED + index).predict_proba(X[test])[:, 1]
	return {"permutation": index, "roc_auc": roc_auc_score(shuffled, scores), "pr_auc": average_precision_score(shuffled, scores)}


def done_repeats(path):
	return sorted(int(p.stem.split("_")[1]) for p in path.glob("repeat_*.parquet"))


def done_permutations(path):
	files = list(path.glob("permutations_*.csv"))
	return set(pd.concat(map(pd.read_csv, files))["permutation"]) if files else set()


def chosen_sections(pattern):
	return [s for s in sections() if fnmatch.fnmatch(f"{s[0]}/{s[1]}/{slug(s[2])}", pattern)]


def out_of_time(start, hours):
	return hours is not None and time.time() - start > hours * 3600


def do_repeats(pattern, hours, start):
	table, sets = load_data()
	ids = table.index.to_numpy()
	for target, feature_set, model in chosen_sections(pattern):
		path = folder(target, feature_set, model)
		path.mkdir(parents=True, exist_ok=True)
		missing = [r for r in range(REPEATS) if r not in done_repeats(path)]
		if not missing:
			continue
		if out_of_time(start, hours):
			print("Time budget reached; rerun the same command to continue.")
			return
		y = table[target].to_numpy().astype(int)
		X = table[sets[feature_set]].to_numpy()
		began = time.time()
		print(f"{target}/{feature_set}/{model}: {len(missing)} repeats", flush=True)
		for result in Parallel(n_jobs=-1, return_as="generator")(delayed(run_repeat)(target, feature_set, model, X, y, ids, r) for r in missing):
			repeat = int(result["repeat"].iloc[0])
			result.to_parquet(path / f"repeat_{repeat:02d}.parquet", index=False)  # saved as soon as it finishes
		print(f"  done in {(time.time() - began) / 60:.1f} min", flush=True)


def do_permutations(pattern, wanted, hours, start, chunk):
	table, sets = load_data()
	for target, feature_set, model in chosen_sections(pattern):
		path = folder(target, feature_set, model)
		path.mkdir(parents=True, exist_ok=True)
		missing = [i for i in range(wanted) if i not in done_permutations(path)]
		y = table[target].to_numpy().astype(int)
		X = table[sets[feature_set]].to_numpy()
		for first in range(0, len(missing), chunk):
			if out_of_time(start, hours):
				print("Time budget reached; rerun the same command to continue.")
				return
			block = missing[first:first + chunk]
			began = time.time()
			rows = Parallel(n_jobs=-1)(delayed(run_permutation)(model, feature_set, X, y, i) for i in block)
			pd.DataFrame(rows).to_csv(path / f"permutations_{block[0]:04d}-{block[-1]:04d}.csv", index=False)
			print(f"{target}/{feature_set}/{model}: permutations {block[0]}-{block[-1]} in {(time.time() - began) / 60:.1f} min "
				f"({len(done_permutations(path))}/{wanted} done)", flush=True)


def status():
	rows = []
	for target, feature_set, model in sections():
		path = folder(target, feature_set, model)
		rows.append({"section": f"{target}/{feature_set}/{slug(model)}", "grid_points": int(np.prod([len(v) for v in GRIDS[model].values()])),
			"repeats_done": f"{len(done_repeats(path))}/{REPEATS}", "permutations_done": len(done_permutations(path))})
	return pd.DataFrame(rows)


def summarise():
	fixed = pd.read_csv(tc.OUTPUT_DIR.parent / "output" / "sga" / "metrics_per_repeat.csv").assign(target="sga")
	fixed = pd.concat([fixed, pd.read_csv(tc.OUTPUT_DIR.parent / "output" / "resuscitation" / "metrics_per_repeat.csv").assign(target="resuscitation")])
	fixed = fixed.set_index(["target", "feature_set", "model", "repeat"])["roc_auc"].sort_index()
	rng = np.random.default_rng(tc.SEED)
	results, params = [], []
	for target, feature_set, model in sections():
		path = folder(target, feature_set, model)
		repeats = done_repeats(path)
		if not repeats:
			continue
		predictions = pd.concat(pd.read_parquet(path / f"repeat_{r:02d}.parquet") for r in repeats)
		per_repeat = predictions.groupby("repeat").apply(tc.repeat_metrics, include_groups=False)
		paired = per_repeat["roc_auc"] - fixed.loc[(target, feature_set, model)].reindex(per_repeat.index)
		row = {"target": target, "feature_set": feature_set, "model": model, "repeats": len(repeats), **per_repeat.mean().to_dict(),
			"fixed_roc_auc_same_repeats": fixed.loc[(target, feature_set, model)].reindex(per_repeat.index).mean(),
			"tuned_minus_fixed_roc_auc": paired.mean(), "repeats_tuned_better": int((paired > 0).sum()),
			"mean_train_auc": predictions.drop_duplicates(["repeat", "fold"])["train_auc"].mean(),
			"mean_inner_auc": predictions.drop_duplicates(["repeat", "fold"])["inner_auc"].mean()}
		if len(repeats) == REPEATS:
			row.update(tc.bootstrap_interval(predictions, rng).to_dict())
		null = done_permutations(path)
		if null:
			null = pd.concat(map(pd.read_csv, path.glob("permutations_*.csv")))
			row.update({"permutations": len(null), "roc_auc_perm_p": (1 + (null["roc_auc"] >= row["roc_auc"]).sum()) / (len(null) + 1),
				"null_roc_auc_mean": null["roc_auc"].mean()})
		results.append(row)
		picks = predictions.drop_duplicates(["repeat", "fold"])["best_params"].map(json.loads)
		at_edge = picks.map(lambda p: any(p.get(k) in edge for k, edge in EDGES[model].items()))
		results[-1]["edge_choice_share"] = at_edge.mean()
		chosen = predictions.drop_duplicates(["repeat", "fold"])["best_params"].value_counts()
		params += [{"target": target, "feature_set": feature_set, "model": model, "best_params": p, "outer_folds": n, "share": n / chosen.sum()}
			for p, n in chosen.items()]
	results = pd.DataFrame(results)
	if "roc_auc_perm_p" in results:
		for target, group in results.groupby("target"):
			tested = group["roc_auc_perm_p"].notna()
			if tested.sum() == len(FEATURE_SETS) * len(GRIDS):  # Holm only over the full family of 10, as in trainclassifiers.py
				results.loc[group.index[tested], "roc_auc_perm_p_holm"] = multipletests(group.loc[tested, "roc_auc_perm_p"], method="holm")[1]
	OUT.mkdir(parents=True, exist_ok=True)
	results.round(4).to_csv(OUT / "tuned_vs_fixed.csv", index=False)
	pd.DataFrame(params).round(4).to_csv(OUT / "chosen_settings.csv", index=False)
	return results


def main():
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("--list", action="store_true", help="show every section and how much of it is done")
	parser.add_argument("--repeats", action="store_true", help="run the 20 repeats of nested CV for the chosen sections")
	parser.add_argument("--permutations", type=int, default=0, help="run tuned shuffled-label runs up to this many per section")
	parser.add_argument("--section", default="*", help='glob on "target/feature_set/model", e.g. "sga/*" or "*/acoustic/logistic_regression"')
	parser.add_argument("--hours", type=float, default=None, help="stop starting new work after this many hours")
	parser.add_argument("--chunk", type=int, default=12, help="permutations saved per file (default 12 = one per core)")
	parser.add_argument("--summarise", action="store_true", help="combine finished sections into output_gridsearch/*.csv")
	args = parser.parse_args()
	start = time.time()
	if args.repeats:
		do_repeats(args.section, args.hours, start)
	if args.permutations:
		do_permutations(args.section, args.permutations, args.hours, start, args.chunk)
	if args.summarise:
		pd.set_option("display.width", 220, "display.max_columns", 30)
		results = summarise()
		print(results[[c for c in ("target", "feature_set", "model", "repeats", "roc_auc", "fixed_roc_auc_same_repeats", "tuned_minus_fixed_roc_auc",
			"repeats_tuned_better", "mean_train_auc", "permutations", "roc_auc_perm_p") if c in results]].round(3).to_string(index=False))
	if args.list or not (args.repeats or args.permutations or args.summarise):
		print(status().to_string(index=False))


if __name__ == "__main__":
	main()
