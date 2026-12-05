"""Clean BabyCryData/metadata.csv into a cry-level table and a baby-level table.

Outputs (Preprocessing/output/; each folder has a README.md describing its files):
	data/cries_clean.parquet       one row per usable cry: identifiers, age_days, QC, 160 acoustic features
	                               (dead columns and exact duplicates such as entropySh_* = entropy_* are dropped)
	data/babies_clean.csv          one row per baby (all 1,025): clinical fields; join to cries on `baby`
	data/column_roles.csv          what happened to each original column
	01_cleaning/cleaning_log.csv   rows and babies removed at each step
	01_cleaning/corrections.csv    every individual value that was changed, with the reason

Clinical fields are constant within a baby, so they live only in the baby table. Analyse them with
one row per baby: counting them per cry would treat a baby's 700 cries as 700 independent patients.

Missing values in features and clinical fields are left as NaN on purpose. Impute inside the model
pipeline, fitted on training babies only. The exception is rows where feature extraction failed
outright: these have no acoustic data at all, so they are removed instead of imputed.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Feature Analysis"))
from outputs import PREPROCESSING_OUTPUTS as OUTPUTS  # noqa: E402

INPUT_FILE = ROOT / "BabyCryData" / "metadata.csv"

TERM_PATTERN = re.compile(r"^(\d{2})(?:\+(\d{1,2})D?)?$")
TERM_TYPOS = {"401": "40+1D"}  # "+" dropped; the only reading that gives a real gestational age
TERM_WEEKS_RANGE = (22, 45)    # outside this is not a plausible gestational age ("51+5D")

HEARING_LABELS = {
	"0": "normal",
	"1/2 ears": "one_ear",
	"Doubt*2": "doubtful_both",
	"ENT appointment": "ent_referral",
	# "Not present" means the parents missed the test, so it is not a result and becomes NaN.
}

# Cries of baby 624 from 2025-03-27/28 land exactly inside its logged 03-17/18 session once moved back
# 10 days, and at the logged time recorder 2 was already on baby 644. The recorder clock had been reset
# (files named 2101xx), so these timestamps were reconstructed and this batch came out 10 days late.
AGE_SHIFT_DAYS = {624: 10}
# Every cry of baby 210 sits ~7 h before its session. The source files are its own, not baby 202's (the
# session overlapping those hours), so the baby is kept, but no time offset can be confirmed.
AGE_UNRELIABLE = {210}
# Baby 925 has length 35 and head circumference 49: both fit a 3390 g 39-week newborn only if swapped.
SWAPPED_LENGTH_HEAD = {925}
RECORDER_CONFLICT_HOURS = 1

CLINICAL = [
	"sex", "recorder", "maternity", "datetime.birth", "datetime.start.recording", "datetime.end.recording",
	"term", "delivery.method", "resuscitation", "weight", "length", "head.circumference",
	"hearing.screening", "congenital.suridts", "growth.delay", "asphyxial.encephalopathy",
	"gestite.and.parite.mom", "risk",
]
QC = ["ACT", "EVN", "MFC", "HFC", "SNR"]
CRY_IDENTIFIERS = ["baby", "cry", "file.name", "recorder", "src.file", "start.src.file", "start.window", "end.window"]
DROPPED = {
	"path": "machine-specific path; file.name identifies the audio",
	"file": "constant ('sound')",
	"age": "replaced by age_days",
	"cry_recording": "used to filter out babies with no cry",
	"multiple.pregnancies": "constant (all 0)",
	"number.of.children.dad": "99.98% missing",
}


def parse_term(value):
	"""Return (weeks, days, days_known) for a term string, or (NaN, NaN, False) if it cannot be valid."""
	text = re.sub(r"\s", "", str(value))
	match = TERM_PATTERN.fullmatch(TERM_TYPOS.get(text, text))
	if not match:
		return np.nan, np.nan, False
	weeks, days = int(match.group(1)), match.group(2)
	if not TERM_WEEKS_RANGE[0] <= weeks <= TERM_WEEKS_RANGE[1] or int(days or 0) > 6:
		return np.nan, np.nan, False
	return weeks, int(days or 0), days is not None


def recorder_conflicts(babies):
	"""Babies whose logged session overlaps another baby's on the same recorder by over the threshold."""
	conflicted = set()
	for _, group in babies.groupby("recorder"):
		start = group["datetime.start.recording"].to_numpy()
		end = group["datetime.end.recording"].to_numpy()
		hours = (np.minimum.outer(end, end) - np.maximum.outer(start, start)) / np.timedelta64(1, "h")
		np.fill_diagonal(hours, 0)
		conflicted.update(group.index[(hours > RECORDER_CONFLICT_HOURS).any(axis=1)])
	return conflicted


def build_babies(raw, corrections):
	inconsistent = [c for c in CLINICAL if (raw.groupby("baby")[c].nunique(dropna=False) > 1).any()]
	assert not inconsistent, f"clinical fields vary within a baby: {inconsistent}"

	babies = raw.groupby("baby")[CLINICAL].first()
	for column in ("datetime.birth", "datetime.start.recording", "datetime.end.recording"):
		babies[column] = pd.to_datetime(babies[column], format="mixed")

	babies["maternity"] = babies["maternity"].str.strip()

	parsed = babies["term"].map(parse_term)
	babies["term_weeks"] = parsed.str[0]
	babies["term_day_of_week"] = parsed.str[1]
	babies["term_days_known"] = parsed.str[2]
	babies["gestational_age_days"] = babies["term_weeks"] * 7 + babies["term_day_of_week"]
	for baby, row in babies[babies["term"].astype(str).str.strip().isin(TERM_TYPOS)].iterrows():
		corrections.append((baby, "term", row["term"], TERM_TYPOS[row["term"].strip()], "missing '+'"))
	for baby, row in babies[babies["gestational_age_days"].isna()].iterrows():
		corrections.append((baby, "term", row["term"], "NaN", "impossible gestational age; true value unknown"))

	for baby in SWAPPED_LENGTH_HEAD:
		length, head = babies.loc[baby, ["length", "head.circumference"]]
		babies.loc[baby, ["length", "head.circumference"]] = [head, length]
		corrections.append((baby, "length", length, head, "swapped with head.circumference"))
		corrections.append((baby, "head.circumference", head, length, "swapped with length"))

	babies["hearing_result"] = babies.pop("congenital.suridts").map(HEARING_LABELS)

	counts = babies["gestite.and.parite.mom"].str.extract(r"^G(\d+)P(\d+)$").astype(float)
	babies["gravidity"], babies["parity"] = counts[0], counts[1]
	babies["parity_exceeds_gravidity"] = babies["parity"] > babies["gravidity"]

	babies["recorder_conflict"] = babies.index.isin(recorder_conflicts(babies))
	return babies


def build_cries(raw, features, babies, corrections):
	cries = raw[CRY_IDENTIFIERS + QC + features].copy()
	cries["start.window"] = pd.to_datetime(cries["start.window"], format="mixed")
	cries["end.window"] = pd.to_datetime(cries["end.window"], format="mixed")
	cries["age_days"] = pd.to_timedelta(raw["age"]).dt.total_seconds() / 86400
	cries["clock_reset"] = cries["src.file"].astype(str).str.startswith("2101")

	session_start = cries["baby"].map(babies["datetime.start.recording"])
	session_end = cries["baby"].map(babies["datetime.end.recording"])
	true_start = cries["start.window"].copy()
	cries["age_corrected"] = False
	for baby, days in AGE_SHIFT_DAYS.items():
		late = (cries["baby"] == baby) & (cries["start.window"] > session_end)
		true_start[late] -= pd.Timedelta(days=days)
		cries.loc[late, "age_days"] -= days
		cries.loc[late, "age_corrected"] = True
		assert true_start[late].between(session_start[late], session_end[late]).all()
		corrections.append((baby, "age_days", f"{late.sum()} cries", f"-{days} days", "reconstructed timestamps 10 days late"))
	for baby in AGE_UNRELIABLE:
		rows = cries["baby"] == baby
		cries.loc[rows, "age_days"] = np.nan
		corrections.append((baby, "age_days", f"{rows.sum()} cries", "NaN", "timestamps ~7 h before session; offset unconfirmed"))
	cries["outside_session"] = (true_start < session_start) | (true_start > session_end)
	return cries


def filter_cries(cries, features, log):
	def record(step, keep, note):
		removed = int((~keep).sum())
		kept = cries[keep]
		log.append((step, removed, len(kept), kept["baby"].nunique(), note))
		return kept

	log.append(("raw metadata.csv", 0, len(cries), cries["baby"].nunique(), ""))
	cries = record("no cry recorded", cries["cry"].notna(), "cry_recording = No: placeholder rows, one per baby")
	cries = record("feature extraction failed", cries[features].notna().any(axis=1),
		"all acoustic features NA; audio exists, so these can be recomputed")

	window = ["baby", "start.window", "end.window"]
	cries = record("repeated window within a baby", ~cries.duplicated(window, keep="first"),
		"same segment listed twice under two cry IDs (baby 103)")

	shared_window = ["recorder", "start.window", "end.window"]
	shared = cries.groupby(shared_window)["baby"].transform("nunique") > 1
	cries = record("same audio under two babies", ~shared,
		"babies 858 and 864; owner cannot be confirmed, so both copies are removed")
	return cries


def exact_duplicates(raw, columns):
	"""Map each column that repeats another one value for value to the column it repeats.

	Of two identical columns the shorter name is kept, so entropy_* stays and entropySh_* goes.
	"""
	duplicates = {}
	by_hash = {}
	for column in columns:
		by_hash.setdefault(pd.util.hash_pandas_object(raw[column], index=False).sum(), []).append(column)
	for group in by_hash.values():
		group = sorted(group, key=lambda name: (len(name), columns.index(name)))
		for column in group[1:]:
			if raw[column].equals(raw[group[0]]):
				duplicates[column] = group[0]
	return duplicates


def column_roles(raw, features, dead, duplicates):
	rows = []
	for column in raw.columns:
		if column in features:
			role, destination, note = "acoustic", "cries", ""
		elif column in duplicates:
			role, destination, note = "excluded", "dropped", f"exact duplicate of {duplicates[column]}"
		elif column in dead:
			role, destination = "excluded", "dropped"
			note = "100% missing" if raw[column].isna().all() else "constant (all zero)"
		elif column in DROPPED:
			role, destination, note = "excluded", "dropped", DROPPED[column]
		elif column in QC:
			role, destination, note = "quality control", "cries", "scikit-maad QC measure, not an acoustic feature"
		elif column in CRY_IDENTIFIERS:
			role, destination, note = "identifier", "cries", "not a predictor"
		elif column == "risk":
			role, destination, note = "excluded", "babies", "96% missing free text; kept for separate review"
		elif column == "hearing.screening":
			role, destination, note = "excluded", "babies", "only 'OK'; its missingness tracks abnormal hearing_result"
		elif column == "congenital.suridts":
			role, destination, note = "clinical", "babies", "renamed hearing_result; 'Not present' set to NaN"
		elif column == "term":
			role, destination, note = "clinical", "babies", "raw text kept; use gestational_age_days"
		elif column == "gestite.and.parite.mom":
			role, destination, note = "clinical", "babies", "raw text kept; use gravidity and parity"
		else:
			role, destination, note = "clinical", "babies", ""
		rows.append((column, role, destination, note))
	return pd.DataFrame(rows, columns=["column", "role", "destination", "note"])


def main():
	raw = pd.read_csv(INPUT_FILE, index_col=0, low_memory=False)
	columns = list(raw.columns)
	acoustic = columns[columns.index("duration"):columns.index("cry_recording")]
	dead = [c for c in acoustic if raw[c].nunique(dropna=True) <= 1]
	live = [c for c in acoustic if c not in dead]
	duplicates = exact_duplicates(raw, live)
	features = [c for c in live if c not in duplicates]

	corrections, log = [], []
	babies = build_babies(raw, corrections)
	cries = build_cries(raw, features, babies, corrections)
	cries = filter_cries(cries, features, log)

	babies["n_cries_raw"] = raw.groupby("baby").size()
	babies["n_cries_usable"] = cries.groupby("baby").size().reindex(babies.index, fill_value=0)

	assert not cries.duplicated(["baby", "start.window", "end.window"]).any()
	assert not cries.duplicated(["recorder", "start.window", "end.window"]).any()
	assert cries[features].notna().any(axis=1).all()

	cries.to_parquet(OUTPUTS.path("data", "cries_clean.parquet",
		"Every usable cry after cleaning (one row per cry): identifiers, age_days, QC measures, 160 acoustic features. "
		"Input to uniformdata.py."), index=False)
	babies.to_csv(OUTPUTS.path("data", "babies_clean.csv",
		"Every baby in the raw data (one row per baby): clinical fields, derived fields and flags, cry counts. Input "
		"to uniformdata.py."))
	log = pd.DataFrame(log, columns=["step", "rows_removed", "rows_left", "babies_left", "note"])
	log.to_csv(OUTPUTS.path("cleaning", "cleaning_log.csv",
		"Cry rows removed at each cleaning step, with cries and babies left and the reason."), index=False)
	corrections = pd.DataFrame(corrections, columns=["baby", "field", "raw_value", "clean_value", "reason"])
	corrections.to_csv(OUTPUTS.path("cleaning", "corrections.csv",
		"Every individual value that was changed: baby, field, raw value, cleaned value and the reason."), index=False)
	column_roles(raw, features, dead, duplicates).to_csv(OUTPUTS.path("data", "column_roles.csv",
		"Every column of the raw metadata and its role (acoustic, clinical, quality control, identifier, excluded), "
		"where it went, and why excluded columns were dropped. The 160 'acoustic' rows define the feature list."),
		index=False)

	print(log.drop(columns="note").to_string(index=False))
	print(f"\n{len(features)} acoustic features; {len(dead)} dead columns and {len(duplicates)} exact duplicates removed")
	print("Duplicates:", duplicates)
	print(f"{len(corrections)} value corrections; {int(babies['recorder_conflict'].sum())} babies with a recorder conflict")
	print(f"Wrote {OUTPUTS.root}")


if __name__ == "__main__":
	main()
