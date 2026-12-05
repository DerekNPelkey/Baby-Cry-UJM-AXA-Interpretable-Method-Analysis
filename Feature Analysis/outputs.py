"""Write results into one folder per subject, each with a README.md that says what every file shows.

Each stage's output directory (Preprocessing/output, Feature Analysis/output, Classifiers/output) is split into
numbered subject folders. A script asks for a file path with Outputs.path(subject, file name, description);
the description goes into that folder's README.md, merged with what other scripts wrote there. The output
directory itself gets a README.md listing its folders and explaining the column names used in the tables.
"""

import re
from pathlib import Path

ROW = re.compile(r"^\| `(?P<file>[^`]+)` \| (?P<text>.*) \|$")

# Column names used across the result tables.
GLOSSARY = {
	"p": "two-sided p-value of the test named in the row or file description",
	"p_fdr": "p-value after Benjamini-Hochberg false discovery rate correction across every test in that table; "
		"< 0.05 is the significance bar used throughout",
	"spearman_rho / rho": "Spearman rank correlation, -1 to 1; a 0/1 label is treated as two tied ranks",
	"pearson_r": "Pearson linear correlation, -1 to 1",
	"cohens_d": "difference in means (group minus rest) in pooled standard deviations; 0.2 small, 0.5 medium, 0.8 large",
	"rank_biserial": "Mann-Whitney effect size, -1 to 1: probability a group value exceeds a rest value, minus the reverse",
	"icc": "intraclass correlation ICC(1): share of a feature's variance that lies between babies rather than between "
		"one baby's cries (0 = not baby-specific, 1 = fully baby-specific)",
	"reliability": "Spearman-Brown reliability of a baby's mean of k cries: k ICC / (1 + (k - 1) ICC)",
	"babies / n": "number of babies in the calculation (one row per baby)",
	"cramers_v": "association between two categorical variables, 0 to 1",
	"epsilon squared": "Kruskal-Wallis effect size: share of rank variance explained by the groups, 0 to 1",
	"roc_auc": "area under the ROC curve; 0.5 = chance, 1 = perfect ranking of cases above controls",
	"pr_auc": "area under the precision-recall curve (average precision); chance = the share of cases",
	"*_low / *_high": "95% interval (bootstrap over babies unless stated otherwise)",
	"*_perm_p": "permutation p-value: share of shuffled-label runs scoring at least as well as the real labels",
	"*_holm": "p-value after Holm correction across the acoustic model/feature-set combinations",
	"fmi": "fraction of missing information (Rubin's rules): share of an estimate's uncertainty due to imputation",
}


PREPROCESSING_DIR = Path(__file__).resolve().parent.parent / "Preprocessing" / "output"
PREPROCESSING_FOLDERS = {
	"data": ("data", "Analysis-ready data",
		"The tables every later script reads. Generated; do not edit by hand. uniform_* files are the analysis set."),
	"cleaning": ("01_cleaning", "Cleaning the raw metadata",
		"What cleanmetadata.py removed or corrected in BabyCryData/metadata.csv, row by row and column by column."),
	"cries": ("02_cries_per_baby", "Which cries and babies are used",
		"Rules that choose the eligible cries, and the Spearman-Brown reliability evidence for the minimum of 15 cries "
		"per baby. Written by uniformdata.py."),
	"cry_count": ("03_unequal_cry_counts", "Does unequal cry count bias anything?",
		"Babies' means rest on 15-727 cries. Tests whether cry count relates to the clinical variables, and whether "
		"baby means spread more when a baby has few cries. Written by uniformdata.py."),
	"missing": ("04_missing_values", "Missing clinical values: tests and imputation",
		"Little's MCAR test, per-variable missingness tests, and how each missing value was imputed, with the evidence "
		"that imputation barely changes any result. Written by uniformdata.py."),
	"power": ("05_label_power", "Which labels have enough cases",
		"Power of each binary label to detect a medium effect (d = 0.5); labels below 80% power are not analysed. "
		"Written by uniformdata.py; read by every later script."),
	"sga": ("06_sga_inferred_label", "Small for gestational age (inferred label)",
		"The weight-for-gestational-age reference model that defines SGA, its diagnostics, and its validation "
		"against recorded growth delay. Written by uniformdata.py."),
}


def _escape(text):
	return " ".join(str(text).split()).replace("|", "/")


class Outputs:
	"""folders: {subject key: (folder name, title, one-paragraph summary)}"""

	def __init__(self, root, title, folders):
		self.root = Path(root)
		self.title = title
		self.folders = folders

	def folder(self, subject):
		folder = self.root / self.folders[subject][0]
		folder.mkdir(parents=True, exist_ok=True)
		return folder

	def path(self, subject, name, description):
		"""Path of a result file; records its description in the folder's README.md."""
		folder = self.folder(subject)
		_, title, summary = self.folders[subject]
		readme = folder / "README.md"
		entries = {}
		if readme.exists():
			for line in readme.read_text(encoding="utf-8").splitlines():
				match = ROW.match(line)
				if match:
					entries[match["file"]] = match["text"]
		entries[name] = _escape(description)
		lines = [f"# {title}", "", _escape(summary), "", "| File | What it shows |", "|---|---|"]
		lines += [f"| `{file}` | {text} |" for file, text in sorted(entries.items(), key=lambda item: (Path(item[0]).suffix != ".png", item[0]))]
		lines += ["", f"Column names are explained in [../README.md](../README.md)."]
		readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
		self.write_index()
		return folder / name

	def write_index(self):
		lines = [f"# {self.title}", "", "Results are grouped by subject; each folder's README.md describes every file in it.", "",
			"| Folder | Subject |", "|---|---|"]
		for folder, title, summary in sorted(self.folders.values()):
			if (self.root / folder).exists():
				lines.append(f"| [`{folder}/`]({folder}/README.md) | **{title}**: {_escape(summary)} |")
		lines += ["", "## Column names in the tables", "", "| Column | Meaning |", "|---|---|"]
		lines += [f"| `{name}` | {_escape(text)} |" for name, text in GLOSSARY.items()]
		self.root.mkdir(parents=True, exist_ok=True)
		(self.root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


PREPROCESSING_OUTPUTS = Outputs(PREPROCESSING_DIR, "Preprocessing results", PREPROCESSING_FOLDERS)
