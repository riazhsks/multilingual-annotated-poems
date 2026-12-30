import re
import pandas as pd

EMPTY_TOKENS = {"", "none", "na", "n/a", "null"}

ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+")
REGION_RE = re.compile(r"^(?:hungarian|german|czech|spanish)\s+")
QUALIFIER_SPLIT_RE = re.compile(
    r"\s*(?:\(|[,;—–])|\s+(?:in|with|using|featuring|composed\s+in|written\s+in|structured\s+(?:as|in)|employing)\b"
)

# Prevent overly broad predictions from matching specialized forms
GENERIC_HEADS = {"poem", "poetry", "verse", "stanza", "song", "text", "form"}
NEGATION_RE = re.compile(r"\b(?:non|not|no|anti|pseudo|quasi|mock|semi)\b")
TRAILING_GENERIC_RE = re.compile(r"\s+(?:poems?|poetry)$")


def extract_core(label: str) -> str:
    s = label.strip().lower().strip(" .!?;:")
    s = ARTICLE_RE.sub("", s)
    s = REGION_RE.sub("", s)
    s = QUALIFIER_SPLIT_RE.split(s, maxsplit=1)[0]
    s = re.sub(r"\s+", " ", s).strip()
    return TRAILING_GENERIC_RE.sub("", s).strip()

def is_modified_form(pred_core: str, truth_core: str) -> bool:
    """True if truth_core is a modified subtype of pred_core (e.g. 'narrative ballad' for 'ballad')."""
    if (
        not pred_core
        or pred_core in GENERIC_HEADS
        or len(truth_core) <= len(pred_core)
    ):
        return False
    m = re.search(rf"(?<![\w-]){re.escape(pred_core)}s?$", truth_core)
    if not m:
        return False
    prefix = truth_core[: m.start()].strip()
    return bool(prefix) and not NEGATION_RE.search(prefix)


def evaluate_prediction(row, col_name):
    raw_pred = row[col_name].strip()
    raw_truth = row["Manual"].strip()

    if raw_pred.lower() in EMPTY_TOKENS:
        return None
    if not raw_truth:
        return raw_pred

    truth_vals = {v.strip().lower() for v in raw_truth.split("/") if v.strip()}
    pred_parts = [p.strip() for p in raw_pred.split("/") if p.strip()]

    # Exact label match
    if any(p.lower() in truth_vals for p in pred_parts):
        return "+"

    #  Head/core match (runs extract_core on both sides, so "narrative ballad (in quatrains)"
    #  becomes "narrative ballad" and "ballad, narrative" becomes "ballad")
    truth_cores = {c for v in truth_vals if (c := extract_core(v))}
    pred_cores = [c for p in pred_parts if (c := extract_core(p))]
    if any(pc in truth_cores for pc in pred_cores):
        return "+"  # or return f"~:{raw_pred}" if you want to eyeball these separately

    #  Modified-form match on Manual (e.g., pred "ballad" vs Manual "narrative ballad")
    if any(is_modified_form(pc, tc) for pc in pred_cores for tc in truth_cores):
        return "+"
    if any(is_modified_form(tc, pc) for pc in pred_cores for tc in truth_cores):
        return "+"
    return "-"


data = pd.read_csv("all_predictions.csv", dtype=str, keep_default_na=False)
exclude_corpora = ["Czech", "Spanish", "English"]
data = data[~data["Corpus"].isin(exclude_corpora)].copy()

exclude_cols = {"Poem ID", "Corpus", "Manual", "Ground Truth"}
prediction_cols = [c for c in data.columns if c not in exclude_cols]

for col in prediction_cols:
    data[col] = data.apply(lambda row: evaluate_prediction(row, col), axis=1)

data.to_csv("all_predictions_evaluated.csv", index=False)