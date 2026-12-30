import pandas as pd

# Load predictions
eng = pd.read_csv("delex_eng_models_preds.csv")
czech = pd.read_csv("delex_cz_models_preds.csv")

# Outer merge keeps corpora present in either file
merged = pd.merge(czech, eng, on=["Corpus", "Poem ID"], how="outer", suffixes=("", " eng"))

# Preserve Ground Truth from whichever file had the corpus
if "Ground Truth eng" in merged.columns:
    merged["Ground Truth"] = merged["Ground Truth"].combine_first(merged["Ground Truth eng"])
    merged = merged.drop(columns=["Ground Truth eng"])

final_comparison = (
    merged.groupby(["Corpus", "Poem ID", "Ground Truth"], dropna=False)
    .first()
    .reset_index()
    .sort_values(["Corpus", "Poem ID"])
)

final_comparison.to_csv("delexicalized_preds.csv", index=False)