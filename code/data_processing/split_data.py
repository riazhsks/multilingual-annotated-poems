import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Corpora without gold poetic form labels; stratified by stanza layout instead.
UNANNOTATED_CORPORA = {"German", "Hungarian"}

def build_safe_strat_key(df, min_count=2, max_classes=None):
    """
    Normalizes a stratification column and safely groups rare categories so
    train_test_split never fails on singleton classes or when n_classes > test_size.

    Args:
        df (pd.Series): Raw column values to stratify on.
        min_count (int): Minimum required sample count per stratum.
        max_classes (int | None): Optional upper bound on distinct strata.
            When exceeded, only the top ``max_classes - 1`` classes are kept
            and the rest are grouped into ``"__OTHER__"``.

    Returns the stratification key aligned with the input dataframe.
    """
    # Treat missing values and whitespace-only strings as a single label.
    strat_series = df.fillna("UNKNOWN").astype(str).str.strip()
    strat_series = strat_series.replace("", "UNKNOWN")

    # Group infrequent classes together into "__RARE__".
    counts = strat_series.value_counts()
    rare_labels = counts[counts < min_count].index
    if len(rare_labels) > 0:
        strat_series = strat_series.where(~strat_series.isin(rare_labels), "__RARE__")

    # If "__RARE__" itself still has fewer than min_count items (e.g., only one
    # singleton existed), merge it into the largest class so every stratum has >= min_count samples
    counts = strat_series.value_counts()
    if counts.min() < min_count and len(counts) > 1:
        strat_series = strat_series.replace("__RARE__", counts.idxmax())

    # Cap total strata if an integer test_size is smaller than n_classes.
    if max_classes is not None and strat_series.nunique() > max_classes:
        top_labels = strat_series.value_counts().nlargest(max_classes - 1).index
        strat_series = strat_series.where(strat_series.isin(top_labels), "__OTHER__")

    return strat_series

def extract_stratified_holdout(df, strat_col, holdout_size=30, random_state=42):
    """
    Split off a stratified hold-out subset from the input dataframe.

    Args:
        df (pd.DataFrame): Input dataset.
        strat_col (str): Column name used to stratify the hold-out split.
        holdout_size (int): Exact number of rows to place in the hold-out set.
        random_state (int): Seed for reproducible splitting.

    Returns the holdout split and the rest of the dataset.
    """
    # Require min_count=3 so pulling 1 sample into hold-out leaves >= 2 samples
    # for the subsequent train/test split.
    strat_key = build_safe_strat_key(df[strat_col],min_count=3,max_classes=holdout_size)

    df_remaining, df_holdout = train_test_split(df,test_size=holdout_size,
                                random_state=random_state, stratify=strat_key)
    return df_remaining, df_holdout

def create_and_save_splits(corpus_name, input_path, output_dir, 
                            test_frac=0.2, holdout=30, random_state=42):
    """
    Load a JSONL corpus, create and save stratified hold-out/train/test splits.

    Args:
        corpus_name (str): Dataset name.
        input_path (str): Path to the source JSONL file.
        output_dir (str): Directory where split JSONL files will be written.
        test_frac (float): Fraction of post-hold-out data allocated to test.
        holdout (int): Number of samples reserved for the hold-out set.
        random_state (int): Seed for reproducible splitting.
    """
    df = pd.read_json(input_path, lines=True)
    is_annotated = corpus_name not in UNANNOTATED_CORPORA

    # Choose stratification column and filter invalid annotated rows.
    if is_annotated:
        strat_col = "form"

        # Drop missing or whitespace-only labels.
        df = df.dropna(subset=[strat_col]).copy()
        df = df[df[strat_col].astype(str).str.strip() != ""]

        # Drop rare classes with fewer than 2 samples so splitting can stratify.
        counts = df[strat_col].value_counts()
        df = df[df[strat_col].isin(counts[counts >= 2].index)]
    else:
        strat_col = "stanza_scheme"

    # Extract the stratified hold-out set before splitting train/test.
    df_remaining, df_holdout = extract_stratified_holdout(df, strat_col=strat_col,
                                holdout_size=holdout, random_state=random_state)

    # Split the remaining poems into train and test sets.
    if is_annotated:
        # Re-filter in case moving samples to hold-out left a singleton class.
        counts = df_remaining[strat_col].value_counts()
        df_remaining = df_remaining[df_remaining[strat_col].isin(counts[counts >= 2].index)]
        train_test_strat = df_remaining[strat_col]
    else:
        # Bucket rare stanza layouts so no unannotated poems are dropped.
        train_test_strat = build_safe_strat_key(df_remaining["stanza_scheme"], min_count=2)

    df_train, df_test = train_test_split(df_remaining,test_size=test_frac,
                                        random_state=random_state, stratify=train_test_strat)

    # Write all splits as JSONL.
    os.makedirs(output_dir, exist_ok=True)

    df_train.to_json(os.path.join(output_dir, "train.jsonl"), orient="records", lines=True, force_ascii=False)
    df_test.to_json(os.path.join(output_dir, "test.jsonl"), orient="records", lines=True, force_ascii=False)
    df_holdout.to_json(os.path.join(output_dir, "holdout.jsonl"),orient="records", lines=True, force_ascii=False)

    # Print split summary counts.
    print(f"\n--- {corpus_name} Split Complete (stratified by '{strat_col}') ---")
    print(f"Total valid samples: {len(df)}")
    print(f"Train samples:       {len(df_train)}")
    print(f"Test samples:        {len(df_test)}")
    print(f"Hold-out samples:    {len(df_holdout)}")


if __name__ == "__main__":
    # Mapping of corpus name to the tuple (input JSONL path, output splits directory).
    corpora = { "Czech": ("czech_processing/czech_poems.jsonl", "data_splits/czech_splits/"),
                "German": ("german_processing/german_poems.jsonl", "data_splits/german_splits/"),
                "Hungarian": ("hungarian_processing/hungarian_poems.jsonl", "data_splits/hungarian_splits/"),
                "Spanish": ("spanish_processing/spanish_poems.jsonl", "data_splits/spanish_splits/"),
                "English": ("english_processing/english_poems.jsonl", "data_splits/english_splits/")}

    for corpus, (input_data, splits_folder) in corpora.items():
        print(f"Splitting {corpus}")
        create_and_save_splits(corpus_name=corpus, input_path=input_data, output_dir=splits_folder)
        