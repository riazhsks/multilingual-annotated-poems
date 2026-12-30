import os
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from supervised.common_supervised import load_jsonl_processed, prepare_feature_subsets, load_model


def load_data(data_file):
    """Loads poem records, filters poems from the hold-out set, and unifies unfixed forms."""
    df = load_jsonl_processed(data_file)

    raw_labels = df["form"].copy() if "form" in df.columns else None
    if "form" in df.columns:
        df = df.drop(columns=["form"])

    t_df, n_df, c_df, prep_labels = prepare_feature_subsets(df)
    labels = prep_labels if prep_labels is not None else raw_labels
    return t_df, n_df, c_df, labels


def apply_model(lang_name, suffix, text_df, numeric_df, categorical_df, labels,
                model, scaler, onehot, tfidf):
    """Transforms features, predicts with confidence thresholding, and returns results."""
    X_parts = []

    if text_df is not None and tfidf:
        for col, vectorizer in tfidf.items():
            if col in text_df.columns:
                X_parts.append(vectorizer.transform(text_df[col]))

    if scaler:
        expected_num = scaler.feature_names_in_
        X_parts.append(csr_matrix(scaler.transform(numeric_df[expected_num])))

    if onehot:
        expected_cat = onehot.feature_names_in_
        categorical_df = categorical_df.copy()
        for col in expected_cat:
            if col not in categorical_df.columns:
                categorical_df[col] = ""
        X_parts.append(onehot.transform(categorical_df[expected_cat]))

    X = hstack(X_parts)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        probs = softmax(scores, axis=1)

    class_names = np.array([str(c) for c in model.classes_])
    max_probs = probs.max(axis=1)
    raw_preds = class_names[probs.argmax(axis=1)]

    y_pred = raw_preds
    gt_values = labels.values if hasattr(labels, "values") else labels

    return pd.DataFrame({
        "Corpus": lang_name,
        "Poem ID": range(1, len(y_pred) + 1),
        "Ground Truth": gt_values,
        suffix: y_pred,
        f"{suffix}_prob": np.round(max_probs, 4),
    })


if __name__ == "__main__":
    DATA = [
        "data_processing/data_splits/czech_splits/holdout.jsonl",
        "data_processing/data_splits/hungarian_splits/holdout.jsonl",
        "data_processing/data_splits/german_splits/holdout.jsonl",
        "data_processing/data_splits/spanish_splits/holdout.jsonl",
    ]
    BASE_MODEL_PATH = "supervised/english_models_best"
    all_results = []

    for data in DATA:
        corpus = data.split("/")[-2].split("_")[0].capitalize()

        # Load data once per file
        _, n_df, c_df, labels = load_data(data)

        for model_type in ["lr", "svc"]:
            for sampling in ["standard", "downsampled"]:
                config_id = f"Eng-{model_type.upper()}-d-{sampling[0]}"
                model_rel_path = f"{model_type}/delexicalized/best_model_{sampling}.joblib"
                full_path = os.path.join(BASE_MODEL_PATH, model_rel_path)

                model, scaler, onehot, tfidf = load_model(full_path)
                current_text_df = None

                df_res = apply_model(corpus, config_id, current_text_df, n_df, c_df, labels,
                                    model, scaler, onehot, tfidf)
                all_results.append(df_res)

    if all_results:
        master_df = pd.concat(all_results, ignore_index=True)
        master_df = ( master_df.groupby(["Corpus", "Poem ID", "Ground Truth"], dropna=False)
            .first().reset_index())
        os.makedirs("delexicalized_transfer", exist_ok=True)
        master_df.to_csv("delexicalized_transfer/delex_eng_models_preds.csv", index=False)