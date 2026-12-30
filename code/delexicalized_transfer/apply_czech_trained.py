import pandas as pd
import os
import numpy as np
from scipy.sparse import hstack, csr_matrix
from supervised.common_supervised import load_jsonl_processed, prepare_feature_subsets, load_model


def load_data(data_file):
    """Loads poem records, filters hold-out set, and prepares feature subsets."""
    df = load_jsonl_processed(data_file)
    t_df, n_df, c_df, labels = prepare_feature_subsets(df)
    return t_df, n_df, c_df, labels

def apply_model(lang_name,suffix, text_df, numeric_df, categorical_df, labels,
                model, scaler, onehot, tfidf):
    """Transforms features, applies confidence thresholding, and returns predictions + scores."""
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
    probs = model.predict_proba(X)

    class_names = np.array([str(c) for c in model.classes_])

    max_probs = probs.max(axis=1)
    raw_preds = class_names[probs.argmax(axis=1)]
    y_pred = raw_preds

    return pd.DataFrame({
        "Corpus": lang_name,
        "Poem ID": range(1, len(y_pred) + 1),
        "Ground Truth": labels.values if labels is not None else None,
        suffix: y_pred,
        f"{suffix}_prob": np.round(max_probs, 4),
    })



if __name__ == "__main__":
    DATA = [
            "data_processing/data_splits/czech_splits/holdout.jsonl",
            "data_processing/data_splits/hungarian_splits/holdout.jsonl",
            "data_processing/data_splits/german_splits/holdout.jsonl",
            "data_processing/data_splits/english_splits/holdout.jsonl",
            "data_processing/data_splits/spanish_splits/holdout.jsonl"
           ]
    
    BASE_MODEL_PATH = "supervised/czech_models_best"
    all_results = []

    for data in DATA:
        corpus = data.split("/")[-2].split("_")[0].capitalize()

        # Load data once per file
        _, n_df, c_df, labels = load_data(data)


        for sampling in ["standard", "downsampled"]:
            
            # Construct the specific config ID (Czech prefix)
            config_id = f"Cz-d-{sampling[0]}"
            
            # Map to the folder structure
            model_rel_path = f"delexicalized/best_model_{sampling}.joblib"
            full_path = os.path.join(BASE_MODEL_PATH, model_rel_path)
            
            # Load the bundle
            model, scaler, onehot, tfidf = load_model(full_path)

            current_text_df = None
            
            # Apply and save
            df_res = apply_model(corpus, config_id, current_text_df, n_df, c_df, labels, 
                                model, scaler, onehot, tfidf)
            all_results.append(df_res)

    if all_results:
        master_df = pd.concat(all_results, ignore_index=True)
        master_df = master_df.groupby(['Corpus', 'Poem ID', 'Ground Truth'], dropna=False).first().reset_index()
        master_df.to_csv("delexicalized_transfer/delex_cz_models_preds.csv", index=False)
