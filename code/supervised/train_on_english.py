import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from scipy.sparse import hstack, csr_matrix

from common_supervised import load_jsonl_processed, prepare_feature_subsets, save_best_model_and_stats


def add_structural_summary_features(n_df, c_df):
    """Derives dense structural ratios from stanza_scheme and rhyme_scheme so variable-length poems share signal."""
    n_df = n_df.copy()

    if "stanza_scheme" in c_df.columns:
        stanza_lists = (
            c_df["stanza_scheme"]
            .fillna("")
            .astype(str)
            .apply(lambda s: [int(x) for x in s.split() if x.isdigit()])
        )
        n_df["num_stanzas"] = stanza_lists.apply(len)
        n_df["mean_stanza_len"] = stanza_lists.apply(lambda x: float(np.mean(x)) if x else 0.0)
        n_df["std_stanza_len"] = stanza_lists.apply(lambda x: float(np.std(x)) if x else 0.0)

    if "rhyme_scheme" in c_df.columns:
        rhyme_lists = (
            c_df["rhyme_scheme"]
            .fillna("")
            .astype(str)
            .apply(lambda s: s.split())
        )
        n_df["unique_rhymes"] = rhyme_lists.apply(lambda x: len(set(x)))
        n_df["rhyme_ratio"] = rhyme_lists.apply(lambda x: len(set(x)) / len(x) if x else 1.0)
        n_df["is_unrhymed"] = rhyme_lists.apply(lambda x: 1.0 if x and len(set(x)) == len(x) else 0.0)

    return n_df


def load_data(data_file):
    df = load_jsonl_processed(data_file, exclusion_file=None)
    main_df = df.reset_index(drop=True)

    t_df, n_df, c_df, labels = prepare_feature_subsets(main_df)
    n_df = add_structural_summary_features(n_df, c_df)
    return t_df, n_df, c_df, labels


def build_vectorizer(col_name):
    """Uses word n-grams for poem body (genre/diction) and char n-grams for short metadata fields."""
    if col_name == "normalized_text":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=5000,
            min_df=2,
            sublinear_tf=True,
        )
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=1500,
        min_df=2,
        sublinear_tf=True,
    )


def run_ablation_experiments(text_df, numeric_df, categorical_df,
                             labels, train_idx, test_idx, model_type):
    y_train, y_test = labels.iloc[train_idx], labels.iloc[test_idx]
    unique_forms = set(labels.unique())
    test_counts = y_test.value_counts()
    eval_forms_sup3 = [f for f, cnt in test_counts.items() if cnt >= 3]

    if text_df is not None:
        all_features = {
            "text": text_df.columns.tolist(),
            "numeric": numeric_df.columns.tolist(),
            "categorical": categorical_df.columns.tolist(),
        }
        experiments = [("FULL_MODEL", all_features)]
        for col in all_features["text"]:
            subset = {k: v[:] for k, v in all_features.items()}
            subset["text"].remove(col)
            experiments.append((f"ABLATE_{col}", subset))
        experiments.append(("TEXT_ONLY", {"text": all_features["text"], "numeric": [], "categorical": []}))
        experiments.append(("WITHOUT_TEXT", {"text": [], "numeric": all_features["numeric"], "categorical": all_features["categorical"]}))
        experiments.append(("WITHOUT_NUMERIC", {"text": all_features["text"], "numeric": [], "categorical": all_features["categorical"]}))
        experiments.append(("WITHOUT_CATEGORICAL", {"text": all_features["text"], "numeric": all_features["numeric"], "categorical": []}))
    else:
        all_features = {
            "text": [],
            "numeric": numeric_df.columns.tolist(),
            "categorical": categorical_df.columns.tolist(),
        }
        experiments = [("FULL_MODEL", all_features)]

    for col in all_features["numeric"]:
        subset = {k: v[:] for k, v in all_features.items()}
        subset["numeric"].remove(col)
        experiments.append((f"ABLATE_{col}", subset))

    for col in all_features["categorical"]:
        subset = {k: v[:] for k, v in all_features.items()}
        subset["categorical"].remove(col)
        experiments.append((f"ABLATE_{col}", subset))

    experiments.append(("NUMERIC_ONLY", {"text": [], "numeric": all_features["numeric"], "categorical": []}))
    experiments.append(("CATEGORICAL_ONLY", {"text": [], "numeric": [], "categorical": all_features["categorical"]}))

    results_list = []
    per_form_results = []
    best_f1 = -1.0
    best_bundle = None

    for name, feat_set in experiments:
        X_tr_parts, X_te_parts = [], []
        bundle = {
            "name": name,
            "feature_config": feat_set,
            "tfidf": {},
            "scaler": None,
            "onehot": None,
            "model_type": model_type,
        }

        if text_df is not None and feat_set["text"]:
            for col in feat_set["text"]:
                tfidf = build_vectorizer(col)
                X_tr_parts.append(tfidf.fit_transform(text_df.iloc[train_idx][col].fillna("").astype(str)))
                X_te_parts.append(tfidf.transform(text_df.iloc[test_idx][col].fillna("").astype(str)))
                bundle["tfidf"][col] = tfidf

        if feat_set["numeric"]:
            scaler = StandardScaler(with_mean=False)
            X_tr_parts.append(csr_matrix(scaler.fit_transform(numeric_df.iloc[train_idx][feat_set["numeric"]])))
            X_te_parts.append(csr_matrix(scaler.transform(numeric_df.iloc[test_idx][feat_set["numeric"]])))
            bundle["scaler"] = scaler

        if feat_set["categorical"]:
            ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=True)
            X_tr_parts.append(ohe.fit_transform(categorical_df.iloc[train_idx][feat_set["categorical"]]))
            X_te_parts.append(ohe.transform(categorical_df.iloc[test_idx][feat_set["categorical"]]))
            bundle["onehot"] = ohe

        if not X_tr_parts:
            continue

        X_train = hstack(X_tr_parts)
        X_test = hstack(X_te_parts)

        # Stronger regularization prevents sparse sequence OHE from drowning out text features
        if model_type == "lr":
            model = LogisticRegression(max_iter=5000, solver="lbfgs", class_weight="balanced", C=1.0)
        else:
            model = LinearSVC(class_weight="balanced", C=0.5, max_iter=10000)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro_sup3 = f1_score(y_test, y_pred, labels=eval_forms_sup3, average="macro", zero_division=0)
        f1_micro = f1_score(y_test, y_pred, average="micro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        results_list.append({
            "Experiment": name,
            "Accuracy": acc,
            "Macro_F1": f1_macro,
            "Macro_F1_Sup3": f1_macro_sup3,
            "Micro_F1": f1_micro,
            "Weighted_F1": f1_weighted,
        })

        for form_name, metrics in report_dict.items():
            if form_name in unique_forms:
                per_form_results.append({
                    "Experiment": name,
                    "Form": form_name,
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1-Score": metrics["f1-score"],
                    "Support": metrics["support"],
                })

        if f1_macro > best_f1:
            best_f1 = f1_macro
            bundle["model"] = model
            bundle["report"] = report_dict
            best_bundle = bundle

    return pd.DataFrame(results_list), best_bundle, per_form_results


if __name__ == "__main__":
    TRAIN_PATH = "../data_processing/data_splits/english_splits/train.jsonl"
    TEST_PATH = "../data_processing/data_splits/english_splits/test.jsonl"

    print("Loading data")
    tr_t_df, tr_n_df, tr_c_df, tr_labels = load_data(TRAIN_PATH)
    te_t_df, te_n_df, te_c_df, te_labels = load_data(TEST_PATH)

    t_df = pd.concat([tr_t_df, te_t_df], ignore_index=True) if tr_t_df is not None else None
    n_df = pd.concat([tr_n_df, te_n_df], ignore_index=True)
    c_df = pd.concat([tr_c_df, te_c_df], ignore_index=True)
    labels = pd.concat([tr_labels, te_labels], ignore_index=True)

    train_idx = np.arange(len(tr_labels))
    test_idx = np.arange(len(tr_labels), len(tr_labels) + len(te_labels))

    for downsmpl in [True, False]:
        curr_train_idx = train_idx.copy()
        if downsmpl:
            tr_lbls = labels.iloc[curr_train_idx]
            sonnet_idx = tr_lbls[tr_lbls == "sonnet"].index.values
            other_idx = tr_lbls[tr_lbls != "sonnet"].index.values
            np.random.seed(42)
            sampled_sonnets = np.random.choice(sonnet_idx, len(sonnet_idx) // 2, replace=False)
            curr_train_idx = np.concatenate([sampled_sonnets, other_idx])

        for delex in [True, False]:
            for m_type in ["lr", "svc"]:
                mode_dir = "delexicalized" if delex else "full"
                print(f"Running experiments ({m_type}, {mode_dir}, downsampled={downsmpl})")
                res_df, best_bundle, pf_results = run_ablation_experiments(
                    None if delex else t_df, n_df, c_df, labels, curr_train_idx, test_idx, m_type
                )

                sfx = "downsampled" if downsmpl else "standard"
                print("Saving results")
                save_best_model_and_stats(f"english_models_best/{m_type}/{mode_dir}", sfx, res_df, pf_results, best_bundle)