import gc
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap

from scipy.cluster.hierarchy import linkage
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, Birch
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, normalize
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
    accuracy_score,
    f1_score,
)
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")
sys.setrecursionlimit(20000)

base_dir = "../data_processing/data_splits"
SPLIT_DIRS = {
    "German": f"{base_dir}/german_splits",
    "Spanish": f"{base_dir}/spanish_splits",
    "English": f"{base_dir}/english_splits",
    "Czech": f"{base_dir}/czech_splits",
    "Hungarian": f"{base_dir}/hungarian_splits",
}

NUMERIC_COLS = ["line_count", "total_syllables", "average_syllable_count"]
CATEGORICAL_COLS = [
    "stanza_scheme",
    "rhyme_scheme_per_stanza",
    "rhyme_scheme",
    "metrical_foot",
    "metrical_foot_count",
]
DERIVED_COLS = [
    "num_stanzas",
    "mean_stanza_len",
    "std_stanza_len",
    "unique_rhymes",
    "rhyme_ratio",
    "is_unrhymed",
]
REFINED_DERIVED_COLS = [
    "num_stanzas",
    "mean_stanza_len",
    "std_stanza_len",
    "log1p_line_count",
    "average_syllable_count",
    "local_rhyme_ratio",
    "effective_rhyme_ratio",
    "local_is_unrhymed",
]

ABLATIONS = [
    (
        "Full_Feature_Set",
        NUMERIC_COLS + DERIVED_COLS,
        CATEGORICAL_COLS,
    ),
    (
        "Numeric_And_Derived",
        NUMERIC_COLS + DERIVED_COLS,
        [],
    ),
    (
        "No_Meter",
        NUMERIC_COLS + DERIVED_COLS,
        ["stanza_scheme", "rhyme_scheme_per_stanza", "rhyme_scheme"],
    ),
    (
        "Numeric_And_Categorical",
        NUMERIC_COLS,
        CATEGORICAL_COLS,
    ),
    (
        "Derived",
        DERIVED_COLS,
        [],
    ),
    (
        "Stanza_And_Rhyme",
        ["line_count", "num_stanzas", "mean_stanza_len", "std_stanza_len", "unique_rhymes", "rhyme_ratio", "is_unrhymed"],
        ["stanza_scheme", "rhyme_scheme_per_stanza", "rhyme_scheme"],
    ),
    (
        "Refined_Derived",
        REFINED_DERIVED_COLS,
        [],
    ),
]

OUT_ROOT = "ablation_experiments"
MAX_SAMPLE_N = None
BIRCH_CAP = 10000
UMAP_PLOT_CAP = 8000

try:
    import torch
    from sentence_transformers import SentenceTransformer

    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _ST_MODEL = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=_DEVICE)
except Exception:
    _ST_MODEL = None

def _local_rhyme_stats(tokens, window = 4):
    """Computes rhyme density within a local line window (+/- window) to avoid accidental collisions in long blank verse."""
    n = len(tokens)
    if n <= 1:
        return 1.0, 0.0, 1.0

    matched = np.zeros(n, dtype=bool)
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        for j in range(lo, hi):
            if i != j and tokens[i] == tokens[j]:
                matched[i] = True
                break

    unmatched_frac = float(1.0 - np.mean(matched))
    is_unrhymed = 1.0 if not np.any(matched) else 0.0
    effective_ratio = 0.0 if is_unrhymed == 1.0 else unmatched_frac
    return unmatched_frac, effective_ratio, is_unrhymed


def add_structural_summary_features(n_df, c_df):
    """Derives both baseline summary features and scale-aware local rhyme features."""
    n_df = n_df.copy()

    if "line_count" in n_df.columns:
        n_df["log1p_line_count"] = np.log1p(np.maximum(0.0, n_df["line_count"].values))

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

        local_stats = rhyme_lists.apply(lambda x: _local_rhyme_stats(x, window=4))
        n_df["local_rhyme_ratio"] = [t[0] for t in local_stats]
        n_df["effective_rhyme_ratio"] = [t[1] for t in local_stats]
        n_df["local_is_unrhymed"] = [t[2] for t in local_stats]

    return n_df


def prepare_base_dataframes(df):
    """Builds the full numeric (raw + derived) and categorical feature tables."""
    avail_num = [c for c in NUMERIC_COLS if c in df.columns]
    avail_cat = [c for c in CATEGORICAL_COLS if c in df.columns]

    n_df = df[avail_num].fillna(0).astype(float).copy()
    c_df = df[avail_cat].fillna("").astype(str).copy()
    n_df = add_structural_summary_features(n_df, c_df)
    return n_df, c_df


def fit_transform_train_test(n_train, c_train, num_subset, cat_subset, n_test = None, c_test = None):
    """Fits scaler/encoder strictly on train and L2-normalizes both train and test splits."""
    use_num = [c for c in num_subset if c in n_train.columns]
    use_cat = [c for c in cat_subset if c in c_train.columns]

    transformers = []
    if use_num:
        transformers.append(("num", MinMaxScaler(), use_num))
    if use_cat:
        min_freq = max(2, len(n_train) // 3000)
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=min_freq),
                use_cat,
            )
        )

    if not transformers:
        X_te = np.empty((len(n_test), 0), dtype=np.float32) if n_test is not None else None
        return np.empty((len(n_train), 0), dtype=np.float32), X_te

    ct = ColumnTransformer(transformers=transformers)
    train_combined = pd.concat([n_train[use_num], c_train[use_cat]], axis=1)
    X_train_full = ct.fit_transform(train_combined)

    col_std = np.std(X_train_full, axis=0)
    keep_cols = col_std > 0 if np.any(col_std > 0) else np.ones(X_train_full.shape[1], dtype=bool)
    X_train = normalize(X_train_full[:, keep_cols], norm="l2").astype(np.float32)

    X_test = None
    if n_test is not None and c_test is not None:
        n_te_aligned = n_test.reindex(columns=use_num, fill_value=0.0)
        c_te_aligned = c_test.reindex(columns=use_cat, fill_value="")
        te_combined = pd.concat([n_te_aligned, c_te_aligned], axis=1)
        X_test = normalize(ct.transform(te_combined)[:, keep_cols], norm="l2").astype(np.float32)

    return X_train, X_test


def get_semantic_embeddings(texts):
    clean_texts = texts.fillna("").astype(str).str.strip().tolist()

    if _ST_MODEL is not None:
        emb = _ST_MODEL.encode(
            clean_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True
        )
        return np.asarray(emb, dtype=np.float32)

    n_docs = len(clean_texts)
    vec = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2 if n_docs >= 20 else 1,
        max_df=0.90,
        sublinear_tf=True,
    )
    tfidf = vec.fit_transform(clean_texts)
    n_comp = min(25, tfidf.shape[1] - 1, n_docs - 1)
    if n_comp < 2:
        arr = tfidf.toarray()
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 1e-12).astype(np.float32)
    svd = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(tfidf)
    norms = np.linalg.norm(svd, axis=1, keepdims=True)
    return np.divide(svd, norms, out=np.zeros_like(svd), where=norms > 1e-12).astype(np.float32)


def cluster_stage2_noise(noise_emb):
    if noise_emb is None:
        return np.empty(0, dtype=int)

    n_noise = len(noise_emb)
    labels = np.full(n_noise, -1, dtype=int)
    if n_noise < 10:
        return labels

    valid_mask = np.linalg.norm(noise_emb, axis=1) > 1e-12
    n_valid = int(np.sum(valid_mask))
    if n_valid < 10:
        return labels

    emb_valid = noise_emb[valid_mask]
    if n_valid > 15000:
        sub_idx = np.random.RandomState(42).choice(n_valid, size=15000, replace=False)
        sub_lbls = HDBSCAN(
            min_cluster_size=25, min_samples=10, metric="euclidean", cluster_selection_method="eom", n_jobs=-1
        ).fit_predict(emb_valid[sub_idx])
        valid_cids = sorted(set(sub_lbls) - {-1})
        if len(valid_cids) >= 2:
            cents = normalize(np.vstack([emb_valid[sub_idx][sub_lbls == c].mean(axis=0) for c in valid_cids]), norm="l2")
            sims = cosine_similarity(emb_valid, cents)
            best_i = np.argmax(sims, axis=1)
            best_s = sims[np.arange(n_valid), best_i]
            sem_labels = np.where(best_s >= 0.70, np.array(valid_cids)[best_i], -1)
        else:
            sem_labels = np.full(n_valid, -1, dtype=int)
    else:
        mcs = min(100, max(5, min(15, n_valid // 12)))
        sem_labels = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=max(3, mcs // 2),
            metric="euclidean",
            cluster_selection_method="eom",
            n_jobs=-1,
        ).fit_predict(emb_valid)

    if len(set(sem_labels) - {-1}) < 2 and n_valid >= 12:
        k_fallback = min(5, max(2, n_valid // 25))
        if n_valid > BIRCH_CAP:
            birch = Birch(threshold=0.25, n_clusters=None)
            micro = birch.fit_predict(emb_valid)
            centers = normalize(birch.subcluster_centers_, norm="l2")
            agg = AgglomerativeClustering(n_clusters=min(k_fallback, len(centers)), metric="euclidean", linkage="average")
            sem_labels = agg.fit_predict(centers)[micro]
        else:
            agg = AgglomerativeClustering(n_clusters=k_fallback, metric="euclidean", linkage="average")
            sem_labels = agg.fit_predict(emb_valid)

    labels[valid_mask] = sem_labels
    return labels


def cluster_purity(y_true, y_pred):
    df_tmp = pd.DataFrame({"t": y_true, "p": y_pred})
    df_tmp = df_tmp[df_tmp["p"] != -1]
    if df_tmp.empty:
        return 0.0
    return float(df_tmp.groupby("p")["t"].apply(lambda s: s.value_counts().iloc[0]).sum() / len(df_tmp))


def bcubed_scores(y_true, y_pred):
    """Computes BCubed Precision, Recall, and F1 over clustered items."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0

    ct = pd.crosstab(pd.Series(y_pred, name="c"), pd.Series(y_true, name="t"))
    cluster_sizes = ct.sum(axis=1).values[:, None]
    class_sizes = ct.sum(axis=0).values[None, :]
    counts = ct.values

    prec = float(np.sum((counts ** 2) / cluster_sizes) / n)
    rec = float(np.sum((counts ** 2) / class_sizes) / n)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_train_metrics(X_mat, y_true, labels):
    mask = labels != -1
    coverage = float(np.mean(mask))
    n_clusters = len(set(labels) - {-1})

    if np.sum(mask) < 5 or n_clusters < 2:
        return {
            "k": n_clusters,
            "Train_Cov_Pct": round(coverage * 100, 1),
            "Train_Sil": None,
            "Train_Purity": None,
            "Train_ARI": None,
            "Train_NMI": None,
            "Train_V_Measure": None,
            "Train_BCubed_F1": None,
        }

    valid_sil_mask = mask & (np.linalg.norm(X_mat, axis=1) > 1e-12)
    n_sil = int(np.sum(valid_sil_mask))
    sil = (
        float(
            silhouette_score(
                X_mat[valid_sil_mask],
                labels[valid_sil_mask],
                metric="cosine",
                sample_size=min(10000, n_sil),
                random_state=42,
            )
        )
        if n_sil >= 5 and len(set(labels[valid_sil_mask])) >= 2
        else None
    )
    has_gt = y_true is not None and len(np.unique(y_true[mask])) > 1
    b_f1 = bcubed_scores(y_true[mask], labels[mask])[2] if has_gt else None

    return {
        "k": n_clusters,
        "Train_Cov_Pct": round(coverage * 100, 1),
        "Train_Sil": round(sil, 4) if sil is not None else None,
        "Train_Purity": round(cluster_purity(y_true[mask], labels[mask]), 4) if has_gt else None,
        "Train_ARI": round(adjusted_rand_score(y_true[mask], labels[mask]), 4) if has_gt else None,
        "Train_NMI": round(normalized_mutual_info_score(y_true[mask], labels[mask]), 4) if has_gt else None,
        "Train_V_Measure": round(v_measure_score(y_true[mask], labels[mask]), 4) if has_gt else None,
        "Train_BCubed_F1": round(b_f1, 4) if b_f1 is not None else None,
    }


def evaluate_test_split(X_train, train_labels, y_train, X_test, y_test):
    """Assigns test poems to nearest train cluster centroids via cosine similarity and evaluates clustering + mapped form F1."""
    if X_test is None or y_test is None or len(X_test) == 0:
        return {}, None

    valid_cids = sorted(set(train_labels) - {-1})
    if len(valid_cids) < 2:
        return {}, None

    centroids = []
    cid_to_form = {}
    for cid in valid_cids:
        idx = train_labels == cid
        vec = X_train[idx].mean(axis=0)
        norm = np.linalg.norm(vec)
        centroids.append(vec / (norm + 1e-12))
        if y_train is not None:
            vals, counts = np.unique(y_train[idx], return_counts=True)
            cid_to_form[cid] = vals[np.argmax(counts)]

    centroids_mat = np.vstack(centroids)
    test_norms = np.linalg.norm(X_test, axis=1)
    valid_test = test_norms > 1e-12

    pred_clusters = np.full(len(X_test), -1, dtype=int)
    if np.any(valid_test):
        sims = cosine_similarity(X_test[valid_test], centroids_mat)
        best_idx = np.argmax(sims, axis=1)
        pred_clusters[valid_test] = np.array([valid_cids[i] for i in best_idx])

    cov_mask = pred_clusters != -1
    if np.sum(cov_mask) < 5 or len(np.unique(y_test[cov_mask])) <= 1:
        return {}, pred_clusters

    out = {
        "Test_Purity": round(cluster_purity(y_test[cov_mask], pred_clusters[cov_mask]), 4),
        "Test_ARI": round(adjusted_rand_score(y_test[cov_mask], pred_clusters[cov_mask]), 4),
        "Test_NMI": round(normalized_mutual_info_score(y_test[cov_mask], pred_clusters[cov_mask]), 4),
        "Test_BCubed_F1": round(bcubed_scores(y_test[cov_mask], pred_clusters[cov_mask])[2], 4),
    }

    if y_train is not None:
        pred_forms = np.array([cid_to_form.get(c, "unknown") for c in pred_clusters])
        out["Test_Mapped_Acc"] = round(float(accuracy_score(y_test, pred_forms)), 4)
        out["Test_Mapped_MacroF1"] = round(float(f1_score(y_test, pred_forms, average="macro", zero_division=0)), 4)
        out["Test_Mapped_WeightedF1"] = round(float(f1_score(y_test, pred_forms, average="weighted", zero_division=0)), 4)

    return out, pred_clusters


def save_detailed_summary(df_sub, n_df, labels, stage_tags, out_csv):
    merged = pd.concat([df_sub.reset_index(drop=True), n_df.reset_index(drop=True)], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()].copy()
    merged["cluster"] = labels
    merged["stage_source"] = stage_tags

    analyze_cols = (
        ["form"]
        + NUMERIC_COLS
        + DERIVED_COLS
        + ["local_rhyme_ratio", "effective_rhyme_ratio"]
        + CATEGORICAL_COLS
    )

    rows = []
    for cid in sorted(np.unique(labels)):
        cdf = merged[merged["cluster"] == cid]
        row = {
            "cluster_id": cid,
            "stage_source": cdf["stage_source"].iloc[0],
            "poem_count": len(cdf),
        }
        for col in analyze_cols:
            if col not in cdf.columns:
                continue
            vc = cdf[col].fillna("NA").astype(str).value_counts(normalize=True).head(3)
            vals = [f"{k} ({v:.1%})" for k, v in vc.items()] + ["-"] * 3
            row[f"{col}_top1"], row[f"{col}_top2"], row[f"{col}_top3"] = vals[:3]
        rows.append(row)

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def save_umap_plot(emb_2d, labels, title, out_pdf):
    if not out_pdf.lower().endswith(".pdf"):
        out_pdf = os.path.splitext(out_pdf)[0] + ".pdf"

    plt.figure(figsize=(11, 7))
    unique_lbls = sorted(np.unique(labels))
    non_noise = [l for l in unique_lbls if l != -1]
    pal = sns.color_palette("tab20" if len(non_noise) <= 20 else "husl", len(non_noise))
    cmap = {l: pal[i] for i, l in enumerate(non_noise)}
    if -1 in unique_lbls:
        cmap[-1] = (0.78, 0.78, 0.78)

    sns.scatterplot(
        x=emb_2d[:, 0],
        y=emb_2d[:, 1],
        hue=labels,
        palette=cmap,
        s=40,
        alpha=0.7,
        legend="full" if len(unique_lbls) <= 25 else False,
    )
    plt.title(title)
    if len(unique_lbls) <= 25:
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Cluster")
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()


def save_umap_side_by_side(emb_2d, pred_labels, gold_labels, title, out_pdf):
    """2-panel UMAP: Left = predicted clusters, Right = top gold poetic forms."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # Left: Predicted clusters
    u_pred = sorted(np.unique(pred_labels))
    nn_pred = [l for l in u_pred if l != -1]
    pal_p = sns.color_palette("tab20" if len(nn_pred) <= 20 else "husl", max(1, len(nn_pred)))
    cmap_p = {l: pal_p[i] for i, l in enumerate(nn_pred)}
    if -1 in u_pred:
        cmap_p[-1] = (0.78, 0.78, 0.78)
    sns.scatterplot(
        x=emb_2d[:, 0], y=emb_2d[:, 1], hue=pred_labels, palette=cmap_p,
        s=18, alpha=0.7, linewidth=0, ax=axes[0], legend=len(u_pred) <= 20
    )
    axes[0].set_title("Predicted Clusters")
    if len(u_pred) <= 20:
        axes[0].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, title="Cluster")

    # Right: Gold poetic forms (keep top 12 forms, group rest into 'other')
    gold_s = pd.Series(gold_labels).astype(str)
    top_forms = set(gold_s.value_counts().head(12).index)
    gold_grouped = gold_s.where(gold_s.isin(top_forms), "other").values
    u_gold = sorted(np.unique(gold_grouped))
    pal_g = sns.color_palette("tab20", len(u_gold))
    cmap_g = {f: (0.75, 0.75, 0.75) if f == "other" else pal_g[i] for i, f in enumerate(u_gold)}
    sns.scatterplot(
        x=emb_2d[:, 0], y=emb_2d[:, 1], hue=gold_grouped, palette=cmap_g,
        s=18, alpha=0.7, linewidth=0, ax=axes[1], legend="full"
    )
    axes[1].set_title("Gold Poetic Forms (Top 12)")
    axes[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, title="Form")

    for ax in axes:
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()


def save_confusion_heatmap(y_true, pred_clusters, title, out_pdf, max_forms = 12, max_clusters = 15):
    """Row-normalized heatmap: Gold poetic forms (rows) vs. largest predicted clusters (cols)."""
    ct = pd.crosstab(pd.Series(y_true, name="Gold Form"), pd.Series(pred_clusters, name="Cluster"))
    top_rows = ct.sum(axis=1).sort_values(ascending=False).head(max_forms).index
    top_cols = ct.sum(axis=0).sort_values(ascending=False).head(max_clusters).index
    ct_sub = ct.loc[top_rows, top_cols]
    ct_norm = ct_sub.div(ct_sub.sum(axis=1).replace(0, 1), axis=0)

    plt.figure(figsize=(max(8, len(top_cols) * 0.65), max(5, len(top_rows) * 0.45)))
    sns.heatmap(
        ct_norm, annot=True, fmt=".2f", cmap="Blues",
        cbar_kws={"label": "Row Proportion"}, linewidths=0.4
    )
    plt.title(title)
    plt.xlabel("Predicted Cluster ID")
    plt.ylabel("Gold Poetic Form")
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()


def save_silhouette_vs_k_plot(df_all, out_pdf):
    """Scatter plot of log(k) vs. Train Silhouette across all 6 corpora."""
    sub = df_all.dropna(subset=["k", "Train_Sil"]).copy()
    sub = sub[sub["k"] >= 2]
    if sub.empty:
        return

    sub["Algo_Group"] = sub["Algo"].apply(
        lambda a: "HDB-S1" if a == "HDBSCAN_Stage1_Only"
        else ("HDB-S1+2" if a == "HDBSCAN_Stage1+2_Semantic" else "Agglo")
    )

    plt.figure(figsize=(9, 5.5))
    sns.scatterplot(
        data=sub, x="k", y="Train_Sil", hue="Exp", style="Algo_Group",
        s=75, alpha=0.85, palette="tab10"
    )
    plt.xscale("log")
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.xlabel("Number of Clusters $k$ (log scale)")
    plt.ylabel("Train Cosine Silhouette Score")
    plt.title("Silhouette Score vs. Cluster Granularity Across All Corpora")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()


def save_stage1_vs_stage2_dumbbell(df_all, out_pdf, target_exp = "Stanza_And_Rhyme"):
    """Paired dumbbell plot comparing HDB-S1 vs. HDB-S1+2 on Coverage (%) and Silhouette."""
    sub = df_all[
        (df_all["Exp"] == target_exp) &
        (df_all["Algo"].isin(["HDBSCAN_Stage1_Only", "HDBSCAN_Stage1+2_Semantic"]))
    ].copy()
    if sub.empty:
        return

    langs = sorted(sub["Lang"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.5, len(langs) * 0.65)), sharey=True)

    for ax, col, xlabel in [
        (axes[0], "Train_Cov_Pct", "Coverage (%)"),
        (axes[1], "Train_Sil", "Train Cosine Silhouette"),
    ]:
        for i, lang in enumerate(langs):
            r1 = sub[(sub["Lang"] == lang) & (sub["Algo"] == "HDBSCAN_Stage1_Only")]
            r2 = sub[(sub["Lang"] == lang) & (sub["Algo"] == "HDBSCAN_Stage1+2_Semantic")]
            if r1.empty or r2.empty:
                continue
            v1, v2 = r1[col].iloc[0], r2[col].iloc[0]
            if pd.isna(v1) or pd.isna(v2):
                continue
            ax.plot([v1, v2], [i, i], color="#888888", linewidth=1.8, zorder=1)
            ax.scatter(v1, i, color="#1f77b4", s=75, label="HDB-S1" if i == 0 else "", zorder=2)
            ax.scatter(v2, i, color="#d62728", s=75, label="HDB-S1+2" if i == 0 else "", zorder=2)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    axes[0].set_yticks(range(len(langs)))
    axes[0].set_yticklabels(langs)
    axes[0].set_title("Coverage Gain")
    axes[1].set_title("Silhouette Drop")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(f"Stage-1 vs. Stage-1+2 Trade-off ({target_exp})", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()

def _load_split(jsonl_path, max_n= None):
    if not os.path.exists(jsonl_path):
        return None
    try:
        df_s = pd.read_json(jsonl_path, lines=True)
        if len(df_s) < 5:
            return None
        if max_n is not None and len(df_s) > max_n:
            df_s = df_s.sample(n=max_n, random_state=42).reset_index(drop=True)
        return df_s
    except Exception:
        return None


os.makedirs(OUT_ROOT, exist_ok=True)
all_ablation_records = []

for lang, split_dir in SPLIT_DIRS.items():
    df_train = _load_split(f"{split_dir}/train.jsonl", max_n=MAX_SAMPLE_N)

    if df_train is None or len(df_train) < 10:
        print(f"Skipping {lang}: train split missing or too small.", flush=True)
        continue

    df_test = _load_split(f"{split_dir}/test.jsonl", max_n=None)

    lang_dir = f"{OUT_ROOT}/{lang}"
    os.makedirs(lang_dir, exist_ok=True)

    n_train, c_train = prepare_base_dataframes(df_train)
    has_gt_train = "form" in df_train.columns and df_train["form"].dropna().nunique() > 1
    y_train = df_train["form"].fillna("unknown").astype(str).str.strip().str.lower().values if has_gt_train else None

    if df_test is not None:
        n_test, c_test = prepare_base_dataframes(df_test)
        has_gt_test = "form" in df_test.columns and df_test["form"].dropna().nunique() > 1
        y_test = df_test["form"].fillna("unknown").astype(str).str.strip().str.lower().values if has_gt_test else None
    else:
        n_test = c_test = y_test = None
        has_gt_test = False

    has_norm = "normalized_text" in df_train.columns and df_train["normalized_text"].fillna("").str.len().sum() > 0
    text_col = "normalized_text" if has_norm else "text"
    if text_col in df_train.columns:
        cached_sem_emb = get_semantic_embeddings(df_train[text_col])
    else:
        cached_sem_emb = None

    rng = np.random.RandomState(42)
    umap_idx = rng.choice(len(df_train), size=min(UMAP_PLOT_CAP, len(df_train)), replace=False)

    lang_records = []

    for exp_name, num_subset, cat_subset in ABLATIONS:
        X_train, X_test = fit_transform_train_test(n_train, c_train, num_subset, cat_subset, n_test, c_test)
        if X_train.shape[1] < 2:
            continue

        n_te_str = len(df_test) if df_test is not None else 0
        print(f"[{lang}] Running {exp_name} (n_train={len(df_train)}, n_test={n_te_str}, dims={X_train.shape[1]})...", flush=True)
        exp_dir = f"{lang_dir}/{exp_name}"
        os.makedirs(exp_dir, exist_ok=True)

        emb_2d = umap.UMAP(
            n_neighbors=min(30, len(umap_idx) - 1),
            min_dist=0.1,
            metric="euclidean",
            low_memory=True,
            random_state=42,
        ).fit_transform(X_train[umap_idx])

        def _record_and_save(algo_name: str, train_labels: np.ndarray, stage_tags: np.ndarray, file_stem: str):
            m_train = compute_train_metrics(X_train, y_train, train_labels)
            if m_train["k"] < 2 or m_train["k"] >= len(df_train):
                return

            m_test, test_pred_clusters = evaluate_test_split(X_train, train_labels, y_train, X_test, y_test)
            lang_records.append({"Lang": lang, "Exp": exp_name, "Algo": algo_name, **m_train, **m_test})

            save_detailed_summary(df_train, n_train, train_labels, stage_tags, f"{exp_dir}/{file_stem}_train_analysis.csv")
            if df_test is not None and test_pred_clusters is not None:
                test_tags = np.where(test_pred_clusters == -1, "Test_Zero_Norm", "Test_Centroid_Assigned")
                save_detailed_summary(df_test, n_test, test_pred_clusters, test_tags, f"{exp_dir}/{file_stem}_test_analysis.csv")

            test_ari_tag = f", Test ARI={m_test['Test_ARI']}" if "Test_ARI" in m_test else ""
            save_umap_plot(
                emb_2d,
                train_labels[umap_idx],
                f"{lang} - {exp_name} - {algo_name} (k={m_train['k']}, Train ARI={m_train['Train_ARI']}{test_ari_tag})",
                f"{exp_dir}/{file_stem}_umap.pdf",
            )
            if y_train is not None:
                save_umap_side_by_side(
                    emb_2d,
                    train_labels[umap_idx],
                    y_train[umap_idx],
                    f"{lang} - {exp_name} - {algo_name} (k={m_train['k']})",
                    f"{exp_dir}/{file_stem}_umap_side_by_side.pdf",
                )
                save_confusion_heatmap(
                    y_train,
                    train_labels,
                    f"{lang} - {exp_name} - {algo_name} (Gold Form vs. Cluster)",
                    f"{exp_dir}/{file_stem}_confusion_heatmap.pdf",
                )

        #  HDBSCAN + Semantic 
        mcs_s1 = min(100, max(10, int(len(df_train) * 0.006)))
        if len(X_train) > 15000 and X_train.shape[1] > 20:
            fit_idx = rng.choice(len(X_train), size=15000, replace=False)
            fit_labels = HDBSCAN(
                min_cluster_size=max(10, int(15000 * 0.006)),
                min_samples=5,
                metric="euclidean",
                cluster_selection_method="eom",
                n_jobs=-1,
            ).fit_predict(X_train[fit_idx])

            valid_cids = sorted(set(fit_labels) - {-1})
            if len(valid_cids) >= 2:
                cents = normalize(
                    np.vstack([X_train[fit_idx][fit_labels == c].mean(axis=0) for c in valid_cids]),
                    norm="l2",
                )
                sims = cosine_similarity(X_train, cents)
                best_i = np.argmax(sims, axis=1)
                best_s = sims[np.arange(len(X_train)), best_i]
                s1_hdb = np.where(best_s >= 0.85, np.array(valid_cids)[best_i], -1)
            else:
                s1_hdb = np.full(len(X_train), -1, dtype=int)
        else:
            s1_hdb = HDBSCAN(
                min_cluster_size=mcs_s1,
                min_samples=max(5, mcs_s1 // 3),
                metric="euclidean",
                cluster_selection_method="eom",
                n_jobs=-1,
            ).fit_predict(X_train)

        tags_s1 = np.where(s1_hdb == -1, "Stage1_Noise", "Stage1_Structural")
        _record_and_save("HDBSCAN_Stage1_Only", s1_hdb, tags_s1, "HDBSCAN_Stage1")

        noise_mask = s1_hdb == -1
        if np.any(noise_mask) and cached_sem_emb is not None:
            s2_sublabels = cluster_stage2_noise(cached_sem_emb[noise_mask])
            combined_labels = s1_hdb.copy()
            stage_tags = np.where(s1_hdb == -1, "Stage2_Residual_Noise", "Stage1_Structural")
            max_s1_id = int(s1_hdb.max()) if np.any(s1_hdb >= 0) else -1
            for idx, sub_lbl in zip(np.where(noise_mask)[0], s2_sublabels):
                if sub_lbl != -1:
                    combined_labels[idx] = max_s1_id + 1 + int(sub_lbl)
                    stage_tags[idx] = "Stage2_Semantic_Topic"

            _record_and_save("HDBSCAN_Stage1+2_Semantic", combined_labels, stage_tags, "HDBSCAN_TwoStage")

        # Agglomerative clustering 
        valid_cos = np.linalg.norm(X_train, axis=1) > 1e-12
        if np.sum(valid_cos) >= 5:
            X_valid = X_train[valid_cos]
            if len(X_valid) > BIRCH_CAP:
                birch = Birch(threshold=0.15, n_clusters=None)
                micro_labels = birch.fit_predict(X_valid)
                X_linkage = normalize(birch.subcluster_centers_, norm="l2").astype(np.float32)
            else:
                micro_labels = np.arange(len(X_valid))
                X_linkage = X_valid

            Z = linkage(X_linkage, method="average", metric="euclidean")
            max_dist = float(Z[-1, 2])
            for cut_ratio in [0.20, 0.30, 0.45, 0.60]:
                d_cut = round(max_dist * cut_ratio, 4)
                agg = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=d_cut,
                    metric="euclidean",
                    linkage="average",
                    compute_full_tree=True,
                )
                macro_labels = agg.fit_predict(X_linkage)
                agg_labels = np.full(len(df_train), -1, dtype=int)
                agg_labels[valid_cos] = macro_labels[micro_labels]

                algo_name = f"Agglo_Avg_Cos_cut{cut_ratio}"
                tags_agg = np.where(agg_labels == -1, "Zero_Norm_Noise", "Stage1_Structural")
                _record_and_save(algo_name, agg_labels, tags_agg, algo_name)

        del X_train, X_test, emb_2d
        gc.collect()

    if lang_records:
        lang_df = pd.DataFrame(lang_records)
        if has_gt_test and "Test_ARI" in lang_df.columns:
            sort_col = "Test_ARI"
        elif has_gt_train and "Train_ARI" in lang_df.columns:
            sort_col = "Train_ARI"
        else:
            sort_col = "Train_Sil"
        lang_df = lang_df.sort_values(by=sort_col, ascending=False)
        lang_df.to_csv(f"{lang_dir}/{lang}_ablation_report.csv", index=False)
        all_ablation_records.extend(lang_records)
        print(f"=== Top 5 Ablations for {lang} (sorted by {sort_col}) ===", flush=True)
        print(lang_df.head(5).to_string(index=False), flush=True)
        print(flush=True)

    del df_train, df_test, n_train, c_train, cached_sem_emb
    gc.collect()

if all_ablation_records:
    summary_path = f"{OUT_ROOT}/all_languages_ablation_summary.csv"
    new_df = pd.DataFrame(all_ablation_records)
    if os.path.exists(summary_path):
        old_df = pd.read_csv(summary_path)
        old_df = old_df[~old_df["Lang"].isin(new_df["Lang"].unique())]
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    new_df.to_csv(summary_path, index=False)
    save_silhouette_vs_k_plot(new_df, f"{OUT_ROOT}/silhouette_vs_k_all_corpora.pdf")
    save_stage1_vs_stage2_dumbbell(
        new_df, f"{OUT_ROOT}/stage1_vs_stage2_dumbbell.pdf", target_exp="Stanza_And_Rhyme"
    )