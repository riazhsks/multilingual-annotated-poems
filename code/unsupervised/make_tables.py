import pandas as pd

CSV_PATH = "ablation_experiments/all_languages_ablation_summary.csv"
df = pd.read_csv(CSV_PATH)

EXP_SHORT = {
    "Full_Feature_Set": "Full",
    "Numeric_And_Derived": "Num+Der",
    "No_Meter": "NoMeter",
    "Numeric_And_Categorical": "Num+Cat",
    "Derived": "Derived",
    "Stanza_And_Rhyme": "Stz+Rhy",
    "Refined_Derived": "RefDer",
}

ALGO_SHORT = {
    "HDBSCAN_Stage1_Only": "HDB-S1",
    "HDBSCAN_Stage1+2_Semantic": "HDB-S1+2",
    "Agglo_Avg_Cos_cut0.2": "Agg-0.20",
    "Agglo_Avg_Cos_cut0.3": "Agg-0.30",
    "Agglo_Avg_Cos_cut0.45": "Agg-0.45",
    "Agglo_Avg_Cos_cut0.6": "Agg-0.60",
}



def build_transposed_labeled_latex(df_in, lang, top_n=4):
    sub = df_in[df_in["Lang"] == lang].copy()
    top_ari = sub.sort_values(by="Test_ARI", ascending=False).head(top_n)
    best_s1 = sub[sub["Algo"] == "HDBSCAN_Stage1_Only"].sort_values(by="Test_ARI", ascending=False).head(1)
    best_s2 = sub[sub["Algo"] == "HDBSCAN_Stage1+2_Semantic"].sort_values(by="Test_ARI", ascending=False).head(1)
    selected = pd.concat([top_ari, best_s1, best_s2]).drop_duplicates(subset=["Exp", "Algo"]).reset_index(drop=True)

    n_cols = len(selected)
    col_spec = "l" + "r" * n_cols

    headers = ["\\textbf{Metric}"] + [
        rf"\makecell[r]{{\textbf{{{EXP_SHORT.get(r['Exp'], r['Exp'])}}} \\ \scriptsize {ALGO_SHORT.get(r['Algo'], r['Algo'])}}}"
        for _, r in selected.iterrows()
    ]

    metrics = [
        ("Clusters ($k$)", "k", "int", False),
        ("Train Coverage", "Train_Cov_Pct", "cov_dec", False),
        ("Train Silhouette", "Train_Sil", "f3", True),
        ("Test Purity", "Test_Purity", "f3", True),
        ("Test ARI", "Test_ARI", "f3", True),
        ("Test NMI", "Test_NMI", "f3", True),
        ("Test BCubed $F_1$", "Test_BCubed_F1", "f3", True),
        ("Mapped Acc.", "Test_Mapped_Acc", "f3", True),
        ("Mapped Macro-$F_1$", "Test_Mapped_MacroF1", "f3", True),
        ("Mapped Weighted-$F_1$", "Test_Mapped_WeightedF1", "f3", True),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    for label, col, kind, bold_max in metrics:
        max_v = selected[col].max() if bold_max else None
        row_cells = [label]
        for _, r in selected.iterrows():
            v = r[col]
            if pd.isna(v):
                row_cells.append("--")
            elif kind == "int":
                row_cells.append(f"{int(v)}")
            elif kind == "cov_dec":
                row_cells.append(f"{v / 100.0:.2f}")
            else:
                s = f"{v:.2f}"
                if bold_max and max_v is not None and abs(v - max_v) < 1e-6:
                    s = rf"\textbf{{{s}}}"
                row_cells.append(s)
        lines.append(" & ".join(row_cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Transposed ablation results for \textbf{{{lang}}} (top configurations by Test ARI alongside best Stage-1 and Stage-1+2 HDBSCAN runs). Bold values indicate the best score per metric.}}",
        rf"\label{{tab:transposed_{lang.lower()}}}",
        r"\end{table}",
    ])
    return "\n".join(lines)



def build_transposed_all_langs_latex(df_in):
    langs = ["English", "Czech", "German", "Spanish", "Hungarian"]
    configs = [
        ("Stanza_And_Rhyme", "HDBSCAN_Stage1_Only", "Stz+Rhy (HDB-S1)"),
        ("Stanza_And_Rhyme", "HDBSCAN_Stage1+2_Semantic", "Stz+Rhy (HDB-S1+2)"),
        ("Stanza_And_Rhyme", "Agglo_Avg_Cos_cut0.45", "Stz+Rhy (Agg-0.45)"),
        ("Derived", "HDBSCAN_Stage1_Only", "Derived (HDB-S1)"),
        ("Derived", "Agglo_Avg_Cos_cut0.3", "Derived (Agg-0.30)"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{ll" + "r" * len(langs) + "}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Metric} & " + " & ".join(rf"\textbf{{{l}}}" for l in langs) + r" \\",
        r"\midrule",
    ]

    for idx_c, (exp, algo, title) in enumerate(configs):
        for idx_m, (m_label, m_col, kind) in enumerate([
            ("$k$", "k", "int"),
            ("Cov.", "Train_Cov_Pct", "cov_dec"),
            ("Sil.", "Train_Sil", "f3"),
        ]):
            cfg_cell = rf"\textbf{{{title}}}" if idx_m == 0 else ""
            cells = [cfg_cell, m_label]
            for lang in langs:
                match = df_in[(df_in["Lang"] == lang) & (df_in["Exp"] == exp) & (df_in["Algo"] == algo)]
                if match.empty or pd.isna(match.iloc[0][m_col]):
                    cells.append("--")
                else:
                    v = match.iloc[0][m_col]
                    if kind == "int":
                        cells.append(f"{int(v)}")
                    elif kind == "cov_dec":
                        cells.append(f"{v / 100.0:.2f}")
                    else:
                        cells.append(f"{v:.2f}")
            lines.append(" & ".join(cells) + r" \\")
        if idx_c < len(configs) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Transposed cross-lingual comparison across all six corpora (languages as columns, representative feature/algorithm configurations as rows).}",
        r"\label{tab:transposed_cross_lingual}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


print(build_transposed_labeled_latex(df, "English"))
print()
print(build_transposed_labeled_latex(df, "Czech"))
print()
print(build_transposed_all_langs_latex(df))