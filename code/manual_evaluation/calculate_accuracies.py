import pandas as pd

INPUT_CSV = "all_predictions_evaluated.csv"
EXCLUDE_COLS = {"Poem ID", "Corpus", "Manual", "Ground Truth"}

df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
df["Corpus"] = df["Corpus"].str.strip()

corpora = list(dict.fromkeys(df["Corpus"]))  # preserves order (German, Hungarian, ...)
models = [c for c in df.columns if c not in EXCLUDE_COLS]


def compute_metrics(series: pd.Series) -> dict:
    s = series.str.strip()
    n = len(s)
    pos = int((s == "+").sum())
    neg = int((s == "-").sum())
    pred = pos + neg
    return {
        "n": n,
        "pos": pos,
        "pred": pred,
        "acc": pos / n if n else float("nan"),
        "prec": pos / pred if pred else float("nan"),
        "cov": pred / n if n else float("nan"),
    }


def fmt(val: float, bold: bool = False) -> str:
    if pd.isna(val):
        return "--"
    txt = f"{val:.2f}"
    return f"\\textbf{{{txt}}}" if bold else txt


def tex_escape(name: str) -> str:
    return name.replace("_", r"\_").replace("%", r"\%")


stats = {
    m: {c: compute_metrics(df.loc[df["Corpus"] == c, m]) for c in corpora}
    for m in models
}

best_acc = {c: max(stats[m][c]["acc"] for m in models) for c in corpora}

col_spec = "l " + " ".join(["ccc"] * len(corpora))
header_top = " & ".join(
    rf"\multicolumn{{3}}{{c}}{{\textbf{{{c} ($n={stats[models[0]][c]['n']}$)}}}}"
    for c in corpora
)
cmidrules = " ".join(
    rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(corpora))
)
header_sub = " & ".join(["Acc & Prec & Cov"] * len(corpora))

lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\small",
    r"\setlength{\tabcolsep}{4pt}",
    rf"\begin{{tabular}}{{{col_spec}}}",
    r"\toprule",
    f"& {header_top} \\\\",
    cmidrules,
    rf"\textbf{{Model}} & {header_sub} \\",
    r"\midrule",
]

for m in models:
    cells = [tex_escape(m)]
    for c in corpora:
        st = stats[m][c]
        cells.append(fmt(st["acc"], abs(st["acc"] - best_acc[c]) < 1e-9))
        cells.append(fmt(st["prec"]))
        cells.append(fmt(st["cov"]))
    lines.append(" & ".join(cells) + r" \\")

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\caption{Accuracy (Acc = $n_{+}/N$), precision on predicted items (Prec = $n_{+}/(n_{+}+n_{-})$), and coverage (Cov = $(n_{+}+n_{-})/N$) on the manually annotated samples. Empty cells are counted as incorrect in Acc and excluded from Prec.}",
    r"\label{tab:manual-eval}",
    r"\end{table*}",
]

latex_table = "\n".join(lines)
print(latex_table)