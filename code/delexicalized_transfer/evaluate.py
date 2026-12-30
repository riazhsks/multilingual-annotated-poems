import json
import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("delexicalized_preds.csv")

cz_to_eng = {
    "sonet": "sonnet",
    "sonet_anglický": "sonnet",
    "gazel": "ghazal",
    "siciliána": "siciliana",
    "strofa venuše a adonise": "venus and adonis stanza",
    "madrigal": "madrigal",
    "stance": "ottava rima",
    "ritornel": "ritornello",
    "hrdinský kuplet": "couplet",
    "asklepiadská strofa 4": "asclepiad stanza",
    "rondel": "rondel",
    "elegické distichon": "elegiac couplet",
    "limerik": "limerick",
    "rondó": "rondeau",
    "spenserova strofa": "spenserian stanza",
    "alkajská strofa": "alcaic stanza",
    "sapfická strofa": "sapphic stanza",
    "burnsova strofa": "burns stanza",
}


def load_training_inventory(train_jsonl_path):
    """Extracts the normalized set of poetic forms seen in a model's training split."""
    if not os.path.exists(train_jsonl_path):
        return None
    forms = set()
    with open(train_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                form = json.loads(line).get("form")
                if form and str(form).strip().lower() not in {"", "none", "nan"}:
                    norm = str(form).strip().lower()
                    forms.add(cz_to_eng.get(norm, norm))
    return forms


cz_train_forms = load_training_inventory("../data_processing/data_splits/czech_splits/train.jsonl")
eng_train_forms = load_training_inventory("../data_processing/data_splits/english_splits/train.jsonl")

MODEL_SOURCES = {
    "Cz-d-s": "cz",
    "Cz-d-d": "cz",
    "Eng-LR-d-s": "eng",
    "Eng-LR-d-d": "eng",
    "Eng-SVC-d-s": "eng",
    "Eng-SVC-d-d": "eng",
}

if cz_train_forms is None:
    cz_cols = [m for m, s in MODEL_SOURCES.items() if s == "cz"]
    cz_train_forms = set(df[cz_cols].stack().astype(str).str.strip().str.lower().replace(cz_to_eng).unique())
if eng_train_forms is None:
    eng_cols = [m for m, s in MODEL_SOURCES.items() if s == "eng"]
    eng_train_forms = set(df[eng_cols].stack().astype(str).str.strip().str.lower().replace(cz_to_eng).unique())

target_corpora = ["English", "Spanish", "Czech"]
# Store results keyed by (corpus, model_name)
results_map = {}

for corpus in target_corpora:
    sub = df[df["Corpus"] == corpus].copy()
    y_true = sub["Ground Truth"].astype(str).str.strip().str.lower().replace(cz_to_eng)
    gt_classes = sorted(y_true.unique())

    for model_name, source in MODEL_SOURCES.items():
        valid = sub[model_name].notna() & (sub[model_name].astype(str).str.strip() != "")
        if not valid.any():
            continue

        yt = y_true[valid].reset_index(drop=True)
        yp = (
            sub.loc[valid, model_name]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace(cz_to_eng)
            .reset_index(drop=True)
        )

        train_vocab = cz_train_forms if source == "cz" else eng_train_forms
        in_inventory_mask = yt.isin(train_vocab)
        shared_gt_classes = sorted(yt[in_inventory_mask].unique())

        acc_all = accuracy_score(yt, yp)
        wf1_all = f1_score(yt, yp, average="weighted", zero_division=0)
        mf1_gt = f1_score(yt, yp, labels=gt_classes, average="macro", zero_division=0)

        if in_inventory_mask.any():
            acc_shared = accuracy_score(yt[in_inventory_mask], yp[in_inventory_mask])
            mf1_shared = f1_score(
                yt[in_inventory_mask],
                yp[in_inventory_mask],
                labels=shared_gt_classes,
                average="macro",
                zero_division=0,
            )
        else:
            acc_shared, mf1_shared = 0.0, 0.0

        results_map[(corpus, model_name)] = {
            "InInv": f"{int(in_inventory_mask.sum())}/{len(yt)}",
            "AccAll": f"{acc_all:.2f}",
            "WF1All": f"{wf1_all:.2f}",
            "MF1GT": f"{mf1_gt:.2f}",
            "AccShared": f"{acc_shared:.2f}",
            "MF1Shared": f"{mf1_shared:.2f}",
        }


def to_transposed_latex_table(res_map, corpora, model_names):
    metric_rows = [
        ("InInv", "In-Inventory ($n$)"),
        ("AccAll", "Acc (All)"),
        ("WF1All", "W-F1 (All)"),
        ("MF1GT", "M-F1 (All)"),
        ("AccShared", "Acc (In-Inv)"),
        ("MF1Shared", "M-F1 (In-Inv)"),
    ]

    col_spec = "ll" + "r" * len(model_names)
    model_headers = " & ".join([f"\\texttt{{{m}}}" for m in model_names])

    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\small",
        "    \\setlength{\\tabcolsep}{4.5pt}",
        f"    \\begin{{tabular}}{{{col_spec}}}",
        "    \\toprule",
        f"    \\textbf{{Corpus}} & \\textbf{{Metric}} & {model_headers} \\\\",
    ]

    for corpus in corpora:
        lines.append("    \\midrule")
        for idx, (m_key, m_label) in enumerate(metric_rows):
            corp_cell = f"\\textbf{{{corpus}}}" if idx == 0 else ""
            vals = []
            for m_name in model_names:
                entry = res_map.get((corpus, m_name))
                vals.append(entry[m_key] if entry else "---")
            lines.append(f"    {corp_cell} & {m_label} & {' & '.join(vals)} \\\\")

    lines.extend([
        "    \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Transposed cross-lingual transfer performance of delexicalized supervised classifiers across annotated holdout sets ($n=30$ per corpus). In-language evaluations are omitted (---).}",
        "    \\label{tab:cross_lingual_supervised_transposed}",
        "\\end{table*}",
    ])
    return "\n".join(lines)


print(to_transposed_latex_table(results_map, target_corpora, list(MODEL_SOURCES.keys())))