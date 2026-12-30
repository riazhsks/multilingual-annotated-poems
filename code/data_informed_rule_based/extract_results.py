import json

with open("final_test_evaluation_report_detailed.json", "r", encoding="utf-8") as file:
    data = json.load(file)

splits = [
    ("combined", "Mix"),
    ("english", "English"),
    ("czech", "Czech"),
]

metrics = [
    ("macro_f1", "Macro-F1"),
    ("weighted_f1", "Weighted-F1"),
    ("accuracy", "Accuracy"),
]

num_sets = len(data)
col_spec = "l" + "r" * num_sets
headers = " & ".join([f"\\textbf{{W{i}}}" for i in range(1, num_sets + 1)])

lines = [
    "\\begin{table}[t]",
    "    \\centering",
    "    \\small",
    "    \\setlength{\\tabcolsep}{4pt}",
    f"    \\begin{{tabular}}{{{col_spec}}}",
    "    \\toprule",
    f"    \\textbf{{Subset}} & {headers} \\\\",
]

for metric_key, metric_label in metrics:
    lines.append("    \\midrule")
    lines.append(f"    \\multicolumn{{{num_sets + 1}}}{{l}}{{\\textit{{{metric_label}}}}} \\\\")
    lines.append("    \\midrule")
    for split_key, split_label in splits:
        vals = " & ".join(
            f"{ws['test_metrics'][split_key][metric_key]:.2f}" for ws in data
        )
        lines.append(f"    {split_label} & {vals} \\\\")

lines.extend([
    "    \\bottomrule",
    "    \\end{tabular}",
    "    \\caption{Test set performance across the top eight weight configurations (W1--W8) evaluated on the combined (Mix), English, and Czech splits.}",
    "    \\label{tab:rule_stat_test}",
    "\\end{table}",
])

print("\n".join(lines))