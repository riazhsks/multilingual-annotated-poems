import json
import pandas as pd

with open("final_test_evaluation_report_detailed.json", "r", encoding="utf-8") as f:
    data = json.load(f)

weights_list = [entry["weights"] for entry in data if "weights" in entry]
df = pd.DataFrame(weights_list)

# Escape underscores in headers for LaTeX
df.columns = [c.replace("_", r"\_") for c in df.columns]

latex_code = df.to_latex(
    index=False,
    float_format="%.4f",
    escape=False,
    caption="Hyperparameter weights",
    label="tab:weights_results"
)

print(latex_code)