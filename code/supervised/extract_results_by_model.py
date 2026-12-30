import os
import pandas as pd

def compile_experiment_results(lang,base_dir):
    """
    Crawls the output directory to aggregate all ablation and model performance reports.
    """
    all_summary_rows = []

    # Walk through the nested directory structure: 
    # base_dir / [intersection/complete] / [lr/svc] / [delexicalized/full] / [standard/downsampled]
    for root, dirs, files in os.walk(base_dir):

        for file in files:
            if file.startswith("ablation"):
                # Look for the summary CSVs saved by your training pipeline
                if "results" in file.lower() or "summary" in file.lower() or file.endswith(".csv"):
                    file_path = os.path.join(root, file)
                    
                    # Parse configuration details from the folder path parts
                    rel_path = os.path.relpath(root, base_dir)
                    parts = rel_path.split(os.sep)

                    if len(parts) == 1:
                        m_type, mode_dir = "lr", parts[0]
                    else:
                        m_type, mode_dir = parts[0],  parts[1]
                    
                    df = pd.read_csv(file_path)
                    
                    
                    # Tag the rows with their configuration metadata
  
                    df["Model"] = m_type.upper()
                    df["Lexicalization"] = mode_dir

                    if "Experiment" in df.columns:
                        # This is the main ablation summary report
                        all_summary_rows.append(df)

    # Combine and save global summary
    if all_summary_rows:
        master_summary = pd.concat(all_summary_rows, ignore_index=True)
        
        # Reorder columns for readability if they exist
        cols_order = ["Formset", "Model", "Lexicalization", "Experiment", "Macro_F1", "Weighted_F1", "Accuracy"]
        existing_cols = [c for c in cols_order if c in master_summary.columns]
        master_summary = master_summary[existing_cols]
        
        # Sort by Macro-F1 descending to see the best models instantly
        if "Macro_F1" in master_summary.columns:
            master_summary = master_summary.sort_values(by="Macro_F1", ascending=False)
            
        output_summary = f"{lang}_summary.csv"
        master_summary.to_csv(output_summary, index=False)

if __name__ == "__main__":
    compile_experiment_results("english","english_models_best")
    compile_experiment_results("czech", "czech_models_best")
