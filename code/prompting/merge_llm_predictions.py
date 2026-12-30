import json
import pandas as pd


DIR = "../data_processing/data_splits"

FILES = {
    f"{DIR}/german_splits/holdout.jsonl": "german_holdout.jsonl",
    f"{DIR}/hungarian_splits/holdout.jsonl": "hungarian_holdout.jsonl",
    f"{DIR}/czech_splits/test.jsonl": "czech_test.jsonl",
    f"{DIR}/english_splits/test.jsonl": "english_test.jsonl",
    f"{DIR}/spanish_splits/test.jsonl": "spanish_test.jsonl",
}
PREDICTIONS_DIRS = ["analyzed_poems/gemini-2.5-pro", 
                    "analyzed_poems/gpt-4o", 
                    "plain_poems/gemini-2.5-pro", 
                    "plain_poems/gpt-4o"]

results = []
all_dfs = []

for data, predictions in FILES.items():

    corpus = predictions.split("_")[0].capitalize()

    # Load ground truth predictions
    ground_truth_records = []
    line_counter = 1
    
    with open(data, "r", encoding="utf-8") as gt_file:
        for json_line in gt_file:
            poem_object = json.loads(json_line)
            true_form = (poem_object.get("form", "") or "").lower()
            
            ground_truth_records.append({
                "Poem ID": line_counter, 
                "Corpus": corpus, 
                "Ground Truth": true_form
            })
            line_counter += 1

    df_corpus = pd.DataFrame(ground_truth_records)

    for directory in PREDICTIONS_DIRS:
        # Determine specific model and prompt ID from the directory path
        input_type, model_name = directory.split("/")

        if "gemini" in model_name:
            model_name = "Gemini"
        else:
            model_name = "GPT"
        column_header = f"{model_name} {input_type.split("_")[0]}"
        
        prediction_records = []
        prediction_line_id = 1
        
        # Read the LLM output file
        prediction_filepath = f"{directory}/{predictions}"
    
        with open(prediction_filepath, "r", encoding="utf-8") as pred_file:
            for line in pred_file:
                poem = json.loads(line)
                predicted_form = (poem.get("predicted_form", "") or "").lower()
                prediction_records.append({
                    "Poem ID": prediction_line_id, 
                    "Corpus": corpus, 
                    column_header: predicted_form
                })
                prediction_line_id += 1
        
        # Merge the current LLM's column into the corpus dataframe
        prediction_df = pd.DataFrame(prediction_records)
        df_corpus = pd.merge(
            df_corpus, 
            prediction_df, 
            on=["Poem ID", "Corpus"], 
            how="left"
        )

    all_dfs.append(df_corpus)

# Combine all corpora into one final table
final_df = pd.concat(all_dfs, ignore_index=True)
final_df.to_csv("llm_preds.csv", index=False)
