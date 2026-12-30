import json
import os
import statistics
from collections import Counter
import pandas as pd
from sklearn.metrics import f1_score
from find_weights import UnifiedPoetryClassifier, eng_to_czech_map


def calculate_confidence_stats(lang, weight_idx, identified_confidences, total_lines, other_count, macro_f1, accuracy):
    """Computes confidence statistics, accuracy, and Macro-F1 for a weight set."""
    safe_mean = lambda x: statistics.mean(x) if x else 0.0
    identified_count = len(identified_confidences)
    id_rate = (identified_count / total_lines) if total_lines > 0 else 0.0

    return {
        "Language": lang,
        "Total Poems": total_lines,
        "Identified Poems": identified_count,
        "Assigned to 'other'": other_count,
        f"Weight set {weight_idx} Accuracy": accuracy,
        f"Weight set {weight_idx} Macro-F1": macro_f1,
        f"Weight set {weight_idx} Identification Rate": id_rate,
        f"Weight set {weight_idx} Mean Confidence": safe_mean(identified_confidences),
        "Median Confidence": statistics.median(identified_confidences) if identified_confidences else 0.0,
        "Max Confidence": max(identified_confidences) if identified_confidences else 0.0,
        "Min Confidence": min(identified_confidences) if identified_confidences else 0.0,
        "Standard Deviation": statistics.stdev(identified_confidences) if len(identified_confidences) > 1 else 0.0
    }


def predict(corpora, is_sample, optimal_weights, classifier):
    base_dir = "predictions/samples" if is_sample else "predictions"
    os.makedirs(base_dir, exist_ok=True)
    overall_stats_path = os.path.join(base_dir, "identification_statistics.txt")

    # Build Czech-to-English label mapping
    cz_to_eng_map = {}
    for eng, cz_list in eng_to_czech_map.items():
        for cz in cz_list:
            cz_to_eng_map[cz] = eng

    all_stats_records = []

    with open(overall_stats_path, "w", encoding="utf-8") as stats_file:
        for corpus_name, corpus_path in corpora.items():
            lang_dir = os.path.join(base_dir, corpus_name)
            os.makedirs(lang_dir, exist_ok=True)

            if corpus_name == "English":
                eval_lang = "english"
            elif corpus_name == "CCV":
                eval_lang = "czech"
            else:
                eval_lang = "both"

            for i, weights in enumerate(optimal_weights, 1):
                prediction_file = os.path.join(lang_dir, f"set{i}_classification.txt")

                identified_confidences = []
                classifications = Counter()
                total_lines = 0
                y_true = []
                y_pred = []

                # Define known target forms for ground truth alignment
                valid_eng_forms = {"sonnet", "limerick", "ghazal", "sestina", "couplet"}

                with open(prediction_file, "w", encoding="utf-8") as out, \
                     open(corpus_path, "r", encoding="utf-8") as f:

                    for line in f:
                        if not line.strip():
                            continue
                        poem_data = json.loads(line)
                        total_lines += 1

                        preds = classifier.classify(poem_data, weights, eval_lang)

                        if preds:
                            top_form = next(iter(preds))
                            top_conf = preds[top_form]

                            # Normalize Ground Truth representation consistently
                            raw_gt = poem_data.get('form')
                            if not raw_gt or str(raw_gt).strip().lower() in {"none", "nan", ""}:
                                normalized_gt = "other"
                            else:
                                clean_gt = str(raw_gt).strip().lower()
                                if eval_lang == "czech" or corpus_name == "CCV":
                                    mapped_gt = cz_to_eng_map.get(clean_gt, clean_gt)
                                else:
                                    mapped_gt = clean_gt
                                
                                # If the ground truth is outside our 5 target forms, treat it as 'other'
                                normalized_gt = mapped_gt if mapped_gt in valid_eng_forms else "other"

                            # Apply confidence threshold / abstention rule
                            if top_conf < 0.45:
                                top_form = "other"

                            classifications[top_form] += 1
                            if top_form != "other":
                                identified_confidences.append(top_conf)

                            y_true.append(normalized_gt)
                            y_pred.append(top_form)

                            out.write(f"Top={top_form} True={normalized_gt} (Raw GT was: {raw_gt}) ({preds})\n")

                # Calculate metrics across all labels (including 'other')
                other_count = classifications.get("other", 0)
                macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
                accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / total_lines if total_lines > 0 else 0.0

                current_stats = calculate_confidence_stats(
                    corpus_name, i, identified_confidences, total_lines, other_count, macro_f1, accuracy
                )
                all_stats_records.append(current_stats)

                stats_file.write(f"Statistics for {corpus_name} | Weight set {i}\n")
                stats_file.write("--- Performance & Confidence Statistics ---\n")
                for k, v in current_stats.items():
                    if isinstance(v, float):
                        stats_file.write(f"{k}: {v:.4f}\n")
                    else:
                        stats_file.write(f"{k}: {v}\n")

                stats_file.write("\n--- Predicted Form Distribution ---\n")
                for form, count in classifications.most_common():
                    stats_file.write(f"{form}: {count}\n")
                stats_file.write("\n\n")

    generate_csv_report(all_stats_records, base_dir, len(optimal_weights))


def generate_csv_report(records, base_dir, num_weights):
    df_stats = pd.DataFrame(records)

    w_cols = [f'Weight set {i} Mean Confidence' for i in range(1, num_weights + 1)]
    acc_cols = [f'Weight set {i} Accuracy' for i in range(1, num_weights + 1)]
    f1_cols = [f'Weight set {i} Macro-F1' for i in range(1, num_weights + 1)]
    rate_cols = [f'Weight set {i} Identification Rate' for i in range(1, num_weights + 1)]

    group_cols = w_cols + acc_cols + f1_cols + rate_cols
    pivoted = df_stats.groupby('Language', sort=False)[group_cols].max().reset_index()

    w_rename = {old: f'W{i+1}' for i, old in enumerate(w_cols)}
    acc_rename = {old: f'AccW{i+1}' for i, old in enumerate(acc_cols)}
    f1_rename = {old: f'F1W{i+1}' for i, old in enumerate(f1_cols)}
    rate_rename = {old: f'RateW{i+1}' for i, old in enumerate(rate_cols)}
    
    pivoted = pivoted.rename(columns={**w_rename, **acc_rename, **f1_rename, **rate_rename})

    new_w_names = list(w_rename.values())
    new_acc_names = list(acc_rename.values())
    new_f1_names = list(f1_rename.values())
    new_rate_names = list(rate_rename.values())

    pivoted['Avg_W'] = pivoted[new_w_names].mean(axis=1)
    pivoted['Avg_Acc'] = pivoted[new_acc_names].mean(axis=1)
    pivoted['Avg_F1'] = pivoted[new_f1_names].mean(axis=1)
    pivoted['Avg_Rate'] = pivoted[new_rate_names].mean(axis=1)

    avg_series = pivoted.mean(numeric_only=True)
    avg_series['Language'] = 'AVERAGE'
    pivoted = pd.concat([pivoted, avg_series.to_frame().T], ignore_index=True)

    numeric_cols = new_w_names + new_acc_names + new_f1_names + new_rate_names + ['Avg_W', 'Avg_Acc', 'Avg_F1', 'Avg_Rate']
    pivoted[numeric_cols] = pivoted[numeric_cols].astype(float).round(2)
    pivoted.to_csv(os.path.join(base_dir, "identification_statistics.csv"), index=False)


if __name__ == "__main__":
    poetry_classifier = UnifiedPoetryClassifier('multilingual_intersection', 'handcrafted_rules.json')

    path_map = {
        "samples": {
            "German": "../data_processing/data_splits/german_splits/holdout.jsonl",
            "Spanish": "../data_processing/data_splits/spanish_splits/holdout.jsonl",
            "Hungarian": "../data_processing/data_splits/hungarian_splits/holdout.jsonl"
        }
    }

    with open("final_test_evaluation_report_detailed.json", 'r', encoding='utf-8') as f:
        weight_configs = json.load(f)

    weights_list = [config["weights"] for config in weight_configs]

    predict(path_map["samples"], True, weights_list, poetry_classifier)