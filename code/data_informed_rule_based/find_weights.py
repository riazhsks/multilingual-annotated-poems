import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

RANDOM_SEED = 42


class UnifiedPoetryClassifier:
    """
    Classifies poems into poetic forms by comparing handcrafted rules and 
    statistical data (shared vs language-specific) using weighted features.
    """
    def __init__(self, stats_dir, handcrafted_file):
        self.stats_dir = stats_dir
        self.forms_data = self._load_all_forms()
        with open(handcrafted_file, 'r', encoding='utf-8') as f:
            self.handcrafted = json.load(f)

    def _load_all_forms(self):
        forms = {}
        for filename in os.listdir(self.stats_dir):
            if filename.endswith(".json"):
                form_name = filename.replace(".json", "")
                with open(os.path.join(self.stats_dir, filename), 'r', encoding='utf-8') as f:
                    raw_data = json.load(f)
                    data = raw_data.get(form_name, raw_data)
                    processed = {}
                    for feat, content in data.items():
                        if isinstance(content, dict):
                            processed[feat] = {
                                "shared_values": set(map(str, content.get("shared_values", []))),
                                "eng_only": list(map(str, content.get("eng_only", []))),
                                "cz_only": list(map(str, content.get("cz_only", [])))
                            }
                    forms[form_name] = processed
        return forms

    def classify(self, poem_features, feature_weights, lang):
        """
        Calculates normalized probability scores for every known form + 'other'.
        """
        results = {}
        
        # Updated multipliers to prevent penalizing standard in-language variants
        source_multipliers = {
            "handcrafted": 1.0, 
            "shared": 0.9, 
            "valid_lang_top": 0.9, 
            "valid_lang_rare": 0.6, 
            "cross_lang": 0.3
        }

        for form_name, stats in self.forms_data.items():
            score = 0
            poem_possible_score = 0  # Calculate dynamically per poem
            
            # Safely handle missing handcrafted rules
            handcrafted_rule = self.handcrafted.get(form_name, {})

            for f, w in feature_weights.items():
                val = str(poem_features.get(f, ""))
                
                if not val or val == "None":
                    continue 
                    
                poem_possible_score += w
                f_stats = stats.get(f, {})
                rule_vals = handcrafted_rule.get(f, [])
                if not isinstance(rule_vals, list):
                    rule_vals = [rule_vals]
                
                if val in map(str, rule_vals):
                    score += (w * source_multipliers["handcrafted"])

                elif val in f_stats.get("shared_values", set()): 
                    score += (w * source_multipliers["shared"])

                else:
                    eng_list = f_stats.get("eng_only", [])
                    cz_list = f_stats.get("cz_only", [])

                    if lang == "both":
                        if val in eng_list[:100] or val in cz_list[:100]:
                            score += (w * source_multipliers["valid_lang_top"])
                        elif val in eng_list or val in cz_list:
                            score += (w * source_multipliers["valid_lang_rare"])
                            
                    elif lang == "english":
                        if val in eng_list[:100]:
                            score += (w * source_multipliers["valid_lang_top"])
                        elif val in eng_list:
                            score += (w * source_multipliers["valid_lang_rare"])
                        elif val in cz_list:
                            score += (w * source_multipliers["cross_lang"])
                            
                    elif lang == "czech":
                        if val in cz_list[:100]:
                            score += (w * source_multipliers["valid_lang_top"])
                        elif val in cz_list:
                            score += (w * source_multipliers["valid_lang_rare"])
                        elif val in eng_list:
                            score += (w * source_multipliers["cross_lang"])

            results[form_name] = score / poem_possible_score if poem_possible_score > 0 else 0.0
            
        # Assign unexplained confidence mass to "other" and normalize to sum to 1.0
        max_match = max(results.values()) if results else 0.0
        results["other"] = max(0.0, 1.0 - max_match)

        # Cubic L1 normalization: keeps exact ranking, suppresses weak partial matches
        powered = {k: v ** 3 for k, v in results.items()}
        total_mass = sum(powered.values())
        if total_mass > 0:
            probs = {k: round(v / total_mass, 4) for k, v in powered.items()}
        else:
            probs = {k: 0.0 for k in results}
            probs["other"] = 1.0
        return dict(sorted(probs.items(), key=lambda x: x[1], reverse=True))


def compute_metrics_bundle(y_true, y_pred):
    """Computes Macro-F1, Weighted-F1, and Accuracy for a given prediction list."""
    if not y_true:
        return {"macro_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0, "support": 0}
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "support": len(y_true),
    }


def evaluate_config(config, samples, stats_dir, handcrafted_file, eng_to_czech_map, eng_forms, czech_forms):
    """
    Evaluates weights across combined data as well as Czech and English subsets separately.
    """
    classifier_instance = UnifiedPoetryClassifier(stats_dir, handcrafted_file)
    
    weights = {
        "line_count": config[0], "stanza_scheme": config[1], 
        "rhyme_scheme": config[2], "rhyme_scheme_per_stanza": config[3],
        "metrical_foot": config[4], "metrical_foot_count": config[5],
        "total_syllables": config[6], "average_syllable_count": config[7]
    }

    # Create mapping to merge Czech and English variants into one label space
    cz_to_eng_map = {}
    for eng, cz_list in eng_to_czech_map.items():
        for cz in cz_list:
            cz_to_eng_map[cz] = eng

    y_true_all, y_pred_all = [], []
    y_true_by_lang = {"czech": [], "english": []}
    y_pred_by_lang = {"czech": [], "english": []}
    prediction_details = [] 

    for lang in ["czech", "english"]:
        for poem in samples[lang]:
            raw_gt = poem.get("form")
            
            all_confidences = classifier_instance.classify(poem, weights, lang)
            if not all_confidences:
                continue
            
            # Take the top prediction
            top_pred_raw = list(all_confidences.keys())[0]

            # Normalize Ground Truth
            normalized_gt = cz_to_eng_map.get(raw_gt, raw_gt) if lang == "czech" else raw_gt

            # Normalize Prediction 
            normalized_pred = top_pred_raw

            y_true_all.append(normalized_gt)
            y_pred_all.append(normalized_pred)
            y_true_by_lang[lang].append(normalized_gt)
            y_pred_by_lang[lang].append(normalized_pred)

            is_correct = (normalized_gt == normalized_pred)
            rounded_conf = {k: round(v, 4) for k, v in all_confidences.items()}
            
            prediction_details.append({
                "poem_id": poem.get("poem_id", "unknown"),
                "lang": lang,
                "gt": normalized_gt,
                "prediction": f"{normalized_pred} ({rounded_conf})",
                "is_correct": is_correct
            })

    metrics = {
        "combined": compute_metrics_bundle(y_true_all, y_pred_all),
        "czech": compute_metrics_bundle(y_true_by_lang["czech"], y_pred_by_lang["czech"]),
        "english": compute_metrics_bundle(y_true_by_lang["english"], y_pred_by_lang["english"]),
    }

    return metrics, weights, prediction_details


def run_grid_search(train_data, test_data, sampled_combos):
    combos_size = len(sampled_combos)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [
            executor.submit(
                evaluate_config, combo, train_data, STATS_DIR, HANDCRAFTED,
                eng_to_czech_map, eng_forms, czech_forms
            )
            for combo in sampled_combos
        ]
        
        count = 0
        for future in as_completed(futures):
            try:
                metrics, weights, _ = future.result()
                count += 1
                combined_macro_f1 = metrics["combined"]["macro_f1"]
                # Save viable configurations based on combined tuning Macro-F1
                if combined_macro_f1 >= 0.40:
                    with open("high_accuracy_weights.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "macro_f1": combined_macro_f1,
                            "val_metrics": metrics,
                            "weights": weights
                        }) + "\n")
                if count % 100 == 0:
                    print(f"Tested {count}/{combos_size}")
            except Exception as e:
                print(f"Worker failed with error: {e}")

    results_summary = []
    
    # Evaluate Top 8 Candidates on TEST data
    if os.path.exists("high_accuracy_weights.jsonl"):
        all_candidates = []
        with open("high_accuracy_weights.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_candidates.append(json.loads(line))

        # Sort by combined validation Macro-F1
        top_8_candidates = sorted(all_candidates, key=lambda x: x["macro_f1"], reverse=True)[:8]

        for data in top_8_candidates:
            weights_dict = data["weights"]
            val_metrics = data["val_metrics"]
            
            weights_list = [
                weights_dict["line_count"], weights_dict["stanza_scheme"],
                weights_dict["rhyme_scheme"], weights_dict["rhyme_scheme_per_stanza"],
                weights_dict["metrical_foot"], weights_dict["metrical_foot_count"],
                weights_dict["total_syllables"], weights_dict["average_syllable_count"]
            ]

            # Run evaluation on the unseen test_data
            test_metrics, _, detailed_preds = evaluate_config(
                weights_list, test_data, STATS_DIR, HANDCRAFTED, 
                eng_to_czech_map, eng_forms, czech_forms
            )
            
            results_summary.append({
                "val_macro_f1": val_metrics["combined"]["macro_f1"],
                "test_macro_f1": test_metrics["combined"]["macro_f1"],
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "weights": weights_dict,
                "predictions": detailed_preds
            })

        results_summary = sorted(results_summary, key=lambda x: x["test_macro_f1"], reverse=True)
        with open("final_test_evaluation_report_detailed.json", "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=4, ensure_ascii=False)

        if results_summary:
            best = results_summary[0]
            print("\n=== Best Candidate Test Results ===")
            for split_key in ["combined", "czech", "english"]:
                m = best["test_metrics"][split_key]
                print(
                    f"{split_key.capitalize():<10} | "
                    f"Macro-F1: {m['macro_f1']:.4f} | "
                    f"Weighted-F1: {m['weighted_f1']:.4f} | "
                    f"Accuracy: {m['accuracy']:.4f} (n={m['support']})"
                )


eng_to_czech_map = {
    "sonnet": ["sonet", "sonet_anglický"],
    "limerick": ["limerik"],
    "sestina": ["sestina"],
    "couplet": ["hrdinský_kuplet"]
}
czech_forms = ["sonet", "sonet_anglický", "limerik", "sestina", "hrdinský_kuplet"]
eng_forms = ["sonnet", "limerick", "sestina", "couplet"]

STATS_DIR = 'multilingual_intersection'
HANDCRAFTED = 'handcrafted_rules.json'


def load_json(file_path):
    if not os.path.exists(file_path):
        return None
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def generate_per_form_intersections(lang_a_dir, lang_b_dir, mapping, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for eng_form, czech_forms in mapping.items():
        eng_raw = load_json(os.path.join(lang_a_dir, f"{eng_form}.json")) or {}
        eng_data = eng_raw.get(eng_form, {})

        combined_czech = defaultdict(Counter)
        for cz_form in czech_forms:
            cz_raw = load_json(os.path.join(lang_b_dir, f"{cz_form}.json"))
            if not cz_raw:
                continue
            cz_data = cz_raw.get(cz_form, {})
            for feat, values_dict in cz_data.items():
                combined_czech[feat].update(values_dict)

        all_feats = set(eng_data.keys()) | set(combined_czech.keys())
        if not all_feats:
            continue

        form_intersection = {}
        for feat in all_feats:
            eng_counts = Counter(eng_data.get(feat, {}))
            cz_counts = combined_czech.get(feat, Counter())

            eng_set = set(eng_counts.keys())
            cz_set = set(cz_counts.keys())

            shared = eng_set & cz_set
            # Sort by actual frequency descending, not alphabetically
            eng_only = sorted(eng_set - cz_set, key=lambda x: eng_counts[x], reverse=True)
            cz_only = sorted(cz_set - eng_set, key=lambda x: cz_counts[x], reverse=True)

            form_intersection[feat] = {
                "shared_values": sorted(list(shared)),
                "count_shared": len(shared),
                "eng_only": eng_only,
                "eng_only_length": len(eng_only),
                "cz_only": cz_only,
                "cz_only_length": len(cz_only)
            }

        output_path = os.path.join(output_dir, f"{eng_form.replace(' ', '_')}.json")
        save_json(form_intersection, output_path)


def load_split(path):
    """Loads a pre-defined JSONL split and drops rows with missing 'form' labels."""
    data = []
    if not os.path.exists(path):
        print(f"Warning: Could not find {path}")
        return data
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                poem = json.loads(line)
                form = poem.get("form")
                if form is not None and str(form).strip() != "" and str(form).lower() != "nan":
                    if form in ["sonet", "sonet_anglický", "limerik", "sestina", "hrdinský_kuplet",
                                "sonnet", "limerick", "sestina", "couplet"]:
                        data.append(poem)
    return data


def process_poetic_data(data_list, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(Counter))
    features_to_track = [
        "stanza_scheme", "rhyme_scheme", "rhyme_scheme_per_stanza",
        "metrical_foot", "metrical_foot_count", "line_count",
        "total_syllables", "average_syllable_count"
    ]
    for data in data_list:
        form = data.get("form")
        if not form:
            continue
        for feat in features_to_track:
            val = data.get(feat)
            if val is not None:
                stats[form][feat][val] += 1

    for form_name, features in stats.items():
        output = {form_name: {feat: dict(cnt) for feat, cnt in features.items()}}
        safe_name = form_name.replace(" ", "_")
        save_json(output, os.path.join(output_dir, f"{safe_name}.json"))


def downsample_sonnets(data_list, lang, split_name="", seed=RANDOM_SEED):
    rng = random.Random(seed)
    by_form = defaultdict(list)
    for poem in data_list:
        form = str(poem.get("form", "unknown")).strip()
        by_form[form].append(poem)
        
    sampled_data = []
    
    if lang == "english":
        sonnet_labels = {"sonnet"}
        rate = 0.50
    elif lang == "czech":
        sonnet_labels = {"sonet", "sonet_anglický"}
        rate = 0.05
    else:
        sonnet_labels = set()
        rate = 1.0

    before_counts = {lbl: len(by_form[lbl]) for lbl in sonnet_labels if lbl in by_form}
    after_counts = {}

    for form, poems in by_form.items():
        if form in sonnet_labels:
            keep_count = int(len(poems) * rate)
            keep_count = max(1, keep_count) if poems else 0
            sampled_data.extend(rng.sample(poems, keep_count))
            after_counts[form] = keep_count
        else:
            sampled_data.extend(poems)

    tag = f"[{lang} - {split_name}]" if split_name else f"[{lang}]"
    if not before_counts:
        print(f"{tag} WARNING: 0 sonnets matched {sonnet_labels}. Available forms: {dict((k, len(v)) for k, v in by_form.items())}")
    else:
        print(f"{tag} Sonnets before: {before_counts} (total={sum(before_counts.values())}) -> after: {after_counts} (total={sum(after_counts.values())})")
            
    rng.shuffle(sampled_data)
    return sampled_data


if __name__ == "__main__":
    random.seed(RANDOM_SEED)

    ENG_DIR = "../data_processing/data_splits/english_splits"
    CZ_DIR = "../data_processing/data_splits/czech_splits"

    full_eng_train = load_split(ENG_DIR + "/train.jsonl")
    full_cz_train = load_split(CZ_DIR + "/train.jsonl")

    print("Stratifying train data (80% for stats, 20% for tuning)")
    eng_labels = [p.get("form", "unknown") for p in full_eng_train]
    cz_labels = [p.get("form", "unknown") for p in full_cz_train]

    eng_stats_data, eng_tune_data = train_test_split(
        full_eng_train, test_size=0.2, random_state=RANDOM_SEED, stratify=eng_labels
    )
    
    cz_stats_data, cz_tune_data = train_test_split(
        full_cz_train, test_size=0.2, random_state=RANDOM_SEED, stratify=cz_labels
    )

    print("Generating language-specific statistics from stats split")
    process_poetic_data(cz_stats_data, 'form_statistics_czech')
    process_poetic_data(eng_stats_data, 'form_statistics_english')

    print("Generating cross-lingual intersection from stats")
    generate_per_form_intersections(
        'form_statistics_english', 
        'form_statistics_czech', 
        eng_to_czech_map, 
        STATS_DIR
    )
    
    print("Formatting tuning data and loading Test data")
    tune_data = {
        "english": downsample_sonnets(eng_tune_data, "english", "tune", seed=RANDOM_SEED), 
        "czech": downsample_sonnets(cz_tune_data, "czech", "tune", seed=RANDOM_SEED)
    }

    eng_test_data = load_split(ENG_DIR + "/test.jsonl")
    cz_test_data = load_split(CZ_DIR + "/test.jsonl")

    test_data = {
        "english": downsample_sonnets(eng_test_data, "english", "test", seed=RANDOM_SEED), 
        "czech": downsample_sonnets(cz_test_data, "czech", "test", seed=RANDOM_SEED)
    }

    print("Running Grid Search for Optimal Weights")
    if os.path.exists("high_accuracy_weights.jsonl"):
        os.remove("high_accuracy_weights.jsonl")

    combos_size = 5000
    val_range = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40]
    sampled_combos = [tuple(random.choice(val_range) for _ in range(8)) for _ in range(combos_size)]
    
    run_grid_search(tune_data, test_data, sampled_combos)