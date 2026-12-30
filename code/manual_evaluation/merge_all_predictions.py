
import pandas as pd

manual = pd.read_csv("manually_annotated.csv")

# predictions of delexicalized SL model
delex = pd.read_csv("../delexicalized_transfer/delexicalized_preds.csv")

# predictions of data-informed rule-based models
rb = pd.read_csv("../rule_based/rule_based_preds.csv")

# predictions of llms
prompting = pd.read_csv("../prompting/llm_preds.csv")

# merge all predictions and truths

merged_df = prompting.copy()

merged_df = merged_df.merge(manual[['Poem ID', 'Corpus', 'Manual']], on=['Poem ID', 'Corpus'], how='left')
merged_df = merged_df.merge(delex, on=['Poem ID', 'Corpus'], how='left', suffixes=('', ' delex'))
merged_df = merged_df.merge(rb, on=['Poem ID', 'Corpus'], how='left', suffixes=('', ' rb'))

if 'Ground Truth full' in merged_df.columns:
    merged_df['Ground Truth'] = merged_df['Ground Truth'].fillna(merged_df['Ground Truth full'])
if 'Ground Truth delex' in merged_df.columns:
    merged_df['Ground Truth'] = merged_df['Ground Truth'].fillna(merged_df['Ground Truth delex'])
if 'Ground Truth rb' in merged_df.columns:
    merged_df['Ground Truth'] = merged_df['Ground Truth'].fillna(merged_df['Ground Truth rb'])


# Define final column order 
final_cols = ['Poem ID','Corpus','Ground Truth', 'Manual',
                'Gemini analyzed','GPT analyzed','Gemini plain','GPT plain',
                'Cz-d-s','Cz-d-d','Eng-LR-d-s','Eng-LR-d-d','Eng-SVC-d-s','Eng-SVC-d-d',
                'W1','W2','W3','W4','W5','W6','W7','W8'
]

merged_df = merged_df[final_cols]

merged_df.to_csv("all_predictions.csv", index=False)