import pandas as pd

all_results = []
for lang in [
     "czech_models_best", 
     "english_models_best"]:

        models = ["lr", "svc"] if "eng" in lang else [None]
        
        for model in models:
            for lexic in ["full", "delexicalized"]:
                for sampling in ["downsampled", "standard"]:

                    if model:
                        path = f"{lang}/{model}/{lexic}/ablation_{sampling}.csv"
                        name = f"{lang.split('_')[0]}-{model.upper()}-{lexic[0]}-{sampling[0]}"
                    else:
                        path = f"{lang}/{lexic}/ablation_{sampling}.csv"
                        name = f"{lang.split('_')[0]}-{lexic[0]}-{sampling[0]}"
                        
                    df = pd.read_csv(path)
                    name = name.replace("czech","Cz")
                    name = name.replace("english","Eng")
                    df = df[['Experiment','Macro_F1']]
                    base_acc = df.loc[df['Experiment'] == 'FULL_MODEL', 'Macro_F1'].iloc[0]
                    df['Percent_Change'] = ((df['Macro_F1'] - base_acc) / base_acc) * 100
                    sorted_df = df.sort_values(by='Percent_Change')
                    df_filtered = df[['Experiment', 'Percent_Change']].rename(columns={'Percent_Change': name})
                
                    df_filtered = df_filtered.set_index('Experiment')
                    all_results.append(df_filtered)


final_df = pd.concat(all_results, axis=1)
final_df = final_df.drop(index=['FULL_MODEL'])
final_df = final_df.round(1)
final_df = final_df.fillna("")
final_df = final_df.T
final_df.T.to_latex("merged_ablation_results.tex",float_format="%.1f")

