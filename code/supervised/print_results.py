import pandas as pd

print("Model    Macro-F1   Weighted-F1    Accuracy")
for lang in ["czech_models_best", "english_models_best"]:
        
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
                    print(name," & ",f"{df['Macro_F1'].max():.2f}"," & ",f"{df['Weighted_F1'].max():.2f}"," & ",f"{df['Accuracy'].max():.2f}", " \\\\")

