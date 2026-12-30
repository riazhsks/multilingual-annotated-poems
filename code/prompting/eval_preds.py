import re
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("llm_preds.csv")

# Filter to the three annotated corpora
target_corpora = ["Czech", "English", "Spanish"]
df = df[df["Corpus"].isin(target_corpora)].copy()

EXACT_SYNONYMS = {
    # Sonnet
    "sonet": "sonnet",
    "soneto": "sonnet",
    "sonet anglický": "sonnet",
    "sonnet": "sonnet",
    # Ritornello
    "ritornel": "ritornello",
    "ritornello": "ritornello",
    "stornel": "ritornello",
    "stornello": "ritornello",
    # Couplet
    "hrdinský kuplet": "couplet",
    "kuplet": "couplet",
    "couplet": "couplet",
    "heroic couplet": "couplet",
    "heroic couplets": "couplet",
    "rhyming couplets": "couplet",
    "rhymed couplet": "couplet",
    "rhymed couplets": "couplet",
    # Ottava rima / Stance
    "stance": "ottava rima",
    "oktáva": "ottava rima",
    "ottava rima": "ottava rima",
    "stance / ottava rima": "ottava rima",
    # Terza rima / Tercina
    "tercína": "terza rima",
    "tercina": "terza rima",
    "terza rima": "terza rima",
    # Siciliana
    "siciliána": "siciliana",
    "sicilián": "siciliana",
    "sicilská oktáva": "siciliana",
    "siciliánská strofa": "siciliana",
    "sicilian octave": "siciliana",
    "strambotto": "siciliana",
    # Ghazal
    "gazel": "ghazal",
    "ghazel": "ghazal",
    "ghazal": "ghazal",
    # Rondeau & Rondel
    "rondó": "rondeau",
    "rondeau": "rondeau",
    "rondel": "rondel",
    "rondo": "rondel",
    # Sestina & Sestet
    "sekstína": "sestina",
    "sekstina": "sestina",
    "sestina": "sestina",
    "šestiverší": "sestet",
    "sestet": "sestet",
    "sextain": "sestet",
    "sixain": "sestet",
    "sesta rima": "sestet",
    "sexta": "sestet",
    # Venus and Adonis stanza
    "strofa venuše a adonise": "venus and adonis stanza",
    "venus and adonis stanza": "venus and adonis stanza",
    # Elegiac couplet
    "elegické distichon": "elegiac couplet",
    "elegiac couplet": "elegiac couplet",
    # Other Czech -> English canonicals
    "elegie": "elegy",
    "óda": "ode",
    "balada": "ballad",
    "volný verš": "free verse",
    "volná forma": "free verse",
    "free-form": "free verse",
    "limerik": "limerick",
    "sapfická strofa": "sapphic stanza",
    "alkajská strofa": "alcaic stanza",
    "alcejská strofa": "alcaic stanza",
    "spenserská strofa": "spenserian stanza",
    "spenserova strofa": "spenserian stanza",
    "chaucerova strofa": "rhyme royal",
    "královská sloka": "rhyme royal",
    "asklepiadská strofa 4": "asclepiad stanza",
    "asklepiadská strofa": "asclepiad stanza",
    "píseň": "song",
    "hymnus": "hymn",
}


def normalize_label(label, lenient=True):
    s = str(label).strip().lower()
    s_clean = re.sub(r"\s*\([^)]*\)", "", s).strip()

    if s_clean in EXACT_SYNONYMS:
        return EXACT_SYNONYMS[s_clean]

    if lenient:
        if "sonnet" in s_clean or "sonet" in s_clean:
            if "free" not in s_clean and "unrhymed" not in s_clean:
                return "sonnet"
        if "couplet" in s_clean or "kuplet" in s_clean:
            return "couplet"
        if "ballad" in s_clean or "balada" in s_clean:
            return "ballad"
        if "elegy" in s_clean or "elegie" in s_clean or "in memoriam stanza" in s_clean:
            return "elegy"
        if "ode" in s_clean or "óda" in s_clean:
            return "ode"
        if "prose poem" in s_clean or "prose poetry" in s_clean:
            return "prose poem"
        if "free verse" in s_clean or "volný verš" in s_clean:
            return "free verse"
        if "common measure" in s_clean or "ballad stanza" in s_clean:
            return "common measure"

    return s_clean


model_cols = ["Gemini analyzed", "GPT analyzed", "Gemini plain", "GPT plain"]
rows = []

for corpus in target_corpora:
    sub = df[df["Corpus"] == corpus].copy()
    yt_strict = sub["Ground Truth"].apply(lambda x: normalize_label(x, lenient=False))
    yt_lenient = sub["Ground Truth"].apply(lambda x: normalize_label(x, lenient=True))
    gt_classes = sorted(yt_lenient.unique())

    for m in model_cols:
        yp_strict = sub[m].apply(lambda x: normalize_label(x, lenient=False))
        yp_lenient = sub[m].apply(lambda x: normalize_label(x, lenient=True))

        rows.append({
            "Corpus": corpus,
            "Model": m,
            "Acc": round(accuracy_score(yt_lenient, yp_lenient),2),
            "Weighted-F1": round(f1_score(yt_lenient, yp_lenient, average="weighted", zero_division=0), 2),
            "Macro-F1": round(f1_score(yt_lenient, yp_lenient, labels=gt_classes, average="macro", zero_division=0), 2),
        })

results_df = pd.DataFrame(rows)
print(results_df.to_latex(index=False, float_format="%.2f"))