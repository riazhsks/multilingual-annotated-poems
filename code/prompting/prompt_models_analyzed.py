import os
from dotenv import load_dotenv
from openai import OpenAI
import json

PROMPT = """
## Poetic Form Identification

## Introduction

- **YOU ARE** a **LITERARY SCHOLAR AND POETRY ANALYST** with deep expertise in prosody, poetic traditions, and historical poetic forms across cultures and languages.

(Context: "Accurate identification of poetic forms is crucial for literary analysis, education, and digital humanities research.")

## Task Description

- **YOUR TASK IS** to **IDENTIFY poetic form of a given analyzed poem**.

- The poem will be provided in the variable:

{POEM}

The variable will be a JSON record encoding a single poem. Each JSON object in the record encodes a certain feature of the poem. These features are categorized into textual, numeric, and categorical. The target output is the form, which represents the specific classification of the poem.
The list of features:
Textual features:
1. text: the text of the poem (string).
2. title: the poem title (string).
3. author: the poet’s name and surname separated by a single space (string).
If the author field is difficult to parse, it is preserved in its source form.
4. collection: the title of the collection that contains the poem (string).
Numeric features:
5. line_count: the number of lines in the poem (integer).
6. total_syllables: the number of syllables in the poem (integer).
7. average_syllable_count: the mean number of syllables per line (float).
Categorical features:
8. stanza_scheme: the numeric sequence representing the number of lines in
each stanza (string, e.g., “4 4 3 3”).
9. rhyme_scheme: the numeric sequence representing the rhyming pattern
(string, e.g., “1 2 3 2 1 2 1 2 4 5 3 6 7 3”). Lines that do not rhyme with
any other line are assigned a unique number.
10. rhyme_scheme_per_stanza: the rhyme scheme segmented by the stanza
structure (string, e.g., “1_2_3_2 1_2_1_2 4_5_3 6_7_3”).
11. metrical_foot: the metrical foot of the poem (string, e.g., “iambic”, or
“polymetric”).
12. metrical_foot_count: the number of metrical feet per line (string,
e.g., “3”, or “mixed”).
If any feature could not be extracted, it is represented as null for strings and
0 for numbers.
---

## Action Steps

- **COMPARE** the poem’s structure with known poetic forms such as:

  - sonnet
  - couplet
  - ghazal
  - haiku
  - limerick
  - quatrain
  - sestina
  - villanelle
  - blank verse
  - common measure
  - rondel
  - elegy
  - ode

- **DETERMINE** the most likely form.
  - Use `author`, `title`, and `collection` as cultural and literary-historical context alongside the structural features.
  - Consider language-specific traditions and forms (e.g., for Czech: sapfická strofa / Sapphic stanza, tercína / terza rima, hrdinský kuplet / heroic couplet, stance / ottava rima, etc.).
  - ADAPT analysis to the poem’s language (e.g., Czech, English, German, Hungarian, Spanish) and its metrical conventions.
---

- **ASSESS** how strongly the poem matches the form.

---

## Output Format
- YOU MUST RESPOND ONLY IN **JSON** FORMAT.

Provide the result in the following structured **JSON** format:
{
    "proof" : "Concise justification of the chosen form. MUST explicitly reference  relevant features such as line count, stanza scheme, rhyme scheme, meter, etc.",
    "form" : "Name of form",
    "confidence" : "integer (0 to 100)"
}
- ENSURE THE **JSON** IS VALID.
---

## Goals and Constraints

- **FOCUS** on **objective structural analysis** rather than interpretation of meaning.
- **ENSURE** the classification is based on **formal poetic criteria**.
- **YOU MUST AVOID** guessing without evidence.

(Context: "Scholarly rigor is essential when identifying poetic forms.")

---

**EXAMPLE of required response**

INPUT:
{"title": "JAROSLAVU VRCHLICKÉMU", 
 "author": "Eduard Albert", 
 "collection": "Na zemi a na nebi", 
 "stanza_scheme": "4 4 3 3", 
 "rhyme_scheme": "1 2 1 2 3 4 3 4 5 5 6 7 7 6", 
 "rhyme_scheme_per_stanza": "1_2_1_2 3_4_3_4 5_5_6 7_7_6", 
 "metrical_foot": "iambic", 
 "metrical_foot_count": "4",
 "line_count": 14, 
 "total_syllables": 126, 
 "average_syllable_count": 9.0, 
 "text": "Tvá loď jde po vysokém moři,\nv ně brázdu jako stříbro reje,\nsvou přídu v modré vlny noří\na bok svůj pěnné do peřeje.\nTvá lana sviští, plachty duní\na třepe vlajka. V noční chvíli\nzříš magický svit mořských tůní,\na ve snu, Albatros jak pílí.\nJá samotním, jsem na ostrově,\nohýnek topím, rybku lově\nzasedám na břeh za večera.\nDým v kotoučích se modrých krade,\nkdes písklo ptáče, ještě mladé,\ntma na mne hrozí z pološera."
}


OUTPUT:
{
    "proof": "This is a Czech sonet because it has 14 lines, a 4 4 3 3 stanza scheme, an alternating rhyme scheme in the quatrains followed by a ccd eed sestet (1_2_1_2 3_4_3_4 5_5_6 7_7_6), and regular iambic meter (4 feet per line).",
    "form": "sonet",
    "confidence": 95
}
"""

load_dotenv()
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))

DIR = "../data_processing/data_splits"

FILES = {
    f"{DIR}/german_splits/holdout.jsonl": "german_holdout.jsonl",
    f"{DIR}/hungarian_splits/holdout.jsonl": "hungarian_holdout.jsonl",
    f"{DIR}/english_splits/test.jsonl": "english_test.jsonl",
    f"{DIR}/czech_splits/test.jsonl": "czech_test.jsonl",
    f"{DIR}/spanish_splits/test.jsonl": "spanish_test.jsonl",
}

SCHEMA_KEYS = [
    "title",
    "author",
    "collection",
    "stanza_scheme",
    "rhyme_scheme",
    "rhyme_scheme_per_stanza",
    "metrical_foot",
    "metrical_foot_count",
    "line_count",
    "total_syllables",
    "average_syllable_count",
    "text",
]
MODELS = ["openai/gpt-4o", "google/gemini-2.5-pro"]

for model in MODELS:
    print(f"Running {model}")
    model_name = model.split("/")[1]
    out_dir = os.path.join("analyzed_poems", model_name)
    os.makedirs(out_dir, exist_ok=True)

    for input_file, output_file in FILES.items():
        print(f"Processing {output_file}")
        with open(input_file, "r", encoding="utf-8") as f:
            poems = [json.loads(line) for line in f if line.strip()]

            out_path = os.path.join(out_dir, output_file)

            with open(out_path, "a", encoding="utf-8") as out:
                for idx, raw_poem in enumerate(poems):

                        ground_truth = raw_poem.get("form")

                        poem_input = {k: raw_poem.get(k) for k in SCHEMA_KEYS}

                        prompt_text = PROMPT.replace(
                            "{POEM}", json.dumps(poem_input, ensure_ascii=False)
                        )

                        try:
                            completion = client.chat.completions.create(
                                model=model,
                                messages=[{"role": "user", "content": prompt_text}],
                                response_format={"type": "json_object"},
                                temperature=0,
                            )
                            raw_content = completion.choices[0].message.content or ""
                            parsed = json.loads(raw_content)
                        except Exception as e:
                            print(f"[{model_name}] Error on {output_file} #{idx}: {e}")
                            parsed = {"proof": None, "form": "BROKEN", "confidence": 0}

                        result_record = {
                            "id": idx,
                            "title": raw_poem.get("title"),
                            "author": raw_poem.get("author"),
                            "ground_truth_form": ground_truth,
                            "predicted_form": parsed.get("form"),
                            "confidence": parsed.get("confidence"),
                            "proof": parsed.get("proof"),
                        }
                        out.write(json.dumps(result_record, ensure_ascii=False) + "\n")
                        out.flush()