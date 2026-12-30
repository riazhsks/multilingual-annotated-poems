import json

with open("hungarian_poems.jsonl", "r", encoding="utf-8") as inp, \
     open("standalone_hungarian_poems.jsonl", "w", encoding="utf-8") as outp:
    for line in inp:
        if not line.strip():
            continue
        record = json.loads(line)
        record["text"] = None
        record["normalized_text"] = None
        outp.write(json.dumps(record, ensure_ascii=False) + "\n")