import json

files = [("hungarian_poems.jsonl", "standalone_hungarian_poems.jsonl"), 
         ("../data_splits/hungarian_splits/holdout.jsonl", "../data_splits/hungarian_splits/standalone_holdout.jsonl"),
         ("../data_splits/hungarian_splits/train.jsonl", "../data_splits/hungarian_splits/standalone_train.jsonl"),
          ("../data_splits/hungarian_splits/test.jsonl", "../data_splits/hungarian_splits/standalone_test.jsonl"),
            ]
for inpf, outpf in files:
    with open(inpf, "r", encoding="utf-8") as inp, \
        open(outpf, "w", encoding="utf-8") as outp:
        for line in inp:
            if not line.strip():
                continue
            record = json.loads(line)
            record["text"] = None
            record["normalized_text"] = None
            outp.write(json.dumps(record, ensure_ascii=False) + "\n")