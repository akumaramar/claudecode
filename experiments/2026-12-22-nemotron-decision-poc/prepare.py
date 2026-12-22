"""Freeze the test items: 100 random Banking77 test queries (seed 20261222)."""
import csv, json, random, sys
from pathlib import Path
src = Path(sys.argv[1])
here = Path(__file__).parent
rows = list(csv.DictReader(open(src / "test.csv", encoding="utf-8")))
random.Random(20261222).shuffle(rows)
with open(here / "banking_items.jsonl", "w") as f:
    for r in rows[:100]:
        f.write(json.dumps({"text": r["text"], "label": r["category"]}) + "\n")
(here / "banking_labels.json").write_text(json.dumps(json.load(open(src / "categories.json")), indent=0))
