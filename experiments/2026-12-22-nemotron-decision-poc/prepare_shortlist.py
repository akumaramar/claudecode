"""Give each banking item the 10 labels the TF-IDF classifier finds most likely (true label forced in), shuffled with a fixed seed."""
import csv, json, random, sys
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
here = Path(__file__).parent
train = list(csv.DictReader(open(Path(sys.argv[1]) / "train.csv", encoding="utf-8")))
items = [json.loads(l) for l in open(here / "banking_items.jsonl")]
m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=2000))
m.fit([r["text"] for r in train], [r["category"] for r in train])
rng, forced = random.Random(20261222), 0
with open(here / "shortlist_items.jsonl", "w") as f:
    for x, p in zip(items, m.predict_proba([x["text"] for x in items])):
        opts = [m.classes_[i] for i in p.argsort()[::-1][:10]]
        if x["label"] not in opts: opts[-1] = x["label"]; forced += 1
        rng.shuffle(opts)
        f.write(json.dumps({**x, "options": opts}) + "\n")
print("true label forced into the shortlist for", forced, "of", len(items), "items")
