"""Classic supervised baseline: TF-IDF + logistic regression trained on the 10,003 Banking77 training rows."""
import csv, json, sys, time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
here = Path(__file__).parent
train = list(csv.DictReader(open(Path(sys.argv[1]) / "train.csv", encoding="utf-8")))
test = [json.loads(l) for l in open(here / "banking_items.jsonl")]
m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=2000))
t = time.perf_counter(); m.fit([r["text"] for r in train], [r["category"] for r in train]); fit = time.perf_counter() - t
lat, ok = [], 0
for x in test:
    t = time.perf_counter(); p = m.predict([x["text"]])[0]; lat.append((time.perf_counter() - t) * 1000); ok += p == x["label"]
print(json.dumps({"system": "tfidf_logreg", "n": len(test), "correct": int(ok), "train_seconds": round(fit, 1), "median_ms": round(sorted(lat)[len(lat) // 2], 2)}))
