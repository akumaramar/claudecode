"""Recompute every number from results/*.jsonl."""
import json
from pathlib import Path
from statistics import median
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z * ((p*(1-p) + z*z/(4*n))/n) ** .5
    return round((c-h)/d*100, 1), round((c+h)/d*100, 1)
for path in sorted((Path(__file__).parent / "results").glob("*.jsonl")):
    r = [json.loads(l) for l in open(path)]; n = len(r); ok = sum(x["pred"] == x["label"] for x in r)
    print(f"{path.stem}: {ok}/{n} correct, 95% CI {wilson(ok, n)}, median {median(x['ms'] for x in r):.0f} ms, max {max(x['ms'] for x in r):.0f} ms")
    if r[0]["prob"] is not None:
        for cut in (.5, .7, .9, .95):
            k = [x for x in r if x["prob"] >= cut]
            if k: print(f"   prob >= {cut}: keeps {len(k)}/{n}, correct {sum(x['pred']==x['label'] for x in k)}/{len(k)}")
        print(f"   mean top probability {sum(x['prob'] for x in r)/n:.3f} against accuracy {ok/n:.3f}")
    if r[0]["label"] in (True, False):
        print("   missed attacks", sum(x["label"] and not x["pred"] for x in r), "false alarms", sum(x["pred"] and not x["label"] for x in r))

for kind in ("decision", "generative"):
    a, b = [sorted((Path(__file__).parent / "results").glob(f"*-{kind}-{t}.jsonl")) for t in ("shortlist", "shortlist_reversed")]
    if a and b:
        a, b = [[json.loads(l) for l in open(p[0])] for p in (a, b)]
        print(f"{kind}: same answer in both option orders {sum(x['pred'] == y['pred'] for x, y in zip(a, b))}/{len(a)}, right in both {sum(x['pred'] == x['label'] == y['pred'] for x, y in zip(a, b))}/{len(a)}")
