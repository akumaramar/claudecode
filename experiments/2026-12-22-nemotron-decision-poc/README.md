# nemotron-decision-poc

Status: active
Started: 2026-12-22

## Question

On the same hardware, does NVIDIA Nemotron 3.5 Decision 8B match a text generating
model of similar size on accuracy, answer several times faster, and give
probabilities that identify which answers to escalate?

## How to run

`DATA` is the `banking_data` folder of a clone of
https://github.com/PolyAI-LDN/task-specific-datasets.

```sh
python3 prepare.py DATA
uv run --no-project --with-requirements requirements.txt python baseline_tfidf.py DATA
```

`run.py` queries a llama.cpp server (build b13263 or later) and `report.py` summarises
the results. Neither has been used against a model yet.

`banking_items.jsonl` and `banking_labels.json` come from Banking77 by PolyAI (CC BY 4.0).
`guard_items.jsonl` was written for this test.

## Findings

- TF-IDF with logistic regression: 94 of 100 correct, median 2.61 ms (`baseline_tfidf.log`).
- Nemotron 3.5 Decision: not run yet. The weights download from us.aws.cdn.hf.co.

Full write-up: [evaluation report](https://claude.ai/artifact/683GGSb3HfEozWSWkTEcfS) (private link).
