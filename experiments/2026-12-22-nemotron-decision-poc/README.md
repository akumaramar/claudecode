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

For the model comparison (llama.cpp build b13598), put the Q4_K_M files of Nemotron 3.5
Decision (dbirks) and Ministral 3 8B Instruct (mistralai) in one folder as
`nemotron.gguf` and `ministral.gguf`, then:

```sh
uv run --no-project --with-requirements requirements.txt python prepare_shortlist.py DATA
./run_all.sh LLAMA_SERVER MODEL_DIR   # over an hour on 4 CPU cores
python3 report.py
```

The main test uses the 10 most confusable options per query. It was cut from 77 for
run time, before any accuracy results from the full run were seen.

`banking_items.jsonl` and `banking_labels.json` come from Banking77 by PolyAI (CC BY 4.0).
`guard_items.jsonl` was written for this test.

## Findings

- TF-IDF with logistic regression: 94 of 100 correct, median 2.61 ms (`baseline_tfidf.log`).
- Nemotron 3.5 Decision against Ministral 3 8B: run in progress. Files in `results/` are partial snapshots until this line changes.

Full write-up: [evaluation report](https://claude.ai/artifact/683GGSb3HfEozWSWkTEcfS) (private link).
