# nemotron-decision-poc

Status: done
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

Run on 22 December 2026, 4 CPU cores, no GPU, both 8B models at 4 bits (Q4_K_M).

| Test | Nemotron 3.5 Decision | Ministral 3 8B | TF-IDF classifier |
| --- | --- | --- | --- |
| Banking, 10 options, 100 items | 98 correct, 9.7 s | 72 correct, 7.8 s | 94 correct, 2.6 ms (all 77 options) |
| Same, option order reversed | 97 correct, 9.6 s | 78 correct, 7.1 s | not applicable |
| Same answer in both orders | 99 of 100 | 82 of 100 | not applicable |
| Banking, 77 options, 8 items | 8 correct, 60.4 s | 7 correct, 5.4 s | |
| Prompt injection, 32 items | 30 correct, 4.9 s | 30 correct, 4.9 s | |

Times are medians per item.

- Accuracy pass mark met, probability pass mark met (94 of 95 correct at 0.9 or higher).
- Speed pass mark (3 times faster) missed: Nemotron was slower on this CPU. Ministral
  reused the cached start of its prompt; Nemotron reads the text before the options, so
  it could not.
- Banking77 is public and Nemotron may have trained on it. It matched several odd labels
  that a new reader would be unlikely to guess. On the 32 items written for this test the
  two models tied.
- One wrong answer had a probability of 0.998, so a cutoff does not catch every error.

`report.log` has the full summary. `rerun/` holds a clean restart of the first 12 items of
two tests for each model: all 48 answers were identical.

Full write-up: [evaluation report](https://claude.ai/artifact/683GGSb3HfEozWSWkTEcfS) (private link).
