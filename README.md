# Experiments

One repo for all my experiment work. Each experiment is a self-contained folder
under `experiments/`, with its own code, dependencies and notes.

## Start an experiment

```sh
./scripts/new my-idea
```

This copies `template/` to `experiments/YYYY-MM-DD-my-idea/`. Write down the
question in its README, then build whatever answers it, in any language.

## List experiments

```sh
./scripts/list
```

Shows each experiment with its status: `active`, `done` or `abandoned`, taken
from the `Status:` line in its README.

## Layout

| Path | Purpose |
| --- | --- |
| `experiments/` | One dated folder per experiment |
| `template/` | Starting point copied into each new experiment |
| `scripts/` | Repo helpers |
