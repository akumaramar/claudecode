# crash-surrogate-transfer-poc

Status: done
Created: 2026-12-23

Question: Mistral's Crashtral (arXiv 2612.04257) claims that a model trained on several
vehicles needs far fewer simulations for a new one. Its weights are not released, so this is
a small stand-in: does the same idea hold on 47 public LS-DYNA frontal crash runs?
**This does not test Crashtral itself.**

## Plan (written and committed before any model was trained)

Data: [holen/Finite_element_crash_data](https://huggingface.co/datasets/holen/Finite_element_crash_data)
(Apache 2.0): three vehicles into a rigid wall at 30 to 80 km/h. Only the impact speed varies.

Excluded after inspecting the files, before modelling:

- ADAS "62 km/h" and Yaris "54 km/h": identical to the 60 and 56 km/h runs.
- Yaris 76 km/h: stopped at 66 ms with a 5.5 times energy error.
- Kept but flagged: 5 of 7 Silverado runs gain more than 10% energy.

Target: whole vehicle forward velocity over the first 84 ms after contact, integrated to
displacement (planned as 90 ms; the slowest Silverado run is too short for that).
Speeds are taken from the files, not the folder names.

Methods, all given the same N runs of the new vehicle and tested on its other runs:

1. **Pretrained:** a small network trained on the other two vehicles, then fine-tuned.
2. **Scratch:** the same network and number of updates, from random weights.
3. **Interpolation:** straight line interpolation between the N runs, no learning.

Silverado is used only to choose learning rates and update count. Yaris and ADAS are the test
vehicles, run once with those settings. N = 1, 2, 3, 5, 8, with 10 random draws of the N runs.
Error: relative L2 error of the displacement history, averaged over test runs then draws.

Pass marks, each needed on both test vehicles:

1. Transfer: at N = 2, pretrained error is at least 30% below scratch.
2. Data saving: pretrained reaches 4% error with at most half the runs scratch needs.
3. Practical value: pretrained beats interpolation at N = 2 and at N = 3.

## Result: all three pass marks missed

Mean displacement error over 10 draws; every method had the same N runs.

| Vehicle | N | Pretrained | Scratch | Interpolation |
|---|---|---|---|---|
| ADAS | 1 | 8.74% | 32.51% | 5.41% |
| ADAS | 2 | 7.77% | 3.94% | 3.65% |
| ADAS | 3 | 6.56% | 2.60% | 3.35% |
| ADAS | 5 | 3.43% | 1.58% | 1.87% |
| ADAS | 8 | 0.84% | 0.72% | 1.00% |
| Yaris | 1 | 13.03% | 45.53% | 3.89% |
| Yaris | 2 | 9.87% | 6.13% | 2.14% |
| Yaris | 3 | 7.88% | 4.92% | 2.44% |
| Yaris | 5 | 5.35% | 2.25% | 1.09% |
| Yaris | 8 | 1.02% | 1.05% | 0.93% |

With no runs of the new vehicle, the pretrained network is off by 16.54% (ADAS) and 11.14% (Yaris).

- Pretraining helped only with a single run of the new vehicle, where interpolation was better still.
  From two to five runs it did worse than starting from scratch.
- 4% error: pretrained needed 5 runs (ADAS) and 8 (Yaris); scratch needed 2 and 5.
- `sensitivity.py` (exploratory, after the result) tried three learning rates. None reversed this.

What this does not show: anything about Crashtral's own accuracy. Two source vehicles, one varying
input and a network with about 9,500 weights are far below its 8 vehicles, 40,000 runs and 29 million
to 1.5 billion parameters. The paper itself reports that sharing one model across vehicles hurts at its
smallest size. With only speed varying, the problem also suits interpolation.

## Run it

Download `CrashEstimation.zip` (1.1 GB) from the dataset page and unzip it into `data/`. Then:

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python extract.py data data/raw.npz | tee extract.log
    .venv/bin/python run.py tune data/raw.npz tuning.json
    .venv/bin/python run.py ADAS_Small_Vehicle data/raw.npz results_ADAS_Small_Vehicle.json
    .venv/bin/python run.py Toyota_Yaris_Coarse data/raw.npz results_Toyota_Yaris_Coarse.json
    .venv/bin/python sensitivity.py Toyota_Yaris_Coarse data/raw.npz sensitivity_Toyota_Yaris_Coarse.json

About 3 minutes per vehicle on 4 CPU cores, 7 minutes for tuning.
