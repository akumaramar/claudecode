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

Target: whole vehicle forward velocity over the first 90 ms after contact, integrated to
displacement.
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

## Amended plan (committed before the second run)

An independent check found a fault in the first run (kept in `first_run/`). Contact was taken as the
moment speed fell by 0.5%, but the Silverado runs contain a 2 to 3% speed jump near contact, so its
curves were misaligned by up to 10 ms. Changes:

- Contact is now start gap divided by impact speed. The gap is one distance per vehicle, the median
  where the wall force first holds above 2% of its peak: 53, 21 and 89 mm. This was chosen by
  comparing gap consistency, not model error.
- The window is 89 ms after contact, the longest every run allows.
- Learning rate grid moved down one step, because the first run chose its lowest value.
- One extra method, **replay**: fine-tuning with half the training weight kept on the source vehicles,
  closer to Mistral's recipe. Exploratory, outside the pass marks.

Unchanged: vehicles, exclusions, draws, N values, main error and all three pass marks.
Occupant load criterion (OLC) error is also reported.

## Result (second run): all three pass marks still missed

Mean displacement error over 10 draws; every method had the same N runs.

| Vehicle | N | Pretrained | Replay | Scratch | Interpolation |
|---|---|---|---|---|---|
| ADAS | 1 | 6.06% | 4.85% | 31.30% | 4.86% |
| ADAS | 2 | 4.53% | 3.12% | 3.13% | 3.06% |
| ADAS | 3 | 3.02% | 2.68% | 3.24% | 2.88% |
| ADAS | 5 | 1.82% | 2.44% | 2.74% | 1.52% |
| ADAS | 8 | 1.02% | 2.02% | 1.64% | 0.82% |
| Yaris | 1 | 8.49% | 7.31% | 45.60% | 3.65% |
| Yaris | 2 | 6.83% | 6.30% | 6.69% | 2.08% |
| Yaris | 3 | 6.39% | 5.53% | 6.79% | 2.33% |
| Yaris | 5 | 2.84% | 3.40% | 3.58% | 1.03% |
| Yaris | 8 | 1.31% | 2.78% | 2.19% | 0.90% |

With no runs of the new vehicle the pretrained error is 13.23% (ADAS) and 11.29% (Yaris).

- Mark 1 missed: at N = 2 pretrained is 4.53% against 3.13%, and 6.83% against 6.69%.
- Mark 2 missed: 4% error needs 3 runs against 2 from scratch (ADAS), and 5 against 5 (Yaris).
- Mark 3 missed: interpolation has a lower mean error than pretrained at every N on both
  vehicles. The exploratory replay variant was slightly better than interpolation on ADAS at N = 1 and 3.
  On ADAS other learning rates also let pretrained beat interpolation at N = 3 and 5; on Yaris none did.
- Pretraining clearly helps with one run. From two to five runs, the order between pretrained and scratch
  depends on the settings (`sensitivity.py`). At N = 5, more updates or a higher learning rate put
  scratch ahead on Yaris; on ADAS pretrained stays ahead at the chosen rates and the two are nearly
  level at their best rates (0.83% against 0.76%). At N = 8 pretrained is ahead on both vehicles, at the
  one setting tested. So this is no reliable saving, not proof of harm.
- The second tuning again chose the lowest learning rate for pretrained, so its best may lie outside the grid.
- Means hide a wide spread between draws. Medians are in the logs.
- OLC error is mixed: on ADAS pretraining beats scratch at every N, and interpolation up to N = 5. On
  Yaris interpolation is best at every N. Runs with no OLC value
  (a quarter or more on Yaris, a few on ADAS) are dropped per method, so averages are not on identical runs.
- The first run said pretraining was worse than scratch from two to five runs. That conclusion was
  partly caused by the misaligned Silverado curves and is withdrawn.

What this does not show: anything about Crashtral's own accuracy. This uses 2 source vehicles with 23
or 31 runs, one varying input and about 9,500 weights, against 8 vehicles, 40,000 runs and up to 1.5
billion parameters. The paper reports successful adaptation even for its smallest, 29 million
parameter model, so this does not reproduce Mistral's saving. The tests are not
directly comparable: Mistral used 10 or more target runs and varied the design. Amount of source data and the fine-tuning
recipe are possible reasons; neither was tested. With only speed varying, the problem suits
interpolation.

## Run it

Download `CrashEstimation.zip` (1.1 GB) from the dataset page and unzip it into `data/`. Then:

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python extract.py data data/raw.npz | tee extract.log
    .venv/bin/python run.py tune data/raw.npz tuning.json
    .venv/bin/python run.py ADAS_Small_Vehicle data/raw.npz results_ADAS_Small_Vehicle.json
    .venv/bin/python run.py Toyota_Yaris_Coarse data/raw.npz results_Toyota_Yaris_Coarse.json
    .venv/bin/python sensitivity.py ADAS_Small_Vehicle data/raw.npz sensitivity_ADAS_Small_Vehicle.json
    .venv/bin/python sensitivity.py Toyota_Yaris_Coarse data/raw.npz sensitivity_Toyota_Yaris_Coarse.json

About 5 minutes per vehicle on 4 CPU cores, 6 minutes for tuning.

A clean rerun of extraction and both vehicles, from a fresh clone and environment, gave 420 identical
results. Tuning and sensitivity were not repeated.
