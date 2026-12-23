# crash-surrogate-transfer-poc

Status: active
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

## Run it

Download `CrashEstimation.zip` (1.1 GB) from the dataset page and unzip it into `data/`. Then:

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python extract.py data data/raw.npz | tee extract.log
    .venv/bin/python run.py tune data/raw.npz tuning.json
    .venv/bin/python run.py ADAS_Small_Vehicle data/raw.npz results_ADAS_Small_Vehicle.json
    .venv/bin/python run.py Toyota_Yaris_Coarse data/raw.npz results_Toyota_Yaris_Coarse.json
    .venv/bin/python sensitivity.py Toyota_Yaris_Coarse data/raw.npz sensitivity_Toyota_Yaris_Coarse.json

About 3 minutes per vehicle on 4 CPU cores, 7 minutes for tuning.
