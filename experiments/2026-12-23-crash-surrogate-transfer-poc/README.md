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
displacement. Speeds are taken from the files, not the folder names.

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
