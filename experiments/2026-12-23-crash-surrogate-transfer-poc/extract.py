"""Reduce the LS-DYNA binout files to one whole-vehicle velocity history per run.

Usage: python extract.py <folder holding CrashEstimation/> <output .npz>
"""
import glob
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from lasso.dyna import Binout


def one(folder):
    b = Binout(f"{folder}/binout*")
    t = np.asarray(b.read("glstat", "time"), float)
    v = np.stack([np.asarray(b.read("glstat", f"global_{a}_velocity"), float) for a in "xyz"], 1)
    ke = np.asarray(b.read("glstat", "kinetic_energy"), float)
    te = np.asarray(b.read("glstat", "total_energy"), float)
    hg = np.asarray(b.read("glstat", "hourglass_energy"), float)
    tw = np.asarray(b.read("rwforc", "forces", "time"), float)
    f = np.asarray(b.read("rwforc", "forces", "normal_force"), float)
    f = f.reshape(len(tw), -1)
    return Path(folder).parent.name, int(re.search(r"(\d+)kmph", folder)[1]), t, v, ke, te, hg, tw, f


if __name__ == "__main__":
    folders = sorted(glob.glob(f"{sys.argv[1]}/CrashEstimation/*/Baseline_*kmph"))
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one, folders))
    out = {}
    for name, kmh, t, v, ke, te, hg, tw, f in rows:
        k = f"{name}|{kmh}"
        for n, a in dict(t=t, v=v, ke=ke, te=te, hg=hg, tw=tw, f=f).items():
            out[f"{k}|{n}"] = a
        print(k, "n", len(t), "tend %.4g" % t[-1], "dt %.3g" % (t[1] - t[0]), "v0", np.round(v[0], 1),
              "vend", np.round(v[-1], 1), "KE0 %.4g" % ke[0], "TE drift %.3f" % (te[-1] / te[0] - 1),
              "wall", f.shape, "Fmax", np.round(f.max(0)[:3], 0), "t_contact %.4g" % tw[np.argmax(f[:, np.argmax(f.max(0))] > 0.01 * f.max())])
    np.savez_compressed(sys.argv[2], **out)
