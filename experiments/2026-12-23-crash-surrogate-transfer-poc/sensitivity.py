"""Exploratory, after the result: does the learning rate explain it?

Usage: python sensitivity.py <vehicle> <raw.npz> <output .json>
Reports test error and error on the N training runs themselves, for several learning rates and update counts.
"""
import json
import sys

import jax
import numpy as np

import run

veh, raw, out = sys.argv[1:4]
data, cfg = run.load(raw), json.load(open("tuning.json"))["cfg"]
src = [v for v in run.VEH if v != veh]
S, U = (np.concatenate([data[v][i] for v in src]) for i in (0, 1))
G = np.concatenate([np.full(len(data[v][0]), i) for i, v in enumerate(src)])
W = np.concatenate([np.full(len(data[v][0]), 1 / len(data[v][0])) for v in src])
p0 = jax.vmap(lambda k: run.init(k, 3))(jax.random.split(jax.random.PRNGKey(0), 10))
pre = jax.jit(jax.vmap(lambda p: run.fit(p, S, G, U, W, cfg["lr_pre"], cfg["steps_pre"])))(p0)
f = jax.jit(jax.vmap(run.pred, (0, None, None)))
fit_src = np.mean([run.score(np.asarray(x), U, S)[0] for x in f(pre, S, G)])
print("pretraining fit on its own two vehicles %.2f%%" % fit_src)
pre = {"net": pre["net"], "emb": pre["emb"].at[:, 2].set(pre["emb"][:, :2].mean(1))}
s, u = data[veh]
rows = []
for n in (1, 2, 3, 5):
    idx = np.stack([np.sort(np.random.default_rng([n, d]).choice(len(s), n, False)) for d in range(10)])
    gos = {st: jax.jit(jax.vmap(lambda p, a, b, lr, st=st: run.fit(p, a, np.full(n, 2), b, np.ones(n), lr, st),
                                (0, 0, 0, None))) for st in (500, 2000)}
    for m, p, st in ((m, p, st) for m, p in (("pretrained", pre), ("scratch", p0)) for st in (500, 2000)):
        go = gos[st]
        for lr in (1e-4, 3e-4, 1e-3, 3e-3):
            up = np.asarray(f(go(p, s[idx], u[idx], lr), s, np.full(len(s), 2)))
            te = [np.setdiff1d(np.arange(len(s)), i) for i in idx]
            a = np.mean([run.score(up[d][te[d]], u[te[d]], s[te[d]])[0] for d in range(10)])
            b = np.mean([run.score(up[d][idx[d]], u[idx[d]], s[idx[d]])[0] for d in range(10)])
            rows.append(dict(target=veh, n=n, method=m, steps=st, lr=lr, test=float(a), train=float(b)))
            print(f"{veh} N={n} {m:10s} steps={st} lr={lr:g} test {a:6.2f}% train {b:6.2f}%", flush=True)
json.dump(dict(pretrain_fit=float(fit_src), rows=rows), open(out, "w"), indent=0)
