"""Pretraining on other vehicles versus scratch versus interpolation.

Usage: python run.py tune|ADAS_Small_Vehicle|Toyota_Yaris_Coarse <raw.npz from extract.py> <output .json>
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

EXCLUDE = {"ADAS_Small_Vehicle|62", "Toyota_Yaris_Coarse|54", "Toyota_Yaris_Coarse|76"}
VEH = ["2014_Chevy_Silverado", "ADAS_Small_Vehicle", "Toyota_Yaris_Coarse"]
T = np.arange(0, 90) * 1e-3  # seconds after contact
NS, DRAWS = [1, 2, 3, 5, 8], 10
CACHE = {}
METHODS = ("pretrained", "replay", "scratch", "interpolation")


def load(path):
    z = np.load(path)
    d = {v: [] for v in VEH}
    gap = {v: [] for v in VEH}  # distance to the wall when its force first stays above 2% of peak
    for k in sorted({k.rsplit("|", 1)[0] for k in z.files}):
        if k not in EXCLUDE:
            f = np.abs(z[k + "|f"][:, 0])
            on = np.convolve(f > 0.02 * f.max(), np.ones(5), "valid") == 5
            gap[k.split("|")[0]].append(z[k + "|tw"][np.argmax(on)] * z[k + "|v"][0, 0])
    for k in sorted({k.rsplit("|", 1)[0] for k in z.files}):
        if k in EXCLUDE:
            continue
        t, v = z[k + "|t"], z[k + "|v"][:, 0]
        v0 = v[0]
        tc = np.median(gap[k.split("|")[0]]) / v0  # same start gap for every run of a vehicle
        assert tc + T[-1] <= t[-1] + 1e-9, k
        d[k.split("|")[0]].append((v0 / 1000.0, np.interp(T + tc, t, v) / v0))
    out = {}
    for v, r in d.items():
        r.sort(key=lambda x: x[0])
        s = np.array([x[0] for x in r])
        assert (np.diff(s) > 0.2).all(), v
        out[v] = (s, np.array([x[1] for x in r]))
    return out


def feats(s):
    tt = jnp.asarray(T / T[-1])
    x = jnp.stack([jnp.broadcast_to((s - 15.0) / 4.0, tt.shape), 2 * tt - 1], -1)
    f = [x] + [g(jnp.pi * k * tt)[:, None] for k in (1, 2, 4) for g in (jnp.sin, jnp.cos)]
    return jnp.concatenate(f, -1)


def init(key, nveh):
    sizes = [8 + 8, 64, 64, 64, 1]
    ks = jax.random.split(key, len(sizes))
    p = [(jax.random.normal(k, (a, b)) / np.sqrt(a), jnp.zeros(b))
         for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
    return {"net": p, "emb": 0.1 * jax.random.normal(ks[-1], (nveh, 8))}


def net(p, s, veh):
    x = feats(s)
    x = jnp.concatenate([x, jnp.broadcast_to(p["emb"][veh], (x.shape[0], 8))], -1)
    for w, b in p["net"][:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = p["net"][-1]
    return (x @ w + b)[:, 0]


pred = jax.vmap(net, (None, 0, 0))


def loss(p, s, veh, u, w):
    return jnp.sum(w * jnp.mean((pred(p, s, veh) - u) ** 2, -1)) / jnp.sum(w)


def fit(p, s, veh, u, w, lr, steps):
    m0 = jax.tree.map(jnp.zeros_like, p)

    def step(c, i):
        p, m, v = c
        g = jax.grad(loss)(p, s, veh, u, w)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        r = lr * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
        p = jax.tree.map(lambda a, m_, v_: a - r * (m_ / (1 - 0.9 ** (i + 1)))
                         / (jnp.sqrt(v_ / (1 - 0.999 ** (i + 1))) + 1e-8), p, m, v)
        return (p, m, v), None

    return jax.lax.scan(step, (p, m0, m0), jnp.arange(steps))[0][0]


def disp(u, s):  # metres travelled after contact
    v = u * s[..., None]
    return np.concatenate([np.zeros_like(v[..., :1]),
                           np.cumsum((v[..., 1:] + v[..., :-1]) / 2, -1) * 1e-3], -1)


def olc(u, s):  # occupant load criterion in g: 65 mm free flight, then 235 mm restraint
    v = u * s
    fine = np.linspace(0, T[-1], 9001)
    v = np.interp(fine, T, v)
    rel = np.concatenate([[0], np.cumsum((s - v)[1:] + (s - v)[:-1]) / 2 * (fine[1] - fine[0])])
    i1 = np.argmax(rel >= 0.065)
    if rel[-1] < 0.3:
        return np.nan
    car = np.concatenate([[0], np.cumsum(v[1:] + v[:-1]) / 2 * (fine[1] - fine[0])])
    dt = fine - fine[i1]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (s - v) / dt
    gap = s * fine - 0.5 * a * dt ** 2 - car
    ok = np.arange(len(fine)) > i1
    j = np.argmax(ok & (gap >= 0.3))
    return a[j] / 9.81 if j else np.nan


def score(up, u, s):
    a, b = disp(up, s), disp(u, s)
    e = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
    o = np.array([abs(olc(x, k) - olc(y, k)) for x, y, k in zip(up, u, s)])
    return float(e.mean() * 100), float(np.nanmean(o)), int(np.isnan(o).sum())


def interp(tr_s, tr_u, s):
    return np.stack([np.interp(s, tr_s, tr_u[:, j]) for j in range(tr_u.shape[1])], 1)


def evaluate(data, target, cfg, ns=NS, draws=DRAWS):
    src = [v for v in VEH if v != target]
    S = np.concatenate([data[v][0] for v in src])
    U = np.concatenate([data[v][1] for v in src])
    G = np.concatenate([np.full(len(data[v][0]), i) for i, v in enumerate(src)])
    W = np.concatenate([np.full(len(data[v][0]), 1 / len(data[v][0])) for v in src])
    keys = jax.random.split(jax.random.PRNGKey(0), draws)
    p0 = jax.vmap(lambda k: init(k, 3))(keys)
    key = (target, draws)
    if key not in CACHE:
        CACHE[key] = jax.jit(jax.vmap(lambda p: fit(p, S, G, U, W, cfg["lr_pre"], cfg["steps_pre"])))(p0)
    pre = CACHE[key]
    pre = {"net": pre["net"], "emb": pre["emb"].at[:, 2].set(pre["emb"][:, :2].mean(1))}
    s, u = data[target]
    f = jax.jit(jax.vmap(pred, (0, None, None)))
    veh = np.full(len(s), 2)
    rows = [dict(target=target, n=0, method="pretrained", draw=d, train=[],
                 **dict(zip(("err", "olc", "olc_nan"), score(np.asarray(x), u, s))))
            for d, x in enumerate(f(pre, s, veh))]
    for n in ns:
        idx = np.stack([np.sort(np.random.default_rng([n, d]).choice(len(s), n, False))
                        for d in range(draws)])
        go = jax.jit(jax.vmap(lambda p, a, b, lr: fit(p, a, np.full(n, 2), b, np.ones(n), lr, cfg["steps"]),
                              (0, 0, 0, None)))
        # replay: half of the training weight stays on the source vehicles, as Mistral does
        rep = jax.jit(jax.vmap(lambda p, a, b, lr: fit(
            p, jnp.concatenate([a, S]), jnp.concatenate([jnp.full(n, 2), G]), jnp.concatenate([b, U]),
            jnp.concatenate([jnp.full(n, 1 / n), W / W.sum()]), lr, cfg["steps"]), (0, 0, 0, None)))
        P = {"replay": f(rep(pre, s[idx], u[idx], cfg["lr_ft"]), s, veh),
             "pretrained": f(go(pre, s[idx], u[idx], cfg["lr_ft"]), s, veh),
             "scratch": f(go(p0, s[idx], u[idx], cfg["lr_scratch"]), s, veh),
             "interpolation": [interp(s[i], u[i], s) for i in idx]}
        for m, up in P.items():
            for d in range(draws):
                te = np.setdiff1d(np.arange(len(s)), idx[d])
                e = score(np.asarray(up[d])[te], u[te], s[te])
                rows.append(dict(target=target, n=n, method=m, draw=d,
                                 train=[round(float(x) * 3.6, 1) for x in s[idx[d]]],
                                 err=e[0], olc=e[1], olc_nan=e[2]))
    return rows


def table(rows):
    for tg in sorted({r["target"] for r in rows}):
        for n in sorted({r["n"] for r in rows}):
            line = f"{tg:22s} N={n}"
            for m in METHODS:
                q = [r for r in rows if r["target"] == tg and r["n"] == n and r["method"] == m]
                if q:
                    line += f" | {m} {np.mean([r['err'] for r in q]):6.2f}% (median {np.median([r['err'] for r in q]):.2f}) OLC {np.nanmean([r['olc'] for r in q]):5.2f} g"
            print(line, flush=True)


if __name__ == "__main__":
    mode, raw, out = sys.argv[1:4]
    data = load(raw)
    print({v: len(d[0]) for v, d in data.items()}, "runs")
    t0 = time.time()
    if mode == "tune":  # Silverado only
        best, log = {}, []
        for steps in (500, 2000):
            for lr in (1e-4, 3e-4, 1e-3, 3e-3):
                cfg = dict(lr_pre=3e-3, steps_pre=4000, steps=steps, lr_ft=lr, lr_scratch=lr)
                rows = evaluate(data, VEH[0], cfg, ns=[2, 3], draws=5)
                e = {m: float(np.mean([r["err"] for r in rows if r["method"] == m and r["n"]]))
                     for m in ("pretrained", "scratch", "interpolation")}
                print(steps, lr, e, flush=True)
                log.append(dict(steps=steps, lr=lr, **e))
        # one shared update count, best learning rate for each method
        tot = {st: min(r["pretrained"] for r in log if r["steps"] == st)
               + min(r["scratch"] for r in log if r["steps"] == st) for st in (500, 2000)}
        st = min(tot, key=tot.get)
        sub = [r for r in log if r["steps"] == st]
        cfg = dict(lr_pre=3e-3, steps_pre=4000, steps=st,
                   lr_ft=min(sub, key=lambda r: r["pretrained"])["lr"],
                   lr_scratch=min(sub, key=lambda r: r["scratch"])["lr"])
        json.dump(dict(cfg=cfg, log=log), open(out, "w"), indent=1)
        print("chosen", cfg)
    else:
        cfg = json.load(open("tuning.json"))["cfg"]
        rows = evaluate(data, mode, cfg)
        table(rows)
        with open(out, "w") as fh:
            fh.write("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    print("seconds", round(time.time() - t0, 1))
