"""Cross-scroll fits and paired risk comparisons. No training on review annotations."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from ribbon.risk import risk, features
from ribbon.surface import read
from .atlas_inputs import BANDS
from .selection import expected_counts
from .community import CASES, NAMES, key
from .matched import inputs, errors


def fit(x, e, names):
    a = x.reshape(-1, len(names))
    y = (e.ravel() > 10).astype(float)
    mu = a.mean(0)
    std = a.std(0)
    std[std < 1e-6] = 1
    z = (a - mu) / std

    def objective(w):
        logits = z @ w[1:] + w[0]
        val = (np.logaddexp(0, logits) - y * logits).sum() + 5 * (w[1:] @ w[1:])
        d = expit(logits) - y
        return val, np.r_[d.sum(), z.T @ d + 10 * w[1:]]

    res = minimize(
        objective,
        np.zeros(len(names) + 1),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if not res.success:
        raise RuntimeError(res.message)
    model = dict(
        names=list(names),
        mean=mu.tolist(),
        scale=std.tolist(),
        weights=res.x[1:].tolist(),
        intercept=float(res.x[0]),
    )
    model["threshold"] = float(np.quantile(risk(model, names, x), 0.72))
    return model


def counts(e):
    return [e.size, int((e <= 3).sum()), int((e > 10).sum())]


def matched(e, priority, keep):
    values = [
        expected_counts(err, p, int(m.sum()))
        for err, p, m in zip(
            e.reshape(-1, e.shape[-1]),
            priority.reshape(-1, e.shape[-1]),
            keep.reshape(-1, e.shape[-1]),
        )
    ]
    return np.array(values).reshape(len(e), -1, 3).sum(1)


def evaluate(data, models):
    keep = data["keep"]
    support = data["support"]
    result = {}
    paired = {}
    for j, method in enumerate(("front", "roll")):
        x = data["x"][:, j]
        e = data["e"][:, j]
        item = dict(raw=counts(e))
        if j == 0:
            paired["checked"] = matched(e, keep.astype(float), keep)
            paired["support"] = matched(e, support, keep)
            item.update(
                checked=counts(e[keep]), support=paired["support"].sum(0).tolist()
            )
        for name, m in models.items():
            names = data["names"][: len(m["names"])]
            pr = risk(m, names, x[..., : len(names)])
            selected = pr <= m["threshold"]
            mm = matched(e, -pr, keep)
            if j == 0:
                paired[name] = mm
            item[name] = dict(
                matched=mm.sum(0).tolist(),
                threshold=counts(e[selected]),
                threshold_uniform=matched(e, np.zeros_like(e), selected)
                .sum(0)
                .tolist(),
                matched_uniform=matched(e, np.zeros_like(e), keep).sum(0).tolist(),
            )
        result[method] = item
    return result, paired


def external(model, root, recto):
    results = {}
    for o, r, c in CASES:
        if "PHerc" + o in BANDS:
            continue
        mesh = read(root / NAMES[o])
        for sign in (1, -1):
            k = key(o, r, c, sign)
            ref, rr, cc, valid = inputs(mesh, r, c, sign, o)
            g = np.load(recto / k / "recto.npy")[::4, ::4]
            np.testing.assert_allclose(g[:3], ref[:3])
            names, x = features(g)
            pred = risk(model, names, x)
            err = errors(g[3:], mesh, rr, cc, valid)
            results.setdefault(o, []).append((pred, err, valid))
    totals = {}
    for obj, items in results.items():
        p, e, valid = map(np.stack, zip(*items))
        threshold = np.quantile(p[valid], 0.72)
        keep = valid & (p <= threshold)
        uniform = sum(
            expected_counts(row[v], np.zeros(v.sum()), int(k.sum()))
            for ee, vv, kk in zip(e, valid, keep)
            for row, v, k in zip(ee, vv, kk)
        )
        totals[obj] = dict(
            raw=counts(e[valid]),
            ranked=counts(e[keep]),
            uniform=uniform.tolist(),
            source_threshold=counts(e[valid & (p <= model["threshold"])]),
        )
    return totals


def run(folder, out, community=None):
    data = {obj: dict(np.load(folder / (obj + ".npz"))) for obj in BANDS}
    out.mkdir(exist_ok=False, parents=True)
    tot = {}
    for obj, test in data.items():
        other = next(k for k in BANDS if k != obj)
        train = data[other]
        models = {}
        for variant, n in [("geom", int(train["n_geo"])), ("m7", len(train["names"]))]:
            model = fit(
                train["x"][:, 0, :, :, :n], train["e"][:, 0], train["names"][:n]
            )
            model.update(training=[other], variant=variant)
            models[variant] = model
            (out / (other + "-" + variant + ".json")).write_text(
                json.dumps(model, indent=2) + "\n"
            )
        metrics, paired = evaluate(test, models)
        tot[obj] = metrics
        np.savez(out / (obj + "-pairs.npz"), ids=test["ids"], **paired)
        print(obj, metrics["front"], flush=True)
    for variant, n in [("geom", int(train["n_geo"])), ("m7", len(train["names"]))]:
        x = np.concatenate([d["x"][:, 0, :, :, :n] for d in data.values()])
        e = np.concatenate([d["e"][:, 0] for d in data.values()])
        model = fit(x, e, train["names"][:n])
        model.update(training=list(BANDS), variant=variant)
        (out / ("both-" + variant + ".json")).write_text(
            json.dumps(model, indent=2) + "\n"
        )
        if variant == "geom" and community:
            tot["recto"] = external(model, *community)
    (out / "scores.json").write_text(json.dumps(tot, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--community", nargs=2, type=Path, metavar=("INPUTS", "RECTO"))
    run(**vars(ap.parse_args()))
