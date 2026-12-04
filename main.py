#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
visits within 30 days.

Method (RESEARCH.md section 8): a 20-feature logistic regression fitted on
the 12 public practice snapshots (standardised features, L2 = 1.0,
full-batch gradient descent, 600 iterations, lr = 0.5; weights live in
weights.json next to this file). Per snapshot: score every eligible game
(visits < 25,000), keep the ones with P >= 0.20 (at most 10, likeliest
first), and answer [] when the top-5 probability mass is below 1.7 — the
signature of a week where nothing breaks out.

Deterministic: no randomness, no wall-clock, no network. Python 3.13
standard library only.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _nz_days(dv):
    return [(i, x) for i, x in enumerate(dv) if x > 0]


def _level(dv, mode):
    nz = [x for x in dv if x > 0]
    last = nz[-3:] if len(nz) >= 3 else nz
    if not last:
        return 0.0
    if mode == "min3":
        return min(last)
    if mode == "geo3":
        return math.exp(sum(math.log(x) for x in last) / len(last))
    raise ValueError(mode)


def _slope(g, mode, fit_n=10):
    """Log-linear slope over nonzero days only (fitting over zero days is
    the bug of RESEARCH 7.2: a 0 -> 2500 jump looks like explosive
    growth). Theil-Sen = median of all pairwise slopes; OLS = least
    squares. Returns None when fewer than 4 nonzero days exist."""
    nz = _nz_days(g["daily_visits"])
    if len(nz) < 4:
        return None
    pts = nz[-fit_n:]
    xs = [i for i, _ in pts]
    ys = [math.log(x) for _, x in pts]
    if mode == "ols":
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        return (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
                if den else 0.0)
    if mode == "theil":
        sl = []
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                if xs[b] != xs[a]:
                    sl.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
        return statistics.median(sl) if sl else 0.0
    raise ValueError(mode)


def _project3(g, r_cap=1.15, r_floor=0.97, new_r=1.10):
    """Robust 30-day projection: level = min of the last 3 nonzero days
    (immune to a one-day spike), growth = Theil-Sen slope clamped to
    [0.97, 1.15] per day. New launches (<= 3 nonzero days) use the mean
    level and r = 1.10."""
    dv = g["daily_visits"]
    v = g["visits"]
    nz = [x for x in dv if x > 0]
    if len(nz) <= 3:
        level = sum(nz) / len(nz) if nz else 0.0
        r = new_r
    else:
        level = _level(dv, "min3")
        s = _slope(g, "theil")
        r = min(max(math.exp(s), r_floor), r_cap) if s is not None else 1.0
    if level <= 0:
        return 0.0
    return v + level * sum(r ** k for k in range(1, 31))


def build_features(g):
    """The 20 features of RESEARCH section 8.2, in weights.json order."""
    dv = g["daily_visits"]
    v = g["visits"]
    nz = [x for x in dv if x > 0]
    n_nz = len(nz)
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0
    prev3 = sum(dv[-6:-3]) / 3.0
    need_daily = (100000 - v) / 30.0
    lev_min3 = _level(dv, "min3")
    lev_geo3 = _level(dv, "geo3")
    s_theil = _slope(g, "theil")
    s_ols = _slope(g, "ols")
    med_nz = statistics.median(nz) if nz else 0
    spike = (max(dv) / max(med_nz, 1)) if nz else 0
    inc = 0
    tot = 0
    for a, b in zip(dv, dv[1:]):
        if b > 0 and a > 0:
            tot += 1
            if b > a:
                inc += 1
    last_vs = dv[-1] / max(lev_min3, 1)
    first_nz = next((i for i, x in enumerate(dv) if x > 0), 14)
    fav = g.get("favorites", 0) / max(v, 1)
    return {
        "log_lev_min3": math.log(max(lev_min3, 1)),
        "theil": s_theil if s_theil is not None else 0.0,
        "g37": math.log(max(last3 / max(first7, 1.0), 0.05)),
        "g77": math.log(max(last7 / max(first7, 1.0), 0.05)),
        "log_spike": math.log(max(spike, 1.0)),
        "log_fav": math.log(max(fav, 0.002)),
        "sess": g.get("avg_session_min", 0),
        "log_age": math.log(max(g.get("days_since_release", 1), 1)),
        "log_v": math.log(max(v, 1)),
        "cover": math.log(max(last3 / max(need_daily, 1e-9), 0.01)),
        "inc_frac": inc / max(tot, 1),
        "n_nz": n_nz,
        "first_nz": first_nz,
        "last_vs": math.log(max(last_vs, 0.05)),
        "log_proj": math.log(max(_project3(g), 1)),
        "ols": s_ols if s_ols is not None else 0.0,
        "g33": math.log(max(last3 / max(prev3, 1.0), 0.05)),
        "log_lev_geo3": math.log(max(lev_geo3, 1)),
        "log_last": math.log(max(dv[-1], 1)),
        "log_need": math.log(max(need_daily, 1)),
    }


def load_weights():
    with open(os.path.join(HERE, "weights.json"), "r") as fh:
        w = json.load(fh)
    return w


def predict_proba(g, w):
    """P(breakout) for one eligible game. Games with no nonzero day get
    P = 0: nothing in the snapshot can speak for them."""
    # Tolerate a game without daily_visits (the schema already varies:
    # ex1 drops creator and shortens the series): it scores P = 0
    # instead of crashing the whole case on a KeyError.
    dv = g.get("daily_visits") or []
    if not dv or not any(x > 0 for x in dv):
        return 0.0
    feats = build_features(g)
    z = w["intercept"]
    for name, wi, mu, sd in zip(w["features"], w["weights"], w["mu"], w["sd"]):
        z += wi * (feats[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap, w):
    """RESEARCH section 8.1 pipeline. Returns the ranked id list."""
    scored = []
    for g in snap.get("games", []):
        if g["visits"] >= 25000:
            continue
        scored.append((g["id"], predict_proba(g, w)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    if len(scored) >= 5:
        top5 = sum(p for _, p in scored[:5])
        if top5 < w["gate"]:
            return []
    return [gid for gid, p in scored[:10] if p >= w["tau"]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    w = load_weights()
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        case_id = fn[:-3]
        with open(os.path.join(in_dir, fn), "r") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, w)
        out_path = os.path.join(out_dir, case_id + ".out")
        with open(out_path, "w") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
