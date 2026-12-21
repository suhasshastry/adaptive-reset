"""Prediction 3: local against global resets in a colony of copying cells.

This is a small controlled world written for this test, in the style of the
world of prediction 2. It is not Avida and it is not a neural network.

The colony
  A colony has N cells of two types. Each cell first spends `maturation` cycles
  growing up. Then it makes a product of L instructions again and again, one
  instruction per cycle. An error spoils the product in progress. A cell of age
  a, in a colony of age t, makes an error with probability
      p = min(p_max, p_base + alpha * a^gamma + beta * min(t, cap)^gamma).
  alpha * a^gamma   damage inside the cell. The two types have different alpha.
  beta * t^gamma    damage in structure the cells share. Replacing a cell does
                    not clear it. This is the link damage of the paper.

Resets
  Local reset   One cell is replaced by a newborn when it reaches its lifetime.
                With side-effect strength q, each other cell of the colony loses
                its product in progress with probability q.
  Global reset  The whole colony is rebuilt every T cycles. All cells are
                newborn, and the link damage is cleared. The colony first spends
                `develop` cycles in which no cell works.

Cost
  Cycles lost per cell per cycle: one minus the products made, divided by the
  products a healthy mature cell would have made. It is measured from output.

The pieces are measured apart, and the paper's equations put them together:
  each cell type alone (no link damage, never reset) gives its cost by age;
  cells that do not age, in a colony that does, give the link damage P_link(t).

Stage 1  Damage inside cells only, no side effects, no development cost.
  Local turnover, each type on its own best lifetime, against a global reset at
  the best interval, for colonies whose two types age at rates 1, 4, 16, and 64
  times apart.
Stage 2  The same colony with side effects of strength q.
Stage 3  Link damage on. Local turnover at the best lifetimes plus a global
  reset every T (Equation 7), against global resets alone, for link damage that
  keeps growing and for link damage that levels off.

Run:  python scripts/prediction3.py            full run
      python scripts/prediction3.py --quick    small run to check that everything works
"""
import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

P_BASE, GAMMA, P_MAX = 1e-4, 1.5, 0.2
NEVER = 1 << 60
TOL = 0.10            # a measured cost must be within this share of the predicted cost
CLOSE = 0.02          # predicted gaps smaller than this share are too close to call
SEED_CAL, SEED_TEST = 500, 1000


def healthy_rate(L):
    """Products per cycle of a mature cell whose error rate is p_base."""
    return P_BASE * (1 - P_BASE) ** L / (1 - (1 - P_BASE) ** L)


# -----------------------------
# The world
# -----------------------------
def run_colonies(alpha, maturation, lifetime, L, colonies, cycles, seed, beta=0.0, cap=None,
                 T=0, develop=0, q=0.0, stagger=False, burn_in=0, record=False):
    """Run `colonies` colonies for `cycles` cycles. alpha and lifetime have one value per cell.

    lifetime 0 means the cell is never replaced. T 0 means no global reset.
    Returns the products made after `burn_in`. With record, also the products made
    in each cycle and the mean harm a side effect would do in each cycle."""
    rng = np.random.default_rng(seed)
    alpha = np.asarray(alpha, float)
    N = alpha.size
    life = np.asarray(lifetime, np.int64)
    life = np.where(life > 0, life, NEVER)
    local = bool((life < NEVER).any())
    age = np.zeros((colonies, N), np.int64)
    if stagger:
        age = (rng.random((colonies, N)) * life).astype(np.int64)
    prog = np.zeros((colonies, N), np.int64)
    age_pow = np.arange(cycles + int(age.max()) + 2, dtype=float) ** GAMMA
    per_step = np.zeros(cycles) if record else None
    harm = np.zeros(cycles) if record else None
    made, clock = 0, 0
    for step in range(cycles):
        if T and clock == T:
            age[:] = 0
            prog[:] = 0
            clock = 0
        if clock >= develop:
            if local:
                due = age >= life
                if due.any():
                    age[due] = 0
                    prog[due] = 0
                    if q > 0:
                        rows, cols = np.nonzero(due)
                        hit = rng.random((rows.size, N)) < q
                        hit[np.arange(rows.size), cols] = False
                        spoiled = np.zeros((colonies, N), bool)
                        np.logical_or.at(spoiled, rows, hit)
                        prog[spoiled] = 0
            mature = age >= maturation
            link = beta * min(clock, cap if cap else clock) ** GAMMA
            p = np.minimum(P_MAX, P_BASE + alpha * age_pow[age] + link)
            err = mature & (rng.random((colonies, N)) < p)
            prog = np.where(err, 0, prog + mature)
            done = prog == L
            n_done = int(np.count_nonzero(done))
            prog[done] = 0
            age += 1
            if step >= burn_in:
                made += n_done
            if record:
                per_step[step] = n_done
                harm[step] = float((((1 - p) ** (-prog.astype(float)) - 1) / p).mean())
        clock += 1
    out = {"made": made}
    if record:
        out["per_step"], out["harm"] = per_step, harm
    return out


def work(job):
    out = run_colonies(**job["kw"])
    out["key"] = job["key"]
    return out


def run_jobs(jobs, workers):
    if workers <= 1:
        return {tuple(o["key"]): o for o in map(work, jobs)}
    with get_context("spawn").Pool(workers) as pool:
        return {tuple(o["key"]): o for o in pool.imap_unordered(work, jobs)}


# -----------------------------
# Calibration: the pieces, measured apart
# -----------------------------
def isotonic(y):
    """Least-squares non-decreasing fit (pool adjacent violators)."""
    vals, wts = [], []
    for v in y:
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2:] = [(vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w]
            wts[-2:] = [w]
    return np.repeat(vals, wts)


def type_curves(cal, n, L):
    """From n cells of one type, never reset and with no link damage.

    D[tau]     cycles lost in a life of tau cycles: growing up, errors above the
               healthy rate, and the product left unfinished. It equals the
               reset cost plus the integral of P to tau, so D[tau] / tau is
               Equation 3.
    harm[tau]  mean cycles a cell loses when a side effect spoils its product,
               averaged over a life of tau cycles."""
    ages = np.arange(1, cal["per_step"].size + 1)
    D = np.concatenate([[0.0], ages - np.cumsum(cal["per_step"]) / n / healthy_rate(L)])
    harm = np.concatenate([[0.0], np.cumsum(cal["harm"]) / ages])
    return D, harm


def link_curve(cal, n, L, maturation, bin_width=500):
    """P_link(t): cycles lost per cycle, at colony age t, by a mature cell that does not age."""
    per_step = cal["per_step"]
    edges = np.arange(maturation + L, per_step.size + 1, bin_width)
    mids = 0.5 * (edges[:-1] + edges[1:])
    loss = np.array([1 - per_step[a:b].mean() / n / healthy_rate(L) for a, b in zip(edges[:-1], edges[1:])])
    fit = np.maximum(isotonic(loss), 0.0)
    return np.interp(np.arange(per_step.size), mids, fit, left=fit[0], right=fit[-1])


# -----------------------------
# Predictions: the paper's equations applied to the pieces
# -----------------------------
def best_local(Df, Ds, harm_f, harm_s, cand, half, q):
    """Best lifetimes of the two types under local turnover, and the cost per cell per cycle.

    Without side effects each type follows Equation 5 on its own. With side
    effects, a reset of one cell also costs the products it spoils in the others."""
    gf, gs = Df[cand] / cand, Ds[cand] / cand
    rf, rs = 1.0 / cand, 1.0 / cand
    hits_f = q * ((half - 1) * rf[:, None] + half * rs[None, :])     # per cycle, on one cell of type f
    hits_s = q * (half * rf[:, None] + (half - 1) * rs[None, :])
    cost = 0.5 * (gf[:, None] + hits_f * harm_f[cand][:, None] + gs[None, :] + hits_s * harm_s[cand][None, :])
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return int(cand[i]), int(cand[j]), float(cost[i, j])


def global_cost(Df, Ds, T, develop=0, link_cum=None, maturation=0):
    """Equation 3 for the whole colony reset every T, with no local turnover."""
    T = np.asarray(T)
    link = 0.0 if link_cum is None else link_cum[T] - link_cum[np.minimum(T, develop + maturation)]
    return (develop + 0.5 * (Df[T - develop] + Ds[T - develop]) + link) / T


def hierarchy_cost(g_parts, working, link_cum, T, develop):
    """Equation 7: local turnover at cost g_parts, plus a global reset every T."""
    T = np.asarray(T)
    return (develop + (T - develop) * g_parts + working * (link_cum[T] - link_cum[develop])) / T


def mean_sem(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/pred3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()

    L, maturation, half = 50, 100, 4                     # 4 cells of each type
    alpha_fast, ratios, main_ratio = 5e-8, (1, 4, 16, 64), 16
    beta, develop, cap = 2.5e-10, 2000, 15000
    qs = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0)
    global_grid = (0.6, 0.8, 1.0, 1.25, 1.6)             # times the predicted best interval
    hier_grid = (0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)
    n_cal, max_age, max_T = 20000, 40000, 160000
    colonies, horizon, seeds = 200, 120000, a.seeds
    if a.quick:
        n_cal, colonies, horizon, seeds = 2000, 40, 60000, 2
        ratios, qs, global_grid, hier_grid = (1, 16), (0.0, 0.2, 1.0), (0.8, 1.0, 1.25), (0.5, 1.0, 2.0)

    t0 = time.time()
    rate0 = healthy_rate(L)
    N = 2 * half
    base = dict(maturation=maturation, L=L)
    print(f"Colony of {N} cells, {half} of each type. L {L}, maturation {maturation}, healthy loss "
          f"{1 - rate0 * L:.4f} cycles per cycle.")

    # ---- Calibration
    alphas = sorted({alpha_fast / r for r in ratios} | {2 * alpha_fast, 2 * alpha_fast / main_ratio})
    jobs = [{"key": ("type", al), "kw": dict(base, alpha=[al], lifetime=[0], colonies=n_cal, cycles=max_age,
                                             seed=SEED_CAL + i, record=True)} for i, al in enumerate(alphas)]
    for name, c in (("grow", None), ("level", cap)):
        jobs.append({"key": ("link", name), "kw": dict(base, alpha=[0.0], lifetime=[0], colonies=n_cal,
                                                       cycles=max_T, seed=SEED_CAL + 50 + bool(c), beta=beta,
                                                       cap=c, record=True)})
    cal = run_jobs(jobs, a.workers)
    curves = {al: type_curves(cal[("type", al)], n_cal, L) for al in alphas}
    link_cum = {name: np.concatenate([[0.0], np.cumsum(link_curve(cal[("link", name)], n_cal, L, maturation))])
                for name in ("grow", "level")}
    cand = np.unique(np.round(np.geomspace(300, max_age, 160)).astype(int))
    print(f"[Calibration] done in {time.time() - t0:.0f} s. One cell type alone, {n_cal} cells:")
    for al in alphas:
        D = curves[al][0]
        k = int(np.argmin(D[cand] / cand))
        print(f"  alpha {al:.3g}: best lifetime {cand[k]} cycles, cost {D[cand[k]] / cand[k]:.4f}, "
              f"cycles lost by a newborn before its first product {D[maturation + L]:.0f}")

    def colony(ratio, scale=1.0):
        af, as_ = scale * alpha_fast, scale * alpha_fast / ratio
        return af, as_, [af] * half + [as_] * half

    # ---- Predictions and test jobs
    pred, jobs = {}, []

    def add(key, seeds_, **kw):
        for s in range(seeds_):
            jobs.append({"key": key + (s,), "kw": dict(base, colonies=colonies, seed=SEED_TEST + len(jobs), **kw)})

    def whole(T, total):
        return max(1, round(total / T)) * T

    # Stage 1 and 2: no link damage, no development cost
    for ratio in ratios:
        af, as_, al = colony(ratio)
        (Df, hf), (Ds, hs) = curves[af], curves[as_]
        stage_qs = qs if ratio == main_ratio else (0.0,)
        for q in stage_qs:
            tf, ts, cost = best_local(Df, Ds, hf, hs, cand, half, q)
            pred[("local", ratio, q)] = {"lifetimes": [tf, ts], "cost": cost}
            add(("local", ratio, q), seeds, alpha=al, lifetime=[tf] * half + [ts] * half, q=q, stagger=True,
                burn_in=2 * ts, cycles=2 * ts + horizon)
        gT = cand[cand <= max_age // 2]
        gbest = int(gT[np.argmin(global_cost(Df, Ds, gT))])
        for m in global_grid:
            T = int(round(m * gbest))
            pred[("global", ratio, T)] = {"cost": float(global_cost(Df, Ds, T))}
            add(("global", ratio, T), seeds, alpha=al, lifetime=[0] * N, T=T, cycles=whole(T, horizon))
        pred[("global_best", ratio)] = {"T": gbest, "cost": float(global_cost(Df, Ds, gbest))}

    # Stage 3: link damage on, development cost on
    Ts_fine = np.arange(develop + 2000, max_T, 100)
    cases = {"main": (1.0, "grow"), "cells age twice as fast": (2.0, "grow"), "link damage levels off": (1.0, "level")}
    grid_T = None
    for case, (scale, link) in cases.items():
        af, as_, al = colony(main_ratio, scale)
        (Df, hf), (Ds, hs) = curves[af], curves[as_]
        tf, ts, g_parts = best_local(Df, Ds, hf, hs, cand, half, 0.0)
        working = 1 - 0.5 * maturation * (1 / tf + 1 / ts)          # share of time a cell is mature
        curve = hierarchy_cost(g_parts, working, link_cum[link], Ts_fine, develop)
        T_star = int(Ts_fine[np.argmin(curve)])
        if grid_T is None:
            grid_T = [int(round(m * T_star / 100) * 100) for m in hier_grid if m * T_star < max_T]
        pred[("hier", case)] = {"lifetimes": [tf, ts], "g_parts": g_parts, "T_star": T_star,
                                "at_end": bool(T_star == Ts_fine[-1]), "cost_at_T_star": float(curve.min())}
        for T in grid_T:
            pred[("hier", case, T)] = {"cost": float(hierarchy_cost(g_parts, working, link_cum[link], T, develop))}
            add(("hier", case, T), seeds, alpha=al, lifetime=[tf] * half + [ts] * half, T=T, develop=develop,
                beta=beta, cap=cap if link == "level" else None, cycles=whole(T, 2 * horizon))
    af, as_, al = colony(main_ratio)
    Df, Ds = curves[af][0], curves[as_][0]
    gT = np.arange(develop + 500, develop + max_age // 2, 50)
    go_best = int(gT[np.argmin(global_cost(Df, Ds, gT, develop, link_cum["grow"], maturation))])
    for m in global_grid:
        T = int(round(m * go_best))
        pred[("global_only", T)] = {"cost": float(global_cost(Df, Ds, T, develop, link_cum["grow"], maturation))}
        add(("global_only", T), seeds, alpha=al, lifetime=[0] * N, T=T, develop=develop, beta=beta,
            cycles=whole(T, horizon))

    print(f"[Runs] {len(jobs)} runs of {colonies} colonies on {a.workers} workers.")
    raw = run_jobs(jobs, a.workers)
    meas = {}
    for key in pred:
        if (key + (0,)) not in raw:
            continue
        kw = next(j["kw"] for j in jobs if tuple(j["key"]) == key + (0,))
        cells = colonies * N * (kw["cycles"] - kw.get("burn_in", 0))
        loss = [1 - raw[key + (s,)]["made"] / cells / rate0 for s in range(seeds)]
        meas[key] = dict(zip(("mean", "sem"), mean_sem(loss)), per_seed=loss)
    print(f"[Runs] done in {(time.time() - t0) / 60:.1f} min.")

    def line(key, label):
        p, m = pred[key]["cost"], meas[key]
        gap = m["mean"] / p - 1
        print(f"  {label:<34} predicted {p:.4f}   measured {m['mean']:.4f} +/- {m['sem']:.4f}   gap {gap:+.1%}")
        return abs(gap)

    def best_of(keys):
        k = min(keys, key=lambda k: meas[k]["mean"])
        return k, meas[k]["mean"], meas[k]["sem"]

    worst, verdicts = {1: 0.0, 2: 0.0, 3: 0.0}, {}

    # ---- Stage 1
    print("\n[Stage 1] Damage inside cells only. Local turnover against the best global interval.")
    savings, ok1 = [], True
    for ratio in ratios:
        print(f" Ageing rates {ratio} times apart. Local lifetimes {pred[('local', ratio, 0.0)]['lifetimes']}, "
              f"predicted best global interval {pred[('global_best', ratio)]['T']}.")
        worst[1] = max(worst[1], line(("local", ratio, 0.0), "local turnover"))
        gkeys = [k for k in pred if k[0] == "global" and k[1] == ratio]
        for k in gkeys:
            worst[1] = max(worst[1], line(k, f"global reset every {k[2]}"))
        _, gm, gs = best_of(gkeys)
        lm, ls = meas[("local", ratio, 0.0)]["mean"], meas[("local", ratio, 0.0)]["sem"]
        p_save = 1 - pred[("local", ratio, 0.0)]["cost"] / pred[("global_best", ratio)]["cost"]
        m_save, se = 1 - lm / gm, float(np.hypot(ls, gs)) / gm
        savings.append({"ratio": ratio, "predicted": p_save, "measured": m_save, "se": se})
        print(f"  saving of local over global: predicted {p_save:+.1%}, measured {m_save:+.1%} +/- {se:.1%}")
        if ratio == 1:
            ok1 &= abs(m_save) < 0.01
        else:
            ok1 &= m_save > 2 * se and abs(m_save - p_save) < 0.02
    ok1 &= all(x["measured"] < y["measured"] for x, y in zip(savings, savings[1:]))
    verdicts["1 costs within 10%"] = worst[1] <= TOL
    verdicts["1 saving is zero for like cells and grows as predicted"] = bool(ok1)

    # ---- Stage 2
    print(f"\n[Stage 2] Side effects, ageing rates {main_ratio} times apart.")
    gkeys = [k for k in pred if k[0] == "global" and k[1] == main_ratio]
    _, gm, gs = best_of(gkeys)
    gp = pred[("global_best", main_ratio)]["cost"]
    fine_q = np.linspace(0, 1, 201)
    af, as_, _ = colony(main_ratio)
    fine_cost = [best_local(curves[af][0], curves[as_][0], curves[af][1], curves[as_][1], cand, half, q)[2] for q in fine_q]
    q_star = next((float(q) for q, c in zip(fine_q, fine_cost) if c > gp), None)
    print(f" Best global reset: predicted {gp:.4f}, measured {gm:.4f} +/- {gs:.4f}. Predicted crossover at q = {q_star:.3f}.")
    stage2, ok2 = [], True
    for q in qs:
        k = ("local", main_ratio, q)
        worst[2] = max(worst[2], line(k, f"q {q:.2f}, lifetimes {pred[k]['lifetimes']}"))
        p_gap = pred[k]["cost"] / gp - 1
        m_gap, se = meas[k]["mean"] / gm - 1, float(np.hypot(meas[k]["sem"], gs)) / gm
        if abs(p_gap) < CLOSE:
            call = "too close to call"
        elif abs(m_gap) <= 2 * se:
            call = "measured gap within noise"
        else:
            call = "match" if (p_gap < 0) == (m_gap < 0) else "MISMATCH"
        ok2 &= call != "MISMATCH"
        stage2.append({"q": q, "predicted_gap": p_gap, "measured_gap": m_gap, "se": se, "call": call})
        print(f"    local against global: predicted {p_gap:+.1%}, measured {m_gap:+.1%} +/- {se:.1%}. "
              f"Winner {'local' if m_gap < 0 else 'global'}: {call}.")
    verdicts["2 costs within 10%"] = worst[2] <= TOL
    verdicts["2 winner as predicted at every q that is not too close"] = bool(ok2)

    # ---- Stage 3
    print("\n[Stage 3] Link damage on. Local turnover plus a global reset every T (Equation 7).")
    stage3 = {}
    for case in cases:
        info = pred[("hier", case)]
        where = "none: the cost still falls at the longest T" if info["at_end"] else f"{info['T_star']}"
        print(f" Case: {case}. Local lifetimes {info['lifetimes']}, cost of the parts {info['g_parts']:.4f}, "
              f"predicted best T {where}.")
        keys = [("hier", case, T) for T in grid_T]
        gaps = [line(k, f"T {k[2]}") for k in keys]
        bk, bm, bs = best_of(keys)
        stage3[case] = {"best_T": bk[2], "best": bm, "sem": bs, "worst_gap": max(gaps)}
        print(f"  lowest measured cost at T = {bk[2]}")
    worst[3] = stage3["main"]["worst_gap"]
    T_main = pred[("hier", "main")]["T_star"]
    near = sorted(grid_T, key=lambda T: abs(T - T_main))[0]
    i_near = grid_T.index(near)

    def next_to(T):
        return abs(grid_T.index(T) - i_near) <= 1

    print(" Global resets alone, no local turnover:")
    gokeys = [k for k in pred if k[0] == "global_only"]
    for k in gokeys:
        line(k, f"global reset every {k[1]}")
    _, gom, gos = best_of(gokeys)
    hm, hs_ = meas[("hier", "main", near)]["mean"], meas[("hier", "main", near)]["sem"]
    lo = meas[("hier", "main", grid_T[-1])]
    print(f" Two levels at T = {near}: {hm:.4f} +/- {hs_:.4f}. Best global alone: {gom:.4f} +/- {gos:.4f}. "
          f"Local turnover with a global reset only every {grid_T[-1]}: {lo['mean']:.4f} +/- {lo['sem']:.4f}.")
    level = [meas[("hier", "link damage levels off", T)] for T in grid_T]
    falls = all(y["mean"] <= x["mean"] + 2 * np.hypot(x["sem"], y["sem"]) for x, y in zip(level, level[1:]))
    verdicts["3 Equation 7 within 10% at every T"] = worst[3] <= TOL
    verdicts["3 lowest cost at or next to the predicted best T"] = next_to(stage3["main"]["best_T"])
    verdicts["3 two levels beat global alone and local alone"] = bool(
        hm + 2 * np.hypot(hs_, gos) < gom and hm + 2 * np.hypot(hs_, lo["sem"]) < lo["mean"])
    verdicts["3 faster cell ageing leaves the best T in place"] = next_to(stage3["cells age twice as fast"]["best_T"])
    verdicts["3 no global reset pays when link damage levels off"] = bool(
        pred[("hier", "link damage levels off")]["at_end"] and falls
        and stage3["link damage levels off"]["best_T"] == grid_T[-1])

    print("\n[Claims]")
    for name, ok in verdicts.items():
        print(f"  {'Holds' if ok else 'FAILS'}: {name}")
    print(f"  Largest gap between measured and predicted cost: stage 1 {worst[1]:.1%}, stage 2 {worst[2]:.1%}, "
          f"stage 3 main case {worst[3]:.1%}.")

    def keyed(d):
        return {"|".join(str(x) for x in k): v for k, v in d.items()}

    with open(a.out + "_results.json", "w") as f:
        json.dump({"config": {"L": L, "maturation": maturation, "half": half, "alpha_fast": alpha_fast,
                              "ratios": ratios, "main_ratio": main_ratio, "beta": beta, "develop": develop,
                              "cap": cap, "qs": qs, "global_grid": global_grid, "hier_grid": hier_grid,
                              "n_cal": n_cal, "max_age": max_age, "max_T": max_T, "colonies": colonies,
                              "horizon": horizon, "seeds": seeds, "quick": a.quick},
                   "predicted": keyed(pred), "measured": keyed(meas), "savings": savings, "stage2": stage2,
                   "stage3": stage3, "grid_T": grid_T, "q_star": q_star, "verdicts": verdicts}, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(savings))
    ax[0].plot(x, [100 * s["predicted"] for s in savings], "k--", label="predicted")
    ax[0].errorbar(x, [100 * s["measured"] for s in savings], yerr=[100 * s["se"] for s in savings], fmt="o", label="measured")
    ax[0].set_xticks(x, [str(s["ratio"]) for s in savings])
    ax[0].set_xlabel("ageing rates of the two cell types, times apart")
    ax[0].set_ylabel("saving of local turnover over global reset (%)")
    ax[0].set_title("(a) Damage inside cells")
    ax[1].plot(fine_q, fine_cost, "k--", label="local, predicted")
    ax[1].errorbar(qs, [meas[("local", main_ratio, q)]["mean"] for q in qs],
                   yerr=[meas[("local", main_ratio, q)]["sem"] for q in qs], fmt="o", label="local, measured")
    ax[1].axhline(gp, color="C3", ls="--", label="global, predicted")
    ax[1].axhspan(gm - gs, gm + gs, color="C3", alpha=0.3, label="global, measured")
    ax[1].set_xlabel("side-effect strength q")
    ax[1].set_ylabel("cycles lost per cell per cycle")
    ax[1].set_title("(b) Side effects of a local reset")
    for c, (case, (scale, link)) in enumerate(cases.items()):
        info = pred[("hier", case)]
        af, as_, _ = colony(main_ratio, scale)
        tf, ts = info["lifetimes"]
        working = 1 - 0.5 * maturation * (1 / tf + 1 / ts)
        sel = Ts_fine <= grid_T[-1]
        ax[2].plot(Ts_fine[sel], hierarchy_cost(info["g_parts"], working, link_cum[link], Ts_fine[sel], develop), f"C{c}--")
        ax[2].errorbar(grid_T, [meas[("hier", case, T)]["mean"] for T in grid_T],
                       yerr=[meas[("hier", case, T)]["sem"] for T in grid_T], fmt=f"C{c}o", label=case)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("global reset interval T (cycles)")
    ax[2].set_ylabel("cycles lost per cell per cycle")
    ax[2].set_title("(c) Two levels: dashed predicted, points measured")
    for x_ in ax:
        x_.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out + "_plot.pdf")
    fig.savefig(a.out + "_plot.png", dpi=130)
    print(f"\nWrote {a.out}_results.json, {a.out}_plot.pdf, {a.out}_plot.png. Total {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
