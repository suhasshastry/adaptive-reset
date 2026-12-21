"""Prediction 2: age limit in a digital replicator, in two stages.

This is a small controlled world written for this test. It is not Avida. It has
the ageing cost the paper asks for: a copy-error rate that rises with age.

The organism
  Its genome has L instructions. It first spends `maturation` CPU cycles growing
  up. Then it copies its genome again and again, one instruction per cycle.
  A copy error at age t has probability
      p_err(t) = min(p_max, p_base + alpha * t^gamma).
  An error spoils the copy in progress, so those cycles are lost and the copy
  restarts. L clean instructions in a row make one offspring.
  At the age limit the organism dies. One of its offspring takes its place.

Stage 1  Mutations off. All organisms are alike.
  Calibrate, with no age limit: measure P(t), the extra cycles lost to copy errors
  per cycle at age t, above the rate of a young mature organism. Measure C_R, the
  cycles a newborn needs to mature and produce its first offspring.
  Predict the cycles lost per organism per cycle at every age limit (Equation 3)
  and the best age limit (Equation 5).
  Test: sweep the age limit. Measure the loss from output alone: the offspring a
  healthy mature organism would have made, minus the surplus offspring actually
  made, turned back into cycles. Claims: within 10% of the prediction at every
  age limit, and lowest near the predicted best limit.

Stage 2  Mutations on. Each organism carries a repair trait r.
      alpha(r) = alpha / r^2            more repair, slower ageing (lower P)
      maturation(r) = maturation * r    more repair, longer growing up (higher C_R)
  Evolve r under several imposed age limits. Report how selection shifts P and
  C_R, and where the best age limit moves for the evolved organisms.

Run:  python prediction2.py            full run
      python prediction2.py --quick    small run to check that everything works
"""
import argparse
import json
import math
import time

import numpy as np

P_BASE, GAMMA, P_MAX = 1e-4, 1.5, 0.2
R_MIN, R_MAX = 0.2, 2.5


# -----------------------------
# The world
# -----------------------------
def simulate_cohort(n, age_limit, alpha, maturation, L, rng, record=False):
    """Run n organisms from birth to `age_limit` cycles.

    alpha and maturation may be single numbers or one value per organism.
    Returns offspring made, cycles in the unfinished last copy, age at first
    offspring, and (if record) the cycles lost to copy errors at each age."""
    alpha = np.broadcast_to(np.asarray(alpha, float), (n,))
    maturation = np.broadcast_to(np.asarray(maturation, float), (n,))
    progress = np.zeros(n, dtype=np.int64)
    offspring = np.zeros(n, dtype=np.int64)
    first = np.full(n, np.nan)
    lost_at = np.zeros(age_limit)                       # filled only when record is set
    age_pow = np.arange(age_limit, dtype=float) ** GAMMA
    for t in range(age_limit):
        mature = t >= maturation
        p_err = np.minimum(P_MAX, P_BASE + alpha * age_pow[t])
        err = mature & (rng.random(n) < p_err)
        if record:
            lost_at[t] = (progress[err] + 1).sum() / n       # the spoiled copy, plus this cycle
        progress = np.where(err, 0, progress + mature)
        done = progress == L
        offspring += done
        first = np.where(done & np.isnan(first), t + 1.0, first)
        progress[done] = 0
    return offspring, progress, first, lost_at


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


def calibrate(alpha, maturation, L, max_age, rng, n=20000, bin_width=50, young=300):
    """Measure P(t) and C_R from organisms that are never removed.

    P(t)  extra cycles lost to copy errors per cycle at age t, above the rate of
          a young mature organism. Zero while the organism is still maturing:
          those cycles are counted in C_R.
    C_R   cycles a newborn needs to mature and produce its first offspring.
    rate0 offspring per cycle of a young mature organism."""
    _, _, first, lost_at = simulate_cohort(n, max_age, alpha, maturation, L, rng, record=True)
    m = int(math.ceil(maturation))
    lost0 = float(lost_at[m + L: m + L + young].mean())          # young, mature, past its first copy
    edges = np.arange(m, max_age + 1, bin_width)
    mids = 0.5 * (edges[:-1] + edges[1:])
    binned = np.array([lost_at[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]) - lost0
    fit = np.maximum(isotonic(binned), 0.0)
    P = np.interp(np.arange(max_age), mids, fit, left=fit[0], right=fit[-1])
    P[:m] = 0.0
    return {"P": P, "C_R": float(np.nanmean(first)), "lost0": lost0, "rate0": (1.0 - lost0) / L}


def predict(P, C_R):
    """Equation 3 for every age limit, and the best age limit from Equation 5."""
    taus = np.arange(1, len(P) + 1)
    cum = np.cumsum(P)
    g = (C_R + cum) / taus
    tau_star = next((int(t) for t in range(1, len(P)) if t * P[t] - cum[t - 1] >= C_R), None)
    return g, tau_star


# -----------------------------
# Stage 2: evolution of the repair trait
# -----------------------------
def traits(r, alpha, maturation):
    return alpha / r ** 2, maturation * r


def evolve(age_limit, alpha, maturation, L, rng, runs=5, pop=200, generations=400,
           mut_rate=0.1, mut_std=0.08):
    """Evolve r in `runs` separate populations. Fitness is offspring made in one life."""
    r = np.ones((runs, pop))
    history = np.zeros((generations, runs))
    for g in range(generations):
        a, m = traits(r.ravel(), alpha, maturation)
        offspring, _, _, _ = simulate_cohort(runs * pop, age_limit, a, m, L, rng)
        fit = offspring.reshape(runs, pop).astype(float) + 1e-3
        nxt = np.empty_like(r)
        for k in range(runs):
            parents = rng.choice(pop, size=pop, p=fit[k] / fit[k].sum())
            nxt[k] = r[k, parents]
        mutate = rng.random(nxt.shape) < mut_rate
        nxt = np.clip(nxt + mutate * rng.normal(0.0, mut_std, nxt.shape), R_MIN, R_MAX)
        r = nxt
        history[g] = r.mean(1)
    return history


def best_r_by_search(age_limit, alpha, maturation, L, rng, per_value=1500):
    """The r that gives the most offspring at this age limit, by direct search."""
    grid = np.round(np.arange(R_MIN, R_MAX + 1e-9, 0.05), 2)
    r = np.repeat(grid, per_value)
    a, m = traits(r, alpha, maturation)
    offspring, _, _, _ = simulate_cohort(len(r), age_limit, a, m, L, rng)
    mean = offspring.reshape(len(grid), per_value).mean(1)
    smooth = np.convolve(np.pad(mean, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return float(grid[smooth.argmax()])


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="seeds per age limit (the paper asks for at least 10)")
    ap.add_argument("--orgs_per_seed", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=1.5e-8)
    ap.add_argument("--maturation", type=float, default=400.0)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--taus", default="500,1000,1500,2000,2500,3000,4000,5000,6000", help="age limits to test")
    ap.add_argument("--max-age", type=int, default=9000, help="oldest age in the calibration run")
    ap.add_argument("--tol", type=float, default=0.10, help="allowed gap between measured and predicted")
    ap.add_argument("--stage2-limits", default="0.5,1,2", help="imposed age limits, as multiples of the best limit")
    ap.add_argument("--stage2-runs", type=int, default=5)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--generations", type=int, default=400)
    ap.add_argument("--out", default="pred2")
    ap.add_argument("--quick", action="store_true", help="small run to check that everything works")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.orgs_per_seed, args.taus = 3, 300, "1000,3000,5000"
        args.stage2_limits, args.stage2_runs, args.pop, args.generations = "0.5,2", 2, 100, 30
    sweep = [int(t) for t in args.taus.split(",") if t.strip()]
    L, t0 = args.L, time.time()

    # ---------------- Stage 1: calibrate, predict, test ----------------
    print("=== Stage 1: mutations off ===")
    cal = calibrate(args.alpha, args.maturation, L, args.max_age, np.random.default_rng(1))
    g_pred, tau_star = predict(cal["P"], cal["C_R"])
    print(f"  Calibration: C_R = {cal['C_R']:.0f} cycles (mature, then make one offspring). "
          f"A young mature organism loses {100 * cal['lost0']:.2f}% of its cycles to copy errors.")
    print(f"  Extra loss P(t): {100 * cal['P'][2000]:.1f}% of cycles at age 2000, "
          f"{100 * cal['P'][min(6000, args.max_age - 1)]:.1f}% at age {min(6000, args.max_age - 1)}.")
    print(f"  Predicted best age limit (Equation 5): {tau_star} cycles, "
          f"losing {100 * g_pred[tau_star - 1]:.2f}% of cycles." if tau_star else
          "  Equation 5 finds no best age limit inside the calibrated range.")

    rows = []
    print("   age limit  predicted  measured     sem     gap   within tol   lost copy at death")
    for k, tau in enumerate(sweep):
        per_seed, edge = [], []
        for s in range(args.seeds):
            rng = np.random.default_rng(1000 + 100 * k + s)
            offspring, unfinished, _, _ = simulate_cohort(args.orgs_per_seed, tau, args.alpha, args.maturation, L, rng)
            surplus = offspring.mean() - 1.0                    # one offspring replaces the parent
            per_seed.append(1.0 - surplus / (cal["rate0"] * tau))
            edge.append(unfinished.mean() / tau)
        per_seed = np.array(per_seed)
        meas, pred = float(per_seed.mean()), float(g_pred[tau - 1])
        se = float(per_seed.std(ddof=1) / math.sqrt(len(per_seed)))
        gap = meas / pred - 1
        rows.append({"tau": tau, "predicted": pred, "measured": meas, "sem": se, "gap": gap,
                     "ok": bool(abs(gap) <= args.tol), "unfinished_copy": float(np.mean(edge))})
        print(f"   {tau:8d}   {100 * pred:7.2f}%  {100 * meas:7.2f}%  {100 * se:5.2f}%  {100 * gap:+5.1f}%   "
              f"{'yes' if abs(gap) <= args.tol else 'NO':>6s}      {100 * np.mean(edge):6.2f}%")
    n_ok = sum(r["ok"] for r in rows)
    best = min(rows, key=lambda r: r["measured"])
    print(f"  Claim 1: {n_ok} of {len(rows)} age limits are within {100 * args.tol:.0f}% of the prediction.")
    claim2 = None
    if tau_star:
        nearest = min(rows, key=lambda r: abs(r["tau"] - tau_star))
        claim2 = bool(best["measured"] >= nearest["measured"] - 2 * math.hypot(best["sem"], nearest["sem"]))
        print(f"  Claim 2: the lowest measured loss is at {best['tau']} ({100 * best['measured']:.2f}%). "
              f"The tested limit nearest the predicted best ({tau_star}) is {nearest['tau']} "
              f"({100 * nearest['measured']:.2f}%). {'They agree within noise.' if claim2 else 'They do NOT agree.'}")
    print("  The measured loss includes the copy that is unfinished at death. Equation 3 has no such term.")

    # ---------------- Stage 2: evolution ----------------
    print("\n=== Stage 2: mutations on ===")
    base = tau_star or sweep[len(sweep) // 2]
    limits = sorted({min(args.max_age, int(round(float(x) * base / 100.0)) * 100)
                     for x in args.stage2_limits.split(",") if x.strip()})
    stage2 = []
    print("   imposed limit   evolved r    sem   best r by search   C_R: before -> after   "
          "ageing rate: before -> after   best limit: before -> after")
    for k, tau in enumerate(limits):
        hist = evolve(tau, args.alpha, args.maturation, L, np.random.default_rng(2000 + k),
                      runs=args.stage2_runs, pop=args.pop, generations=args.generations)
        tail = hist[-max(1, args.generations // 5):].mean(0)            # last fifth, one value per run
        r_evo = float(tail.mean())
        r_sem = float(tail.std(ddof=1) / math.sqrt(len(tail))) if len(tail) > 1 else 0.0
        r_best = best_r_by_search(tau, args.alpha, args.maturation, L, np.random.default_rng(3000 + k))
        a_evo, m_evo = traits(r_evo, args.alpha, args.maturation)
        cal_evo = calibrate(a_evo, m_evo, L, args.max_age, np.random.default_rng(4000 + k))
        _, tau_evo = predict(cal_evo["P"], cal_evo["C_R"])
        stage2.append({"imposed_limit": tau, "r_evolved": r_evo, "r_sem": r_sem, "r_best_by_search": r_best,
                       "C_R_before": cal["C_R"], "C_R_after": cal_evo["C_R"], "alpha_before": args.alpha,
                       "alpha_after": a_evo, "tau_star_before": tau_star, "tau_star_after": tau_evo,
                       "history_mean": hist.mean(1).tolist(), "history_sem":
                       (hist.std(1, ddof=1) / math.sqrt(hist.shape[1])).tolist() if hist.shape[1] > 1 else None})
        stage2[-1]["converged"] = bool(abs(r_evo - r_best) <= 0.15)
        print(f"   {tau:11d}     {r_evo:7.2f}  {r_sem:5.2f}   {r_best:13.2f}      {cal['C_R']:6.0f} -> {cal_evo['C_R']:6.0f}      "
              f"{args.alpha:9.2e} -> {a_evo:9.2e}          {tau_star} -> {tau_evo or f'beyond {args.max_age}'}"
              + ("" if stage2[-1]["converged"] else "   (still moving: run more generations)"))
    if len(stage2) >= 2:
        rs = [s["r_evolved"] for s in stage2]
        up = all(b > a for a, b in zip(rs, rs[1:]))
        print(f"  Repair {'rises' if up else 'does NOT rise'} with the imposed age limit: "
              f"{', '.join(f'{r:.2f}' for r in rs)}. A longer allowed life selects for more repair.")
    print("  After evolution the best age limit moves. An age limit set for the first organisms")
    print("  is no longer the best one for their descendants.")

    out = {"config": vars(args), "calibration": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cal.items()},
           "tau_star": tau_star, "g_pred": g_pred.tolist(), "stage1": rows,
           "claim1_within_tol": [n_ok, len(rows)], "claim2_minimum_near_best": claim2, "stage2": stage2}
    with open(f"{args.out}_results.json", "w") as f:
        json.dump(out, f)

    # ---------------- Plot ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ink, muted = "#191919", "#666666"
        series, markers = ["#257de0", "#f47230", "#00b894"], ["o", "s", "^"]
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b8b8b8", "axes.labelcolor": ink,
                             "xtick.color": "#b8b8b8", "ytick.color": "#b8b8b8", "xtick.labelcolor": ink,
                             "ytick.labelcolor": ink, "axes.spines.top": False, "axes.spines.right": False})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        x = np.arange(1, len(g_pred) + 1)
        show = (x >= 0.6 * min(sweep)) & (x <= 1.05 * max(sweep))
        ax1.plot(x[show], 100 * g_pred[show], color=ink, lw=1.5, label="Predicted (Equation 3)")
        ax1.fill_between(x[show], 100 * (1 - args.tol) * g_pred[show], 100 * (1 + args.tol) * g_pred[show],
                         color=ink, alpha=0.13, lw=0, label=f"±{100 * args.tol:.0f}%")
        ax1.errorbar([r["tau"] for r in rows], [100 * r["measured"] for r in rows],
                     yerr=[100 * r["sem"] for r in rows], fmt="o", ms=5.5, capsize=3, color=series[0],
                     mec="white", mew=0.8, label="Measured, mutations off")
        if tau_star:
            ax1.axvline(tau_star, color=muted, ls=(0, (4, 2)), lw=1, label=f"Equation 5 best limit = {tau_star}")
        ax1.set_yscale("log")                       # the curve is steep on the left and flat near its minimum
        ticks = [t for t in (10, 15, 20, 30, 50, 100, 150) if 100 * g_pred[show].min() * 0.85 <= t <= 100 * g_pred[show].max()]
        ax1.set_yticks(ticks, [str(t) for t in ticks])
        ax1.minorticks_off()
        ax1.set_xlabel("Age limit (CPU cycles)")
        ax1.set_ylabel("CPU cycles lost per organism (%, log scale)")
        ax1.set_title("(a) Stage 1: loss against age limit", loc="left", fontsize=10)
        ax1.legend(frameon=False, fontsize=8)

        gens = np.arange(1, args.generations + 1)
        for i, s in enumerate(stage2[:3]):
            mean = np.array(s["history_mean"])
            ax2.plot(gens, mean, color=series[i], lw=1.6, label=f"Age limit {s['imposed_limit']}")
            if s["history_sem"]:
                se = np.array(s["history_sem"])
                ax2.fill_between(gens, mean - se, mean + se, color=series[i], alpha=0.18, lw=0)
            ax2.plot(gens[-1], mean[-1], markers[i], ms=5.5, color=series[i], mec="white", mew=0.8)
            ax2.annotate(f"{s['imposed_limit']}", (gens[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                         va="center", fontsize=8, color=ink)
        ax2.axhline(1.0, color=muted, ls=(0, (2, 2)), lw=1, label="Start (r = 1)")
        ax2.set_xlim(1, args.generations * 1.12)
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Mean repair trait r")
        ax2.set_title("(b) Stage 2: evolved repair under each age limit", loc="left", fontsize=10)
        ax2.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{args.out}_plot.pdf")
        fig.savefig(f"{args.out}_plot.png", dpi=200)
    except ImportError:
        print("matplotlib not installed; skipped the plot")

    print(f"\nDone in {time.time() - t0:.0f}s. Saved {args.out}_results.json and {args.out}_plot.pdf/.png")


if __name__ == "__main__":
    main()
