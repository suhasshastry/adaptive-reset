"""Prediction 1: cost curve in continual learning (Permuted MNIST).

Follows the paper's definitions (Section "When to Reset"). All costs are in FLOPs.

  cost(a)   FLOPs a network of age a needs to bring one new task to the target
            accuracy. Age is counted in tasks since the last reset.
  baseline  cost(a) for a healthy, fully trained network: the cheapest stable cost.
  P(a)      cost(a) - baseline. It is high at first (early learning), falls, and
            then rises with age. Relearning after a reset sits inside P, not in C_R.
  C_R       C_build + C_transfer. A full reset only re-draws the weights, so its C_R
            is tiny. A distilled reset adds the FLOPs spent on distillation.

Phase A  No reset. Measures cost(a), and from it P(a), the predicted curve of mean
         FLOPs per task for every reset interval (Equation 3), the best interval
         from Equation 5, and the interval from the naive rule P(tau) = C_R / tau.
Phase B  Full reset every tau tasks, on new seeds. Tests two claims:
         the measured mean FLOPs per task is within 5% of the predicted curve, and
         the Equation 5 interval costs less than the naive-rule interval.
Phase C  Distilled reset every tau tasks, at two distillation budgets. Reports C_R,
         early learning cost, and the best interval for each budget, and checks
         whether cycles stay alike (a reset that restores the network fully).

Run:  python prediction1.py            full run
      python prediction1.py --quick    small run to check that everything works
"""
import argparse
import gzip
import json
import math
import os
import time
import urllib.request
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {"x": "train-images-idx3-ubyte.gz", "y": "train-labels-idx1-ubyte.gz"}
_DATA = {}


# -----------------------------
# Data: training set only. The last n_val examples are the validation split
# used for stopping. The test set is never touched.
# -----------------------------
def ensure_mnist(data_dir):
    raw = os.path.join(data_dir, "MNIST", "raw")
    os.makedirs(raw, exist_ok=True)
    for name in MNIST_FILES.values():
        path = os.path.join(raw, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(MNIST_URL + name, path)
    return raw


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    ndim = buf[3]
    dims = [int.from_bytes(buf[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(buf, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def get_data(data_dir, device, n_val=10000):
    key = (data_dir, str(device))
    if key not in _DATA:
        raw = ensure_mnist(data_dir)
        x = torch.from_numpy(_read_idx(os.path.join(raw, MNIST_FILES["x"])).copy())
        y = torch.from_numpy(_read_idx(os.path.join(raw, MNIST_FILES["y"])).copy()).long()
        x = (x.float().view(-1, 784) / 255.0 - 0.1307) / 0.3081
        _DATA[key] = (x[:-n_val].to(device), y[:-n_val].to(device),
                      x[-n_val:].to(device), y[-n_val:].to(device))
    return _DATA[key]


# -----------------------------
# Model and FLOP counts
# -----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=128, out_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def flop_counts(hidden, batch):
    """FLOPs per training step, per distillation step, and to build a fresh network.
    A forward pass is ~2 per weight per sample; a backward pass is ~2x a forward pass."""
    n = sum(p.numel() for p in MLP(hidden=hidden).parameters())
    return {"train_step": 6 * n * batch,       # student forward + backward
            "distill_step": 8 * n * batch,     # student forward + backward, teacher forward
            "build": n}                        # draw each weight once


# -----------------------------
# One task: train until the validation accuracy reaches the target
# -----------------------------
def train_task(model, opt, x_tr, y_tr, x_val_p, y_val, perm, gen, job):
    n = x_tr.size(0)
    for step in range(1, job["max_steps"] + 1):
        idx = torch.randint(0, n, (job["batch"],), generator=gen, device=x_tr.device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_tr[idx][:, perm]), y_tr[idx])
        loss.backward()
        opt.step()
        if step % job["eval_every"] == 0:
            with torch.no_grad():
                acc = (model(x_val_p).argmax(1) == y_val).float().mean().item()
            if acc >= job["target"]:
                return step, True
    return job["max_steps"], False


def distill(teacher, student, x_tr, perm, gen, job, temp=2.0):
    """Copy the teacher's behavior on the task it just learned into a fresh student.
    No labels are used: this is transfer of knowledge only."""
    opt = torch.optim.SGD(student.parameters(), lr=job["lr"])
    n = x_tr.size(0)
    teacher.eval()
    for _ in range(job["distill_steps"]):
        idx = torch.randint(0, n, (job["batch"],), generator=gen, device=x_tr.device)
        xb = x_tr[idx][:, perm]
        with torch.no_grad():
            target = F.softmax(teacher(xb) / temp, dim=1)
        opt.zero_grad(set_to_none=True)
        loss = F.kl_div(F.log_softmax(student(xb) / temp, dim=1), target, reduction="batchmean") * temp ** 2
        loss.backward()
        opt.step()


# -----------------------------
# One stream of tasks
# -----------------------------
def run_stream(job):
    dev = torch.device(job["device"])
    x_tr, y_tr, x_val, y_val = get_data(job["data_dir"], dev)
    torch.manual_seed(job["seed"])
    gen = torch.Generator(device=dev).manual_seed(job["seed"])

    model = MLP(hidden=job["hidden"]).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=job["lr"])
    steps, reached, prev_perm = [], [], None
    for t in range(job["tasks"]):
        if job["tau"] and t > 0 and t % job["tau"] == 0:
            fresh = MLP(hidden=job["hidden"]).to(dev)
            if job["reset"] == "distill":
                distill(model, fresh, x_tr, prev_perm, gen, job)
            model = fresh
            opt = torch.optim.SGD(model.parameters(), lr=job["lr"])
        perm = torch.randperm(784, generator=gen, device=dev)
        s, ok = train_task(model, opt, x_tr, y_tr, x_val[:, perm], y_val, perm, gen, job)
        steps.append(s)
        reached.append(ok)
        prev_perm = perm
    return {"phase": job["phase"], "arm": job["arm"], "tau": job["tau"], "seed": job["seed"],
            "steps": steps, "reached": reached}


def _init_worker():
    torch.set_num_threads(1)


def run_jobs(jobs, workers, label):
    t0 = time.time()
    out = []
    jobs = sorted(jobs, key=lambda j: -j["tasks"])  # longest first, so workers stay busy
    if workers <= 1:
        for i, job in enumerate(jobs, 1):
            out.append(run_stream(job))
            print(f"  [{label}] {i}/{len(jobs)} streams, {time.time() - t0:.0f}s", flush=True)
    else:
        with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            for i, res in enumerate(pool.imap_unordered(run_stream, jobs), 1):
                out.append(res)
                if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                    print(f"  [{label}] {i}/{len(jobs)} streams, {time.time() - t0:.0f}s", flush=True)
    return out


# -----------------------------
# Analysis
# -----------------------------
def sem(x, axis=0):
    x = np.asarray(x, float)
    n = x.shape[axis]
    return x.std(axis=axis, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(x.mean(axis=axis))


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


def paper_terms(cost, c_r, window=10):
    """Baseline, P(a), and the reset interval from Equation 5 and from the naive rule.

    cost[a] is the mean FLOPs of a task at age a. A cycle of tau tasks covers ages
    0..tau-1, so the next task would have age tau."""
    ages = len(cost)
    run = np.convolve(cost, np.ones(window) / window, mode="valid")   # run[i] = mean cost[i:i+window]
    low = int(run.argmin())                  # where the cheapest stretch starts
    base = float(run[low])                   # a healthy, fully trained network
    p = cost - base                          # includes the early learning cost

    # For the rules, keep the early (falling) part as measured. After the cheapest
    # point, fit a non-decreasing curve to P, as the paper assumes.
    p_rule = p.copy()
    p_rule[low:] = np.maximum(isotonic(p[low:]), 0.0)
    cum = np.cumsum(p_rule)

    tau_rule = tau_naive = tau_naive_rising = None
    for tau in range(1, ages):
        if tau_rule is None and tau * p_rule[tau] - cum[tau - 1] >= c_r:          # Equation 5
            tau_rule = tau
        if tau_naive is None and p_rule[tau] >= c_r / tau:                        # naive rule
            tau_naive = tau
        if tau_naive_rising is None and tau > low and p_rule[tau] > 0 and p_rule[tau] >= c_r / tau:
            tau_naive_rising = tau                                                # naive rule, once P rises
    return {"baseline": base, "cheapest_age": low, "early_learning_cost": float(p[:low].sum()),
            "tau_rule": tau_rule, "tau_naive": tau_naive, "tau_naive_rising": tau_naive_rising,
            "P": p.tolist()}


def collect(results, phase):
    """{(arm, tau): steps array (seeds, tasks)} and the share of tasks that missed the target."""
    rows, miss, total = {}, 0, 0
    for r in results:
        if r["phase"] != phase:
            continue
        rows.setdefault((r["arm"], r["tau"]), []).append((r["seed"], r["steps"]))
        miss += sum(1 for ok in r["reached"] if not ok)
        total += len(r["reached"])
    arrays = {k: np.array([s for _, s in sorted(v)], float) for k, v in rows.items()}
    return arrays, (miss / total if total else 0.0)


def G(x):
    return f"{x / 1e9:8.2f}"                 # FLOPs shown in units of 10^9


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="seeds per interval (the paper asks for at least 10)")
    ap.add_argument("--ages", type=int, default=400, help="tasks in each no-reset stream")
    ap.add_argument("--taus", default="5,10,20,30,50,80,120,200", help="full-reset intervals to test")
    ap.add_argument("--distill-steps", default="100,400", help="distillation budgets; empty to skip Phase C")
    ap.add_argument("--distill-taus", default="10,20,30,50,80", help="distilled-reset intervals to test")
    ap.add_argument("--min-tasks", type=int, default=240, help="minimum tasks per reset stream")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.05, help="allowed gap between measured and predicted")
    ap.add_argument("--workers", type=int, default=0, help="0 = choose automatically")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="pred1")
    ap.add_argument("--quick", action="store_true", help="small run to check that everything works")
    args = ap.parse_args()

    if args.quick:
        args.seeds, args.ages, args.min_tasks = 2, 60, 40
        args.taus, args.distill_steps, args.distill_taus = "5,20", "50", "5,10"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    workers = args.workers or (1 if device.startswith("cuda") else max(1, min(8, (os.cpu_count() or 2) - 2)))
    budgets = [int(d) for d in args.distill_steps.split(",") if d.strip()]
    distill_taus = [int(t) for t in args.distill_taus.split(",") if t.strip()] if budgets else []
    flops = flop_counts(args.hidden, args.batch)
    step = flops["train_step"]
    ensure_mnist(args.data_dir)
    print(f"device={device}  workers={workers}  seeds={args.seeds}  ages={args.ages}  "
          f"FLOPs per training step={step:.3g}")

    common = dict(device=device, data_dir=args.data_dir, hidden=args.hidden, lr=args.lr,
                  batch=args.batch, target=args.target, max_steps=args.max_steps,
                  eval_every=args.eval_every, distill_steps=0)

    def tasks_for(tau, min_cycles):
        return tau * max(min_cycles, math.ceil(args.min_tasks / tau))

    t0 = time.time()

    # ---------------- Phase A: no reset ----------------
    jobs_a = [dict(common, phase="A", arm="none", tau=0, reset="none", seed=s, tasks=args.ages)
              for s in range(args.seeds)]
    res_a = run_jobs(jobs_a, workers, "A: no reset")
    arr_a, miss_a = collect(res_a, "A")
    runs = arr_a[("none", 0)] * step                     # FLOPs, (seeds, ages)
    cost = runs.mean(0)
    c_r_full = float(flops["build"])                     # C_build only; C_transfer = 0
    terms = paper_terms(cost, c_r_full)
    per_seed_curve = (c_r_full + np.cumsum(runs, axis=1)) / np.arange(1, args.ages + 1)   # Equation 3
    g_pred, g_pred_sem = per_seed_curve.mean(0), sem(per_seed_curve)
    tau_curve = int(g_pred.argmin()) + 1

    print(f"\n[Phase A] no reset, {args.seeds} seeds x {args.ages} tasks. "
          f"Missed target: {100 * miss_a:.1f}% of tasks. FLOPs in units of 10^9.")
    print(f"  cost of a task: fresh network {G(cost[0])} | baseline (healthy, fully trained) {G(terms['baseline'])} "
          f"| last 10 tasks {G(cost[-10:].mean())}")
    print(f"  P(a) is cheapest at age {terms['cheapest_age']}. Early learning cost inside P: "
          f"{G(terms['early_learning_cost'])} = {terms['early_learning_cost'] / terms['baseline']:.1f} baseline tasks")
    print(f"  C_R of a full reset (build only): {c_r_full:.3g} FLOPs")
    print(f"  best interval: Equation 5 gives {terms['tau_rule']}; lowest point of the predicted curve is {tau_curve} "
          f"at {G(g_pred.min())} per task")
    print(f"  naive rule P(tau) = C_R/tau gives {terms['tau_naive']}; applied once P rises it gives "
          f"{terms['tau_naive_rising']}")
    print(f"  never resetting over {args.ages} tasks: {G(cost.mean())} per task "
          f"({100 * (cost.mean() / g_pred.min() - 1):.0f}% above the best)")

    # ---------------- Phase B: full resets; Phase C: distilled resets ----------------
    rule_taus = {k: terms[k] for k in ("tau_rule", "tau_naive", "tau_naive_rising") if terms[k]}
    taus = sorted({int(t) for t in args.taus.split(",") if t.strip()} | set(rule_taus.values()))
    taus = [t for t in taus if 1 <= t <= args.ages]
    jobs = []
    for k, tau in enumerate(taus):                       # prediction and test use different seeds
        jobs += [dict(common, phase="B", arm="full", tau=tau, reset="full", tasks=tasks_for(tau, 2),
                      seed=10_000 + 100 * k + s) for s in range(args.seeds)]
    for b, d in enumerate(budgets):
        for k, tau in enumerate(distill_taus):
            jobs += [dict(common, phase="C", arm=f"distill{d}", tau=tau, reset="distill", distill_steps=d,
                          tasks=tasks_for(tau, 4), seed=20_000 + 5_000 * b + 100 * k + s)
                     for s in range(args.seeds)]
    res_bc = run_jobs(jobs, workers, "B and C: resets")

    arr_b, miss_b = collect(res_bc, "B")
    full = {}
    print(f"\n[Phase B] full reset. Missed target: {100 * miss_b:.1f}% of tasks")
    print("   tau  tasks  predicted  measured      sem     gap   within tol")
    for tau in taus:
        arr = arr_b[("full", tau)] * step
        per_seed = (arr.sum(1) + c_r_full * (arr.shape[1] // tau)) / arr.shape[1]   # every cycle pays C_R once
        meas, pred = float(per_seed.mean()), float(g_pred[tau - 1])
        gap = meas / pred - 1
        full[tau] = {"tau": tau, "tasks": int(arr.shape[1]), "predicted": pred,
                     "predicted_sem": float(g_pred_sem[tau - 1]), "measured": meas,
                     "measured_sem": float(sem(per_seed)), "gap": gap, "ok": bool(abs(gap) <= args.tol)}
        print(f"  {tau:4d}  {arr.shape[1]:5d}   {G(pred)}  {G(meas)} {G(sem(per_seed))}  {100 * gap:+5.1f}%   "
              f"{'yes' if abs(gap) <= args.tol else 'NO'}")
    n_ok = sum(r["ok"] for r in full.values())
    print(f"  Claim 1: {n_ok} of {len(full)} intervals are within {100 * args.tol:.0f}% of the predicted curve.")

    claim2 = {}
    for name in ("tau_naive", "tau_naive_rising"):
        if terms["tau_rule"] and terms[name] and terms[name] != terms["tau_rule"]:
            a, b = full[terms["tau_rule"]], full[terms[name]]
            claim2[name] = {"rule_cost": a["measured"], "naive_cost": b["measured"],
                            "rule_wins": bool(a["measured"] < b["measured"]),
                            "gap_in_sem": float((b["measured"] - a["measured"]) /
                                                max(1e-9, math.hypot(a["measured_sem"], b["measured_sem"])))}
            label = "naive rule" if name == "tau_naive" else "naive rule, once P rises"
            print(f"  Claim 2 ({label}): Equation 5 interval {a['tau']} costs {G(a['measured'])}; "
                  f"interval {b['tau']} costs {G(b['measured'])}. "
                  f"Equation 5 {'wins' if claim2[name]['rule_wins'] else 'does NOT win'} "
                  f"({claim2[name]['gap_in_sem']:+.1f} standard errors).")
    if not claim2:
        print("  Claim 2: the two rules give the same interval here, so they cannot be compared.")

    arr_c, miss_c = collect(res_bc, "C")
    distilled = {}
    if budgets:
        print(f"\n[Phase C] distilled reset. Missed target: {100 * miss_c:.1f}% of tasks")
        ref_tau = max(distill_taus)
        for d in budgets:
            c_r = float(flops["build"] + d * flops["distill_step"])
            ref = arr_c[(f"distill{d}", ref_tau)] * step
            # cost by age after a distilled reset, from the longest interval (cycle 1 dropped)
            by_pos_ref = ref.reshape(ref.shape[0], -1, ref_tau)[:, 1:, :].mean((0, 1))
            rows = []
            for tau in distill_taus:
                arr = arr_c[(f"distill{d}", tau)] * step
                cyc = arr.reshape(arr.shape[0], -1, tau)[:, 1:, :]       # drop cycle 1: it starts from scratch
                per_seed = (c_r + cyc.sum(2)).mean(1) / tau              # Equation 3, measured
                by_cycle = (c_r + cyc.sum(2)).mean(0) / tau
                drift = float(np.polyfit(np.arange(len(by_cycle)), by_cycle, 1)[0] / by_cycle.mean()) \
                    if len(by_cycle) >= 3 else float("nan")
                rows.append({"tau": tau, "cycles": int(cyc.shape[1]), "measured": float(per_seed.mean()),
                             "measured_sem": float(sem(per_seed)), "drift_per_cycle": drift})
            for r in rows:                                               # predict shorter intervals from the longest
                r["predicted"] = float((c_r + by_pos_ref[:r["tau"]].sum()) / r["tau"]) if r["tau"] < ref_tau else None
                r["gap"] = r["measured"] / r["predicted"] - 1 if r["predicted"] else None
            early = float(np.maximum(by_pos_ref[:terms["cheapest_age"]] - terms["baseline"], 0).sum())
            best = min(rows, key=lambda r: r["measured"])
            distilled[d] = {"distill_steps": d, "C_R": c_r, "early_learning_cost": early, "best_tau": best["tau"],
                            "best_cost": best["measured"], "rows": rows, "cost_by_age": by_pos_ref.tolist()}
            print(f"  budget {d} steps: C_R = {G(c_r)} | early learning cost inside P = {G(early)} "
                  f"(full reset: {G(terms['early_learning_cost'])})")
            print("     tau  cycles  measured      sem  predicted from longest   gap   drift per cycle")
            for r in rows:
                pred = G(r["predicted"]) if r["predicted"] else "       -"
                gap = f"{100 * r['gap']:+5.1f}%" if r["gap"] is not None else "     -"
                print(f"    {r['tau']:4d}  {r['cycles']:6d}  {G(r['measured'])} {G(r['measured_sem'])}  {pred:>21s} "
                      f"{gap}  {100 * r['drift_per_cycle']:+14.1f}%")
            print(f"     best measured interval: {best['tau']} at {G(best['measured'])} per task")
        if len(budgets) >= 2:
            lo, hi = distilled[min(budgets)], distilled[max(budgets)]
            word = "shorter than" if lo["best_tau"] < hi["best_tau"] else \
                   "the same as" if lo["best_tau"] == hi["best_tau"] else "LONGER than"
            print(f"  Claim 3: the cheaper budget (C_R {G(lo['C_R'])}) has a best interval of {lo['best_tau']}, "
                  f"{word} the dearer budget's {hi['best_tau']} (C_R {G(hi['C_R'])}).")
            print("           Cheaper distillation also transfers less, so early learning cost changes too.")
        print("  A drift near zero means a distilled reset restores the network each time.")
        print("  A positive drift means it does not, and Equation 3 does not apply to it.")

    # ---------------- Save ----------------
    out = {"config": vars(args), "device": device, "flops": flops, "unit": "FLOPs",
           "cost_by_age": cost.tolist(), "cost_by_age_sem": sem(runs).tolist(),
           "g_pred": g_pred.tolist(), "g_pred_sem": g_pred_sem.tolist(),
           "C_R_full": c_r_full, "tau_curve_min": tau_curve, "paper_terms": terms,
           "never_reset_cost": float(cost.mean()),
           "missed_target": {"A": miss_a, "B": miss_b, "C": miss_c},
           "claim1_within_tol": [n_ok, len(full)], "claim2": claim2,
           "full_reset": list(full.values()), "distilled_reset": list(distilled.values()),
           "raw_steps": [{k: r[k] for k in ("phase", "arm", "tau", "seed", "steps")} for r in res_a + res_bc]}
    with open(f"{args.out}_results.json", "w") as f:
        json.dump(out, f)

    # ---------------- Plot ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ink, muted = "#191919", "#666666"
        series = ["#257de0", "#f47230", "#00b894"]      # full reset, then distillation budgets
        markers = ["o", "s", "^"]
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b8b8b8", "axes.labelcolor": ink,
                             "xtick.color": "#b8b8b8", "ytick.color": "#b8b8b8",
                             "xtick.labelcolor": ink, "ytick.labelcolor": ink,
                             "axes.spines.top": False, "axes.spines.right": False})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ages = np.arange(args.ages)
        ax1.plot(ages, cost / 1e9, color=ink, lw=1.2, label="Cost of a task at this age")
        ax1.fill_between(ages, (cost - sem(runs)) / 1e9, (cost + sem(runs)) / 1e9, color=ink, alpha=0.18, lw=0)
        ax1.axhline(terms["baseline"] / 1e9, color=muted, ls=(0, (2, 2)), lw=1,
                    label="Baseline (healthy, fully trained)")
        ax1.set_xlabel("Age (tasks since the last reset)")
        ax1.set_ylabel(r"FLOPs per task ($10^9$)")
        ax1.set_title("(a) Cost by age, no reset", loc="left", fontsize=10)
        ax1.legend(frameon=False, fontsize=8)

        x = np.arange(1, args.ages + 1)
        ax2.plot(x, g_pred / 1e9, color=ink, lw=1.5, label="Predicted, full reset (Equation 3)")
        ax2.fill_between(x, (1 - args.tol) * g_pred / 1e9, (1 + args.tol) * g_pred / 1e9, color=ink, alpha=0.13,
                         lw=0, label=f"±{100 * args.tol:.0f}%")
        rows = list(full.values())
        ax2.errorbar([r["tau"] for r in rows], [r["measured"] / 1e9 for r in rows],
                     yerr=[r["measured_sem"] / 1e9 for r in rows], fmt=markers[0], ms=5.5, capsize=3,
                     color=series[0], mec="white", mew=0.8, label="Measured, full reset")
        for i, d in enumerate(budgets[:2], start=1):
            rows = distilled[d]["rows"]
            ax2.errorbar([r["tau"] for r in rows], [r["measured"] / 1e9 for r in rows],
                         yerr=[r["measured_sem"] / 1e9 for r in rows], fmt=markers[i], ms=5.5, capsize=3,
                         color=series[i], mec="white", mew=0.8, label=f"Measured, distilled reset ({d} steps)")
        if terms["tau_rule"]:
            ax2.axvline(terms["tau_rule"], color=muted, ls=(0, (4, 2)), lw=1,
                        label=f"Equation 5 interval = {terms['tau_rule']}")
        ax2.set_xscale("log")
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 400) if t <= args.ages]
        ax2.set_xticks(ticks, [str(t) for t in ticks])
        ax2.minorticks_off()
        ax2.set_ylim(0.9 * g_pred.min() / 1e9, 2.2 * g_pred.min() / 1e9)
        ax2.set_xlabel("Reset interval (tasks)")
        ax2.set_ylabel(r"Mean FLOPs per task ($10^9$)")
        ax2.set_title("(b) Mean cost against reset interval", loc="left", fontsize=10)
        ax2.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{args.out}_plot.pdf")
        fig.savefig(f"{args.out}_plot.png", dpi=200)
    except ImportError:
        print("matplotlib not installed; skipped the plot")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved {args.out}_results.json and {args.out}_plot.pdf/.png")


if __name__ == "__main__":
    main()
