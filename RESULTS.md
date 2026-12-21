# Results of the three tests

Run on 2026-12-20. All three scripts ran in full with their default settings. No script, parameter, threshold, seed, or analysis step was changed.

## Summary

| Test | Claim | Verdict |
|---|---|---|
| 1 | Measured cost is within 5% of the predicted curve | Passed, 11 of 11 intervals |
| 1 | The Equation 5 interval beats the naive-rule interval | Passed, both versions of the naive rule |
| 1 | Cheaper distillation gives a shorter best interval | Failed. Both budgets had the same best interval |
| 2 | Measured loss is within 10% of the predicted curve | Passed, 9 of 9 age limits |
| 2 | Loss is lowest near the Equation 5 limit | Passed |
| 3 | Stage 1: costs within 10% of the prediction | Passed. Largest gap 0.2% |
| 3 | Stage 1: saving of local turnover is zero for like cells and grows as predicted | Passed |
| 3 | Stage 2: costs within 10% of the prediction | Passed. Largest gap 2.2% |
| 3 | Stage 2: winner as predicted at every side-effect strength that is not too close | Passed. 7 match, 2 too close to count |
| 3 | Stage 3: Equation 7 within 10% at every global interval | Passed. Largest gap 1.5% |
| 3 | Stage 3: lowest cost at or next to the predicted best interval | Passed |
| 3 | Stage 3: two levels beat global resets alone and local turnover alone | Passed |
| 3 | Stage 3: faster cell ageing leaves the best global interval in place | Passed |
| 3 | Stage 3: no global reset pays when link damage levels off | Passed |

The two passes in Test 1 and the passes in Tests 2 and 3 are weak evidence. Each test is close to automatic by its design. The sections below say why.

## Machine and software

| Item | Value |
|---|---|
| CPU | Intel Core i7-9700K, 8 cores |
| GPU | NVIDIA RTX 2070, 8 GB |
| Python | 3.10.12 |
| torch | 2.14.1+cu130 |
| numpy | 2.2.6 |
| matplotlib | 3.10.9 |

The laptop used Python 3.11.9, torch 2.16.0, numpy 2.4.6, and matplotlib 3.11.2. The desktop had only Python 3.10, and these are the newest versions that support it. Test 2 still gave the laptop's numbers exactly.

**Device choice.** The quick run of `prediction1.py` was timed three ways.

| Setting | Time |
|---|---|
| `--device cpu --workers 6` | 6.1 min |
| `--device cuda --workers 1` | 5.5 min |
| `--device cuda --workers 6` | 1.6 min |

The GPU with 6 workers was used for Test 1. The three timings are not for the same amount of work. The CPU run had 10 reset streams and the GPU runs had 14, because CPU and GPU draw different random numbers and so found different rule intervals. This makes the GPU lead larger, not smaller.

**File layout.** The runs were made with the scripts and outputs in one folder. Afterwards the scripts were moved to `scripts/` and the outputs to `results/`. The commands below are the ones that were run.

## Test 1: reset interval in continual learning

### Prediction

At every tested reset interval the measured mean FLOPs per task lies within 5% of the Equation 3 curve, the Equation 5 interval beats the naive-rule interval, and cheaper distillation shifts the best interval shorter.

### Setup

- **Command:** `python prediction1.py --device cuda --workers 6 > pred1_run.log 2>&1`
- **Device:** GPU, 6 workers.
- **Seeds:** 10 per interval. Phase A uses seeds 0 to 9. Phases B and C use other seeds (10000 and up, 20000 and up).
- **Size:** 220 streams, 58,270 tasks.
- **Run time:** 74.3 min.
- **Changes:** none. The first launch was stopped after 10 seconds and started again as a detached process. It had produced no output.

### Result

All costs are in units of 10^9 FLOPs per task. No task missed the target in any phase. The longest task took 1,020 steps, far below the cap of 5,000.

**Phase A, no reset.**

- A fresh network needs 157.15 for its first task. The baseline is 41.22. The last 10 tasks of 400 cost 111.73.
- Cost is lowest at age 14. After that it rises by about 0.19 per task, which is 0.46% of the baseline.
- The early learning cost inside `P` is 224.09, equal to 5.4 baseline tasks.
- `C_R` of a full reset is 1.18 × 10^5 FLOPs. This is build cost only.
- Equation 5 gives an interval of 55. The lowest point of the predicted curve is also 55, at 47.46.
- The curve is flat near its lowest point. Every interval from 41 to 67 is within 1% of it.
- The naive rule gives 1. Applied only once `P` rises, it gives 22.
- Never resetting over 400 tasks costs 77.37, which is 63% above the best.

**Phase B, full reset.**

| Interval | Predicted | Measured | Standard error | Gap |
|---|---|---|---|---|
| 1 | 157.15 | 157.13 | 0.17 | −0.0% |
| 5 | 79.36 | 79.88 | 0.09 | +0.7% |
| 10 | 62.37 | 62.96 | 0.09 | +0.9% |
| 20 | 52.38 | 52.94 | 0.11 | +1.1% |
| 22 | 51.33 | 51.83 | 0.08 | +1.0% |
| 30 | 49.16 | 49.79 | 0.16 | +1.3% |
| 50 | 47.57 | 47.97 | 0.07 | +0.8% |
| 55 | 47.46 | 47.71 | 0.12 | +0.5% |
| 80 | 48.63 | 48.57 | 0.08 | −0.1% |
| 120 | 51.62 | 51.63 | 0.15 | +0.0% |
| 200 | 58.93 | 58.67 | 0.14 | −0.4% |

Claim lines as printed:

```
Claim 1: 11 of 11 intervals are within 5% of the predicted curve.
Claim 2 (naive rule): Equation 5 interval 55 costs    47.71; interval 1 costs   157.13. Equation 5 wins (+528.3 standard errors).
Claim 2 (naive rule, once P rises): Equation 5 interval 55 costs    47.71; interval 22 costs    51.83. Equation 5 wins (+28.4 standard errors).
```

- **Claim 1: passed.** The largest gap is +1.3%. The predicted curve has its own standard error of 0.2 to 1.1 at intervals 5 to 200. No gap is larger than 1.6 combined standard errors.
- **Claim 2: passed.** Against the naive rule as the paper states it, the win is trivial. The fair comparison is the naive rule applied once `P` rises. There the naive interval of 22 costs 8.6% more than the Equation 5 interval of 55.

**Phase C, distilled reset.**

| Budget | `C_R` | Early learning cost inside `P` | `C_R` plus early learning cost |
|---|---|---|---|
| Full reset | 0.0001 | 224.09 | 224.09 |
| 100 steps | 24.22 | 173.34 | 197.56 |
| 400 steps | 96.90 | 125.86 | 222.75 |

| Interval | Full reset | 100 steps | 400 steps |
|---|---|---|---|
| 10 | 62.96 ± 0.09 | 59.89 ± 0.07 | 63.86 ± 0.10 |
| 20 | 52.94 ± 0.11 | 51.74 ± 0.09 | 53.34 ± 0.09 |
| 30 | 49.79 ± 0.16 | 49.21 ± 0.14 | 49.77 ± 0.10 |
| 50 | 47.97 ± 0.07 | 47.97 ± 0.14 | 48.10 ± 0.16 |
| 80 | 48.57 ± 0.08 | 48.49 ± 0.17 | 48.61 ± 0.17 |

Claim line as printed:

```
Claim 3: the cheaper budget (C_R    24.22) has a best interval of 50, the same as the dearer budget's 50 (C_R    96.90).
```

- **Claim 3: failed.** The best measured interval is 50 for both budgets.
- **Drift per cycle** is between −0.6% and +0.1%. So a distilled reset restores the network each time, and Equation 3 applies to it.
- **Shorter intervals predicted from the longest one** match the measured cost within 0.4%, except +2.2% and +0.9% for the 400-step budget at intervals 10 and 20.

### Limits

- **Claim 1 is close to automatic.** A full reset gives exactly a fresh network. So Phase B repeats the start of Phase A on new seeds. The test shows that cost depends only on age since the reset. It does not test the rule on a reset that restores the network only in part.
- **Claim 3 used a coarse grid.** The intervals near the best one were 30, 50, and 80. A shift of a few tasks cannot be seen.
- **One benchmark, one network size, one learning rate.**
- **The minimum is flat.** Intervals from 41 to 67 cost within 1% of the best. A wrong interval in that range costs little.

## Test 2: age limit in a digital replicator

### Prediction

With mutations off, the CPU cycles lost per organism lie within 10% of Equation 3 at every age limit and are lowest near the Equation 5 limit. With mutations on, selection shifts `P` and `C_R` away from the static optimum.

### Setup

- **Command:** `python prediction2.py > pred2_run.log 2>&1`
- **Second run:** `python prediction2.py --generations 800 --out pred2_gen800 > pred2_gen800_run.log 2>&1`
- **Device:** CPU, one process. The script uses NumPy only.
- **Seeds:** 10 per age limit, 1,000 organisms per seed. Stage 2 has 5 populations of 200 per age limit.
- **Run time:** 175 s for the first run and 350 s for the second. The laptop took 80 s.
- **Changes:** none in the first run. The second run doubles the generations in stage 2, as the handoff notes allowed.

### Result

Every number in the laptop's table was reproduced exactly.

**Stage 1, mutations off.** `C_R` is 501 cycles. A young mature organism loses 1.79% of its cycles. Equation 5 gives a best age limit of 4292 cycles.

| Age limit | Predicted loss | Measured loss | Standard error | Gap | Copy unfinished at death |
|---|---|---|---|---|---|
| 500 | 100.27% | 100.46% | 0.04% | +0.2% | 0.20% |
| 1000 | 50.29% | 51.35% | 0.04% | +2.1% | 1.02% |
| 1500 | 34.21% | 35.77% | 0.03% | +4.6% | 1.48% |
| 2000 | 26.69% | 28.40% | 0.05% | +6.4% | 1.67% |
| 2500 | 22.69% | 24.37% | 0.05% | +7.4% | 1.67% |
| 3000 | 20.45% | 21.98% | 0.02% | +7.5% | 1.50% |
| 4000 | 18.72% | 20.00% | 0.04% | +6.8% | 1.16% |
| 5000 | 18.92% | 20.00% | 0.06% | +5.7% | 0.91% |
| 6000 | 20.15% | 21.10% | 0.03% | +4.7% | 0.72% |

Claim lines as printed:

```
Claim 1: 9 of 9 age limits are within 10% of the prediction.
Claim 2: the lowest measured loss is at 4000 (20.00%). The tested limit nearest the predicted best (4292) is 4000 (20.00%). They agree within noise.
```

- **Claim 1: passed.** Every gap is positive, and the largest is +7.5%.
- **Claim 2: passed.** The loss at 5000 is also 20.00%. So the lowest point lies between 4000 and 5000, as predicted.
- **The gap is the unfinished copy.** Measured minus predicted loss is 0.18 to 1.72 percentage points. The copy left unfinished at death is 0.20 to 1.67 points. The two match within 0.1 point up to age limit 3000, and within 0.25 point above it. Equation 3 has no term for this cost.

**Stage 2, mutations on.**

| Imposed limit | Evolved repair, 400 generations | Evolved repair, 800 generations | Best repair by search | `C_R` after, 400 / 800 | Best limit after, 400 / 800 |
|---|---|---|---|---|---|
| 2100 | 0.65 ± 0.03 | 0.67 ± 0.02 | 0.65 | 361 / 370 | 2699 / 2850 |
| 4300 | 1.29 ± 0.05 | 1.22 ± 0.05 | 1.20 | 617 / 588 | 5660 / 5339 |
| 8600 | 1.94 ± 0.02 | 2.15 ± 0.04 | 2.10 | 879 / 962 | beyond 9000 / beyond 9000 |

- **Repair rises with the imposed age limit** in both runs. A longer allowed life selects for more repair.
- **At 400 generations the 8600 limit had not reached the search optimum.** The script flagged it. At 800 generations all three limits are within 0.05 of the search optimum.
- **The best age limit moves after evolution.** Before evolution it is 4292. Under the short imposed limit it falls. Under the other two it rises.

### Limits

- **Stage 1 is built to meet the rule's assumptions.** The error rate depends only on age, and death restores the organism fully. So the pass is weak evidence. The one effect that was not built in is the unfinished copy.
- **This is not Avida.** It is a small world written for this test.
- **Stage 2 has no pass or fail condition.** It describes what selection does.
- **The age limits are coarse** near the best one: 3000, 4000, 5000.

## Test 3: local against global resets in a digital colony

### Prediction

Take a system of parts that age at their own rates. Measure the cost by age of each kind of part alone, and the link damage alone. The paper's section on local and global resets then predicts the cost of every reset policy, and which policy wins. The nine claims are listed in the summary table. They and their thresholds are in the script, which was fixed before the full run.

### Setup

```
python scripts/prediction3.py --workers 6 --out results/pred3 > results/pred3_run.log 2>&1
```

- **World.** A colony has 8 cells, 4 of each of two types. A cell spends 100 cycles maturing. It then makes a product of 50 instructions again and again, one instruction per cycle. An error spoils the product in progress.
- **Error rate.** For a cell of age `a` in a colony of age `t` it is `min(0.2, 1e-4 + alpha * a^1.5 + beta * t^1.5)`. The `alpha` term is damage inside the cell. The `beta` term is link damage, which replacing a cell does not clear.
- **Cell types.** `alpha` is 5e-8 for the fast type. For the slow type it is 1, 4, 16, or 64 times smaller.
- **Local reset.** One cell is replaced by a newborn at its lifetime. With side-effect strength `q`, each other cell of the colony loses its product in progress with probability `q`.
- **Global reset.** The whole colony is rebuilt and the link damage is cleared. In stage 3 this takes 2,000 cycles in which no cell works.
- **Cost.** Cycles lost per cell per cycle, measured from output.
- **Pieces.** Cost by age of each cell type alone, from 20,000 cells with no link damage. `P_link` from 20,000 cells that do not age.
- **Runs.** 640 runs of 200 colonies, 10 seeds per policy. 14.3 minutes on 6 CPU workers. Standard errors of the costs are at most 0.0001.

### Result

**Stage 1. Damage inside cells only.** Local turnover, each type on its own best lifetime, against a global reset at the best of five intervals.

| Ageing rates, times apart | Local lifetimes | Predicted saving | Measured saving |
|---|---|---|---|
| 1 | 1901, 1901 | 0.0% | 0.0% ± 0.0% |
| 4 | 1901, 3308 | 3.9% | 4.0% ± 0.0% |
| 16 | 1901, 5756 | 12.0% | 12.1% ± 0.0% |
| 64 | 1901, 9712 | 18.9% | 19.0% ± 0.1% |

All 24 measured costs are within 0.2% of the prediction.

**Stage 2. Side effects.** Ageing rates 16 times apart. The best global reset costs 0.0804. The predicted crossover is at `q` = 0.18.

| `q` | Local, predicted | Local, measured | Local against global, measured | Call |
|---|---|---|---|---|
| 0.00 | 0.0708 | 0.0707 | -12.1% | match |
| 0.05 | 0.0737 | 0.0735 | -8.5% | match |
| 0.10 | 0.0764 | 0.0762 | -5.3% | match |
| 0.15 | 0.0791 | 0.0788 | -2.1% | too close to count |
| 0.20 | 0.0817 | 0.0812 | +1.0% | too close to count |
| 0.30 | 0.0868 | 0.0862 | +7.2% | match |
| 0.40 | 0.0919 | 0.0910 | +13.1% | match |
| 0.60 | 0.1012 | 0.0997 | +24.0% | match |
| 1.00 | 0.1184 | 0.1158 | +44.0% | match |

A point is too close to count when the predicted gap is under 2%. The two such points still went the predicted way. The predicted cost is a little too high at large `q`, by up to 2.2%.

**Stage 3. Link damage on.** Local turnover at the best lifetimes, plus a global reset every `T` cycles.

| `T` | Main case, predicted | Main case, measured | Cells age twice as fast, measured | Link damage levels off, measured |
|---|---|---|---|---|
| 14,600 | 0.2036 | 0.2064 | 0.2247 | 0.2064 |
| 24,300 | 0.1573 | 0.1567 | 0.1773 | 0.1545 |
| 34,000 | 0.1413 | 0.1409 | 0.1625 | 0.1340 |
| 41,300 | 0.1366 | 0.1361 | 0.1570 | 0.1247 |
| 48,600 | 0.1354 | 0.1358 | 0.1564 | 0.1193 |
| 58,300 | 0.1370 | 0.1362 | 0.1572 | 0.1122 |
| 72,900 | 0.1437 | 0.1432 | 0.1638 | 0.1068 |
| 97,200 | 0.1618 | 0.1605 | 0.1812 | 0.1005 |
| 145,800 | 0.2110 | 0.2077 | 0.2273 | 0.0940 |

- **Best interval.** Equation 7 predicts 48,600 cycles in the main case. The lowest measured cost is at 48,600. The largest gap is 1.5%.
- **Two levels against one.** Two levels at 48,600 cost 0.1358. The best global reset alone costs 0.3427 (at an interval of 9,600). Local turnover with a global reset only every 145,800 cycles costs 0.2077.
- **Faster cell ageing.** The predicted best interval is 48,300. The lowest measured cost stays at 48,600. The largest gap in this case is 2.0%.
- **Link damage that levels off.** The prediction has no best interval: the cost still falls at the longest one. The measured cost falls at every step.

### Limits

- **The colony is built to meet the theory's conditions.** The error probabilities of a cell and of the links add, and every schedule is fixed. So this pass shows that the equations hold where their conditions hold. It does not show that a real learning system meets them.
- **A small run came first.** It used the same settings with 2 seeds and 40 colonies, to check the code. All nine claims held in it. Nothing was changed after it.
- **The stage 3 prediction has one small added step.** Link damage is counted only for the share of time a cell is mature, since a cell that is growing up makes no errors.
- **One set of parameters,** two cell types, and one kind of side effect.

## Anything unexpected

- **Distillation did not lower the best cost.** At interval 50 a full reset costs 47.97, the 100-step budget 47.97, and the 400-step budget 48.10. Distillation cuts early learning cost, but its own cost cancels the gain.
- **The 100-step budget helps at short intervals.** At interval 10 it costs 4.9% less than a full reset. The 400-step budget costs 1.4% more.
- **`C_R` alone does not set the best interval.** `C_R` rose from near 0 to 24 to 97, and the best interval stayed near 50 to 55. What stayed about the same is `C_R` plus early learning cost: 224, 198, and 223.
- **Small positive gaps in Test 1.** The measured cost is 0.5% to 1.3% above the prediction at intervals 5 to 55. Each gap is within 1.6 standard errors. I cannot say if it is real.
- **The interval-1 point is not visible in the Test 1 plot.** Its cost of 157 is above the top of the axis.

## What was verified and what was inferred

**Verified by running and reading the output:**

- All three full runs finished. All claim lines above are copied from the logs.
- Test 2 reproduces the laptop's table exactly.
- No task missed the target in Test 1. This was read from the logs and counted again from the raw step counts.
- All plots were looked at. Nothing odd was seen.
- Equation 5 and the lowest point of the predicted curve agree in Test 1. Both give 55.

**Computed by me from the saved result files, not printed by the scripts:**

- The standard errors of the gaps in Test 1.
- The range of intervals within 1% of the best.
- The ageing slope.
- The match between the gap and the unfinished copy in Test 2.
- A finer reading of Claim 3 in Test 1. The cost by age after a distilled reset, taken from the interval-80 streams, gives a predicted best interval of 55 for the 100-step budget and 60 for the 400-step budget. This is the direction the paper predicts. But both curves are flat: every interval from 46 to 71 and from 47 to 69 is within 0.5% of the best. So this does not settle the claim.

**Inferred from the code, not tested:**

- That results would be the same with the laptop's package versions. Only Test 2 could be compared.

## Mismatches between the paper's text and the experiments

- **What `C_R` holds in Prediction 1. Confirmed.** The prediction's text says `C_R` is the FLOPs "to train or distill a fresh network". The section "When to Reset" puts training inside `P(t)`. The script follows the section. So `C_R` of a full reset is 1.18 × 10^5 FLOPs, and the early learning cost of 2.24 × 10^11 FLOPs sits inside `P`.
- **The naive rule is trivial when `C_R` is near zero. Confirmed.** It fires at interval 1 and costs 157.13. Applied only once `P` rises, it gives 22 and costs 8.6% more than the Equation 5 interval. The paper's straight-line example says the naive rule is 29% too early and costs 6% more. Here it is 60% too early and costs 8.6% more.
- **Prediction 2 names Avida. Confirmed.** The test is a hand-written world.
- **New: "cheaper distillation shifts the best interval shorter".** The text treats distillation as a change in `C_R` only. In the run, a cheaper budget also raises early learning cost, and the two effects cancel.
- **New: the Data Availability statement** says the paper uses no data and no simulation code. That will no longer be true.

## Suggestions, not done

- **A finer distillation grid.** Test intervals such as 40, 45, 50, 55, 60, and 70 to see a small shift in Claim 3 of Test 1.
