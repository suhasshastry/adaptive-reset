# adaptive-reset

Experiments for the paper "When Should an Adaptive System Reset? Locality, Renewal, and Modular Turnover" by Suhas Shastry (in preparation).

## The idea

A system that keeps learning also ages. Let `P(t)` be its extra cost rate at age `t`, compared with a healthy, fully trained copy. A reset costs `C_R` and puts the age back to zero.

- **Average cost.** Resetting every `tau` gives the average cost `g(tau) = [C_R + integral of P from 0 to tau] / tau`.
- **Reset rule.** The best `tau` is the first one where `integral of [P(tau) - P(t)] dt >= C_R`. This is the classical replacement rule.
- **Local and global resets.** If damage stays inside parts and a local reset does not disturb other parts, resetting parts beats resetting the whole. Damage in the links between parts still needs rare whole resets.

The paper tests three predictions, each with a failure condition. Each script here tests one.

## The three tests

| Script | What it tests | Status |
|---|---|---|
| `scripts/prediction1.py` | Reset interval in continual learning (Permuted MNIST, small MLP, cost in FLOPs) | Full run done |
| `scripts/prediction2.py` | Age limit in a small digital replicator (NumPy only; not Avida) | Full run done |
| `scripts/prediction3.py` | Local against global resets in a colony of copying cells (NumPy only) | Full run done |

The full report is in [RESULTS.md](RESULTS.md). It gives every number, the limits of each test, and what failed.

## Results in brief

Costs for prediction 1 are in units of 10^9 FLOPs per task. Each number is a mean over 10 seeds.

**Prediction 1**

- Cost by age is U-shaped. It falls from 157 for a fresh network to a baseline of 41, then rises to 112 by age 400.
- The measured mean cost is within 5% of the predicted curve at all 11 reset intervals. The largest gap is 1.3%.
- The reset rule gives an interval of 55 tasks. It costs 47.7 per task. Never resetting over 400 tasks costs 77.4.
- The naive rule resets after every task and costs 157.1. Applied only once `P` rises, it gives 22 tasks and costs 51.8.
- Cheaper distillation did not shorten the best interval. Both budgets had their best measured interval at 50 tasks.

**Prediction 2**

- The measured loss is within 10% of the predicted curve at all 9 age limits.
- The rule predicts a best age limit of 4292 cycles. The lowest measured loss is at 4000, the nearest limit tested.
- The measured loss sits about 7% above the prediction in the middle of the range. This is the copy left unfinished at death, which the formula has no term for.
- When a repair trait evolves, a longer allowed life selects for more repair, and the best age limit moves.

**Prediction 3**

- With damage only inside cells, local turnover ties with global resets when the cells are alike. It saves 4%, 12%, and 19% when the two cell types age 4, 16, and 64 times apart. The predicted savings are the same to within 0.1 points.
- When a local reset disturbs other cells, global resets win from the predicted strength on.
- With damage in shared structure, local turnover plus a rare global reset costs least at the predicted interval. Every measured cost is within 1.5% of the prediction.
- The colony is built to meet the theory's conditions, so this pass is weak evidence.

Stage 1 of prediction 2 is built to meet the rule's assumptions, so its pass is weak evidence. A full reset in prediction 1 gives exactly a fresh network, so its close match is also expected.

## How to run

Python 3.10 or later. Install the packages in `requirements.txt`. The scripts download MNIST into `./data` on first use.

Run from the top folder of the repo:

```
python scripts/prediction2.py --out results/pred2                              > results/pred2_run.log 2>&1
python scripts/prediction1.py --out results/pred1 --device cuda --workers 6    > results/pred1_run.log 2>&1
python scripts/prediction3.py --out results/pred3 --workers 6                  > results/pred3_run.log 2>&1
```

Add `--quick` to any script for a small run that checks everything works.

The saved runs of predictions 1 and 2 were made before the files were sorted into folders, with scripts and outputs side by side. The code is the same. That is why their logs name the output files without the `results/` folder.

Run times on one RTX 2070 with 8 CPU cores: about 3 minutes for `prediction2.py`, 74 minutes for `prediction1.py`, and 14 minutes for `prediction3.py` (CPU only).

## Layout

| Path | What it is |
|---|---|
| `RESULTS.md` | The results report |
| `scripts/prediction1.py`, `prediction2.py`, `prediction3.py` | The experiments |
| `scripts/make_schematic.py` | Draws the schematic figure of the paper from its equations. Uses no data. |
| `scripts/make_task_example.py`, `results/task_example.*` | Draws one MNIST digit as it is and under the pixel permutations of two tasks, for the Test 1 figure |
| `results/pred*_run.log` | Printed output of each full run |
| `results/pred*_results.json` | Raw numbers of each run |
| `results/pred*_plot.pdf`, `results/pred*_plot.png` | Plots of each run |
| `results/pred2_gen800_*` | A second run of prediction 2 with 800 generations in stage 2 instead of 400 |

## License

MIT. See `LICENSE`.
