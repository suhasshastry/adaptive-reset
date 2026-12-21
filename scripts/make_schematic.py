"""Figure 1: analytical illustration of the reset rule and of hierarchical turnover.

No data and no simulation. Every curve comes from the paper's equations with
chosen example functions:
  (a) P(t) = A exp(-t/s) + a t   (early relearning cost, then ageing)
      g(tau) from Equation 3, tau* from Equation 5, for two reset costs.
  (b) Linear ageing in two parts and in the links. Each reset interval is the
      best one from Equation 5: tau = sqrt(2 c / a).

Run:  python make_schematic.py      ->  reset_schematic.pdf
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

INK, MUTED, RULE = "#191919", "#666666", "#b8b8b8"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "axes.edgecolor": RULE, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})

fig = plt.figure(figsize=(6.5, 3.0))
grid = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.08], wspace=0.24, hspace=0.42,
                        left=0.06, right=0.985, top=0.91, bottom=0.15)

# ---------------- (a) the reset rule ----------------
A, s, a = 3.0, 1.5, 0.25


def P(t):
    return A * np.exp(-t / s) + a * t


def integral_P(t):
    return A * s * (1.0 - np.exp(-t / s)) + a * t ** 2 / 2.0


def g(tau, c_r):                       # Equation 3
    return (c_r + integral_P(tau)) / tau


def best_age(c_r):                     # Equation 5: tau P(tau) - integral of P = C_R
    return brentq(lambda tau: tau * P(tau) - integral_P(tau) - c_r, 0.5, 200.0)


ax = fig.add_subplot(grid[:, 0])
t = np.linspace(0.02, 16.0, 800)
ax.plot(t, P(t), color=INK, lw=1.6, label=r"$P(t)$, excess cost rate", zorder=3)
cases = [(4.0, BLUE, r"low $C_R$"), (12.0, ORANGE, r"high $C_R$")]
stars = []
for c_r, color, name in cases:
    ax.plot(t, g(t, c_r), color=color, lw=1.6, label=rf"$g(\tau)$, cycle average, {name}", zorder=2)
    tau_star = best_age(c_r)
    stars.append(tau_star)
    ax.plot([tau_star, tau_star], [0, P(tau_star)], color=RULE, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot(tau_star, P(tau_star), "o", ms=5.5, color=color, mec="white", mew=1.2, zorder=4)
    ax.text(15.7, g(15.7, c_r) - 0.1, name, color=INK, va="top", ha="right", fontsize=7.5)

ax.set_xlim(0, 16.0)
ax.set_ylim(0, 5.4)
ax.set_xticks([0] + stars)
ax.set_xticklabels(["0", r"$\tau^*_{\mathrm{low}}$", r"$\tau^*_{\mathrm{high}}$"])
ax.set_yticks([0])
ax.set_xlabel(r"Age $t$, or reset age $\tau$", labelpad=1)
ax.set_ylabel("Cost rate (arbitrary units)")
ax.set_title("(a) Best reset age", loc="left", fontsize=8.5, color=INK, pad=6)
ax.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.6, labelspacing=0.3,
          borderaxespad=0.0)

# ---------------- (b) hierarchical turnover ----------------
rows = [  # label, ageing rate, reset cost
    (r"Part 1, $P_1(t_1)$", 1.00, 0.50, r"$\tau_1$"),
    (r"Part 2, $P_2(t_2)$", 0.35, 0.92575, r"$\tau_2$"),
    (r"Links, $P_{\mathrm{link}}(t)$", 0.06, 3.00, r"$T$"),
]
intervals = [np.sqrt(2.0 * c / rate) for _, rate, c, _ in rows]   # Equation 5, linear ageing
T = intervals[-1]
t_end = 2.2 * T


def sawtooth(rate, period, local):
    """Excess cost that grows at `rate` and is cleared every `period`.
    A local clock also restarts at every global reset."""
    xs, ys = [], []
    start = 0.0
    while start < t_end:
        stop = min(start + period, t_end)
        if local:                      # a global reset cuts the local cycle short
            stop = min(stop, (np.floor(start / T + 1e-9) + 1) * T)
        xs += [start, stop, stop]
        ys += [0.0, rate * (stop - start), 0.0]
        start = stop
    return np.array(xs[:-1]), np.array(ys[:-1])


axes_b = [fig.add_subplot(grid[i, 1]) for i in range(3)]
for i, (axb, (label, rate, _, symbol), period) in enumerate(zip(axes_b, rows, intervals)):
    xs, ys = sawtooth(rate, period, local=(i < 2))
    axb.plot(xs, ys, color=INK, lw=1.2, solid_joinstyle="miter")
    for k in (1, 2):
        axb.axvline(k * T, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axb.set_xlim(0, t_end)
    axb.set_ylim(0, 1.5)
    axb.set_yticks([0])
    axb.set_xticks([0, T, 2 * T])
    axb.set_xticklabels(["0", r"$T$", r"$2T$"] if i == 2 else [])
    axb.text(0.0, 1.5, label, color=INK, va="top", ha="left", fontsize=7.5)
    # mark one interval of this row
    y_mark = rate * period + 0.16
    x0 = T + (0.0 if i < 2 else -T)
    axb.annotate("", xy=(x0, y_mark), xytext=(x0 + period, y_mark),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.6, shrinkA=0, shrinkB=0))
    axb.text(x0 + period + 0.25 if i < 2 else x0 + period / 2, y_mark + (0.0 if i < 2 else 0.1), symbol,
             color=INK, va="center" if i < 2 else "bottom", ha="left" if i < 2 else "center", fontsize=7.5)
axes_b[0].set_title("(b) Hierarchical turnover", loc="left", fontsize=8.5, color=INK, pad=6)
axes_b[2].text(T + 0.3, 1.5, "global reset", color=MUTED, va="top", ha="left", fontsize=7)
axes_b[2].set_xlabel("Time", labelpad=1)

fig.savefig("reset_schematic.pdf")
print("tau* low, high:", [round(x, 2) for x in stars], "| intervals tau_1, tau_2, T:", [round(x, 2) for x in intervals])
