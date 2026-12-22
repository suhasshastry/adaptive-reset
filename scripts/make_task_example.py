"""Draws the example of a Permuted MNIST task for the paper's Test 1 figure.

One MNIST digit is shown as it is, and under the fixed random pixel
permutations of two different tasks. Uses the data that prediction1.py downloads.

Run:  python scripts/make_task_example.py --out results/task_example
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from prediction1 import get_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="results/task_example")
    ap.add_argument("--digit", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    x, y, _, _ = get_data(a.data_dir, "cpu")
    img = x[int((y == a.digit).nonzero()[0])]             # the first example of the digit
    gen = torch.Generator().manual_seed(a.seed)
    perms = [torch.randperm(784, generator=gen) for _ in range(2)]
    panels = [("Original image", img), ("As the network sees it in one task", img[perms[0]]),
              ("As the network sees it in the next task", img[perms[1]])]

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
    for ax, (title, v) in zip(axes, panels):
        ax.imshow(v.view(28, 28), cmap="gray_r", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"One Permuted MNIST example. The label is {a.digit} in all three.", fontsize=10, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=150)
    print(f"Wrote {a.out}.pdf and {a.out}.png")


if __name__ == "__main__":
    main()
