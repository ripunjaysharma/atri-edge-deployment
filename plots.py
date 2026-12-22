import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OPTIMIZERS = [
    ("O1 SGD", "models/v2_student_log.json"),
    ("O2 Adam", "models/o2_adam_log.json"),
    ("O3 NAdam", "models/o3_nadam_log.json"),
]

# rows in the order of the results table
ROWS = ["V0", "V1", "V2", "V3", "V4", "V5", "T1", "T2", "T3", "C1-0.80", "C1-0.90", "C1-0.95"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_optimizers(out_dir):
    # one figure, two panels: training loss on the left, validation accuracy on the right
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for name, path in OPTIMIZERS:
        history = load_json(path)["history"]
        epochs = [h["epoch"] for h in history]
        ax_loss.plot(epochs, [h["train_loss"] for h in history], label=name)
        ax_acc.plot(epochs, [h["val_acc"] for h in history], label=name)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("training loss")
    ax_loss.set_title("Training loss")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("validation accuracy (%)")
    ax_acc.set_title("Validation accuracy")
    ax_loss.legend()
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "optimizers.png"), dpi=150)
    plt.close(fig)


def plot_pareto(out_dir):
    # accuracy against p95 latency, one point per row of the results table
    points = []
    for row in ROWS:
        r = load_json(f"models/results/{row}.json")
        points.append((row, r["p95_ms"], r["acc"]))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, p95, acc in points:
        marker = "o"
        if name.startswith("T"):
            marker = "s"
        elif name.startswith("C1"):
            marker = "^"
        ax.scatter(p95, acc, marker=marker, s=50)
        # the three cascade points sit almost on top of each other, so label them once
        if name.startswith("C1"):
            if name != "C1-0.80":
                continue
            name = "C1 (0.80, 0.90, 0.95)"
            offset = (6, -12)
        else:
            offset = (5, 4)
            if name == "V2":
                offset = (-14, 8)
        ax.annotate(name, (p95, acc), textcoords="offset points", xytext=offset, fontsize=8)

    # the PDF target lines: p95 <= 2 ms, and no more than 3 points below V0
    v0_acc = dict((n, a) for n, _, a in points)["V0"]
    ax.axvline(2.0, color="gray", linestyle="--", linewidth=1)
    ax.axhline(v0_acc - 3.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("p95 latency, batch 1 (ms, log scale)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy against p95 latency")
    ax.text(2.1, 36, "p95 = 2 ms", fontsize=8, color="gray")
    ax.text(0.14, v0_acc - 2.8, "V0 accuracy - 3 points", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pareto.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="plots")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plot_optimizers(args.out_dir)
    plot_pareto(args.out_dir)
    print("saved optimizers.png and pareto.png in", args.out_dir)


if __name__ == "__main__":
    main()
