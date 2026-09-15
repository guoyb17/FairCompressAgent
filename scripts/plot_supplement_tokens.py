"""Plot observed completion lengths; no generated or imputed token measurements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from faircompressagent.experiments.store import read_json


def load(root, controller):
    rows = []
    for path in root.glob(f"search/{controller}-*/calls/*.json"):
        record = read_json(path)
        response = record.get("response", {})
        tokens = (response.get("usage") or {}).get("completion_tokens")
        if tokens is not None:
            rows.append((tokens, any(c.get("finish_reason") == "length" for c in response.get("choices", []))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=Path("runs/experiment-20260912"))
    parser.add_argument("--supplement", type=Path, default=Path("runs/supplement-max-provider-20260912"))
    args = parser.parse_args()
    destination = Path("docs/results") / args.supplement.name
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True)
    colors = {"oneshot": "#7c3aed", "agent": "#0284c7"}
    finished = sum(1 for controller in colors for _ in args.supplement.glob(f"search/{controller}-*/result.json"))
    supplement_title = "Provider-maximum supplement" if finished == 12 else f"Supplement in progress ({finished}/12 sessions)"
    for ax, root, title, cap in zip(axes, (args.original, args.supplement),
        ("Original configuration", supplement_title), (8192, 65536), strict=True):
        for controller, color in colors.items():
            rows = load(root, controller)
            values = np.sort([r[0] for r in rows])
            if not len(values):
                continue
            x = np.concatenate(([16], values, [85000]))
            y = np.concatenate(([0], np.arange(1, len(values)+1)/len(values), [1]))
            ax.step(x, y, where="post", color=color,
                linewidth=1.7, label=f"{controller} (n={len(values)}; length={sum(r[1] for r in rows)})")
            for value in sorted({r[0] for r in rows if r[1]}):
                ax.scatter([value], [np.count_nonzero(values <= value)/len(values)], color=color, marker="x", s=45, zorder=4)
        ax.axvline(cap, color="#475569", linestyle="--", linewidth=1)
        ax.text(cap * .91, .06, f"Allowance: {cap:,}", rotation=90, ha="right", va="bottom", color="#475569", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set(xlim=(16, 85000), ylim=(0, 1.05), title=title,
            xlabel="Reported completion tokens per response (log scale)")
        ax.set_xticks([32, 128, 512, 2048, 8192, 32768, 65536], ["32", "128", "512", "2K", "8K", "32K", "64K"])
        ax.grid(alpha=.18)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Empirical cumulative fraction of responses")
    fig.suptitle("Observed LLM completion lengths in controller replay", fontsize=11)
    fig.text(.5, .015, "Completion includes provider-counted reasoning; × marks censored length termination.\nConfigurations also differ in reasoning policy and one-shot instructions; this is not a causal cap ablation.",
        ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(destination / "completion-lengths.png", dpi=220)
    fig.savefig(destination / "completion-lengths.pdf")
    plt.close(fig)
    print(destination / "completion-lengths.png")


if __name__ == "__main__":
    main()
