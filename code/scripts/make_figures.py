"""Report figures from saved records.

    python code/scripts/make_figures.py [OUT_DIR]

Writes PDF (for LaTeX) and PNG (preview) to OUT_DIR, default thesis/figures. Every interval
is a 95% Wilson interval; every figure reads only files in code/results.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confidence_intervals import wilson  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
           / "thesis" / "figures")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # validated categorical slots 1-3
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def ci_err(k, n):
    lo, hi = wilson(k, n)
    p = k / n
    return 100 * p, [[100 * (p - lo)], [100 * (hi - p)]]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


def fig_reproduction():
    """RSA robust accuracy by patch size: paper, released gradient, correct gradient."""
    rel, ref = load("gate_a_bwdrel.json")["per_size"], load("gate_a_reference.json")["per_size"]
    paper = load("gate_a_released.json")["per_size"]
    sizes = sorted(int(s) for s in rel)
    n = 512
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    series = [("RSA paper (Table 1)", BLUE, "s", [paper[str(s)]["robust_acc_reference_table1"]
                                                  for s in sizes], False),
              ("Released code's gradient", ORANGE, "o", [rel[str(s)]["robust_acc_pct"]
                                                        for s in sizes], True),
              ("Correct gradient", AQUA, "D", [ref[str(s)]["robust_acc_pct"] for s in sizes], True)]
    for label, colour, marker, ys, ours in series:
        ax.plot(sizes, ys, color=colour, marker=marker, ls="--" if not ours else "-")
        if ours:
            for s, y in zip(sizes, ys):
                p, e = ci_err(round(y * n / 100), n)
                ax.errorbar(s, p, yerr=e, color=colour, capsize=2, lw=1, fmt="none")
        ax.annotate(label, (sizes[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8)
    ax.set(xticks=sizes, xlabel="Patch size (px)", ylabel="Robust accuracy (%)", ylim=(-3, 92),
           xlim=(7, 53))
    ax.set_title("RSA's published robustness appears only under the released gradient",
                 loc="left")
    fig.text(0, -0.08, "Same model, 512 images and predictions in both of our rows; only the "
             "gradient the attacker follows differs. Bars: 95% Wilson intervals.",
             color=INK2, fontsize=7.5)
    save(fig, "fig_reproduction")


def fig_selection():
    """Robust accuracy at 20 px: RSA, the oracle and Centred-Frozen RSA under each attack."""
    ci = {f["key"]: f for f in load("confidence_intervals.json")["figures"]}
    rows = [("released_grad", "RSA, released gradient"),
            ("correct_grad", "RSA, correct gradient"),
            ("oracle", "RSA given the true patch location (oracle)"),
            ("cf_usual", "Centred-Frozen RSA, usual attack"),
            ("cf_selection", "Centred-Frozen RSA, selection-aware attack"),
            ("cf_all", "Centred-Frozen RSA, all attacks combined")]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for i, (key, label) in enumerate(rows):
        f = ci[key]
        y = len(rows) - 1 - i
        ax.plot([0, f["pct"]], [y, y], color=GRID, lw=1, zorder=1)
        ax.errorbar(f["pct"], y, xerr=[[f["pct"] - f["ci"][0]], [f["ci"][1] - f["pct"]]],
                    fmt="o", color=BLUE, capsize=2, lw=1, zorder=2)
        ax.annotate(f"{f['pct']:.2f}%", (f["ci"][1], y), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    ax.set(xlim=(-3, 100), xlabel="Robust accuracy at 20 px (%, 512 images)")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Replacement works once the patch is found; selection is what fails",
                 x=0, ha="left", fontsize=10)
    save(fig, "fig_selection")


SCORES = [("anomaly", "RSA's value-anomaly score", BLUE, "o"),
          ("knnfar1", "Neighbour distance", ORANGE, "s"),
          ("tv", "Pixel variation", AQUA, "D")]


def fig_camouflage():
    """E2 development run: images broken under the matching defence, by camouflage cap."""
    cells = load("camo_e2_dev_summary.json")["cells"]
    qs = ["1.0", "0.9", "0.75", "0.5"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.axvline(0.5, color=GRID, lw=1)
    for j, (sel, label, colour, marker) in enumerate(SCORES):
        dx = (j - 1) * 0.08
        none, capped = cells[f"none/{sel}"], [cells[f"{sel}/{q}"] for q in qs]
        for xs, fs, ls in (([dx], [none], "none"), ([k + 1 + dx for k in range(4)], capped, "-")):
            ys = [f["pct"] for f in fs]
            ax.plot(xs, ys, color=colour, marker=marker, ls=ls,
                    label=label if ls == "-" else None)
            ax.errorbar(xs, ys, yerr=[[y - f["ci"][0] for y, f in zip(ys, fs)],
                                      [f["ci"][1] - y for y, f in zip(ys, fs)]],
                        color=colour, capsize=2, lw=1, fmt="none")
    ax.set_xticks(range(5), ["no cap", "1.0\n(most unusual\nordinary tile)", "0.9", "0.75",
                             "0.5\n(typical\nordinary tile)"])
    ax.legend(loc="upper right", fontsize=8)
    ax.set(xlim=(-0.4, 4.4), ylim=(-3, 100), ylabel="Images broken under the defence (%)",
           xlabel="Cap: the patch may be no more unusual than this quantile of ordinary tiles")
    ax.set_title("Selection defences stop plain patches, not camouflaged ones", loc="left")
    fig.text(0, -0.2, "Development run: 128 images, 100 and 400 attack steps, two starts, two "
             "locations; patches replayed under the defence that\nselects on the same score. "
             "No cell had settled at 400 steps, so each point is a lower bound. "
             "Bars: 95% Wilson intervals.", color=INK2, fontsize=7.5)
    save(fig, "fig_camouflage_dev")


def fig_blocks():
    """E3 and E4: at each block, how often the defence's window fully covers the patch."""
    e3, e4 = load("camo_e3_dev.json")["blocks"], load("camo_e4_e3_dev.json")["blocks"]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, (sel, label, _, _) in zip(axes, SCORES[:2]):
        for src, kind, name, colour, marker in (
                (e3, "none", "Plain patch", BLUE, "o"),
                (e3, "capped", "Hidden at block 0", ORANGE, "s"),
                (e4, "capped", "Hidden at blocks 0 and 1", AQUA, "D")):
            rec = src[f"{kind}/{sel}"]
            ls = sorted(rec, key=int)
            ax.plot([int(l) for l in ls], [100 * rec[l]["full"] for l in ls], color=colour,
                    marker=marker, markersize=4, label=name)
        ax.set_title(label, loc="left", fontsize=9)
        ax.set(xticks=range(0, 12, 2), xlabel="Block", ylim=(-3, 103))
    axes[0].set_ylabel("Patch fully covered (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3, fontsize=8,
               bbox_to_anchor=(0, 1.06))
    fig.suptitle("A patch hidden from the first blocks is found again one block later", x=0, ha="left",
                 fontsize=10, y=1.13)
    fig.text(0, -0.16, "Development run, plain model: the centred 3x3 block on each block's "
             "top-scoring tile; hidden patches at cap 1.0. Pools 128\nimages, 2 locations and 4 "
             "runs, which share images, so no intervals are drawn.", color=INK2, fontsize=7.5)
    save(fig, "fig_blocks_dev")


if __name__ == "__main__":
    fig_reproduction()
    fig_selection()
    fig_camouflage()
    fig_blocks()
