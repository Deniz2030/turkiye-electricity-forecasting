"""Vector drawing of the multilayer perceptron used in the article (n inputs, five hidden layers, one output).
Usage: python ann_diagram.py <outdir>   (writes fig_ann.pdf and fig_ann.png)"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})
INK, EDGE, BOX = "#1a1a1a", "#9a9a9a", "#e0312f"
# label, set label, neurons drawn (split evenly above and below the gap), gap height
L = [("Input layer", r"$\in R^{n}$", 8, 0.62), ("1st hidden layer", r"$\in R^{m_1}$", 34, 0.62),
     ("2nd hidden layer", r"$\in R^{m_2}$", 22, 0.52), ("3rd hidden layer", r"$\in R^{m_3}$", 10, 0.44),
     ("4th hidden layer", r"$\in R^{m_4}$", 4, 0.30), ("5th hidden layer", r"$\in R^{m_5}$", 2, 0.26),
     ("Output layer", r"$\in R^{n'=1}$", 1, 0.0)]
W, H = 7.2, 4.4
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
xs = [0.95, 1.95, 2.9, 3.8, 4.7, 5.6, 6.5]
STEP = [0.15, 0.0885, 0.0885, 0.0885, 0.0885, 0.0885, 0.0885]
ymid, r, step = 2.0, 0.026, 0.0885
pos = []
for (lab, sz, k, gap), x, step in zip(L, xs, STEP):
    if k == 1:
        ys = [ymid]
    else:
        h = k // 2   # symmetric: same count and same distance above and below the centre
        ys = [ymid + gap / 2 + step * j for j in range(h)][::-1] + [ymid - gap / 2 - step * j for j in range(h)]
    pos.append(ys)
for (x0, y0s), (x1, y1s) in zip(zip(xs[:-1], pos[:-1]), zip(xs[1:], pos[1:])):
    for a in y0s:
        for b in y1s:
            ax.plot([x0, x1], [a, b], color=EDGE, lw=0.18, alpha=0.55, zorder=1)
for (lab, sz, k, gap), x, ys in zip(L, xs, pos):
    if gap > 0:   # white band with a column of dots, centred exactly on ymid
        ax.add_patch(Rectangle((x - 0.075, ymid - gap / 2 + 0.03), 0.15, gap - 0.06, fc="white", ec="none", zorder=2))
        nd = max(3, min(6, int(gap / 0.09)))
        for j in range(nd):
            yy = ymid + (j - (nd - 1) / 2) * (gap - 0.14) / max(nd - 1, 1)
            ax.add_patch(Rectangle((x - 0.011, yy - 0.011), 0.022, 0.022, fc=INK, ec="none", zorder=3))
    for y in ys:
        ax.add_patch(Circle((x, y), r, fc="white", ec="#555555", lw=0.5, zorder=4))
    y0, y1 = min(ys) - 0.07, max(ys) + 0.07
    ax.add_patch(Rectangle((x - 0.17, y0), 0.34, y1 - y0, fc="none", ec=BOX, lw=0.8, ls=(0, (3, 2)), zorder=5))
    ax.text(x, y1 + 0.38, lab, ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.text(x, y1 + 0.12, sz, ha="center", va="bottom", fontsize=10, color=INK)
# inputs and output
ins = pos[0]
for j, lab in [(0, r"$x_1$"), (1, r"$x_2$"), (len(ins) - 2, r"$x_{n-1}$"), (len(ins) - 1, r"$x_n$")]:
    ax.annotate("", xy=(xs[0] - r - 0.005, ins[j]), xytext=(xs[0] - 0.55, ins[j]),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
    ax.text(xs[0] - 0.6, ins[j], lab, ha="right", va="center", fontsize=9, color=INK)
for j in range(4):   # dots between x2 and x_{n-1}
    yy = ins[1] - (ins[1] - ins[-2]) * (j + 1) / 5
    ax.add_patch(Rectangle((xs[0] - 0.71, yy - 0.012), 0.024, 0.024, fc=INK, ec="none"))
xo = xs[-1]
ax.annotate("", xy=(xo + 0.55, ymid), xytext=(xo + r + 0.005, ymid), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
ax.text(xo + 0.5, ymid + 0.08, "Output", ha="center", va="bottom", fontsize=8, color=INK)
ax.text(xo + 0.5, ymid - 0.1, r"$y$", ha="center", va="top", fontsize=11, color=INK)
fig.savefig(out / "fig_ann.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(out / "fig_ann.png", dpi=600, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
print("ok")
