"""Vector drawing of the multilayer perceptron used in the article: n inputs, five hidden layers of
256, 128, 64, 32 and 16 neurons, one output. Usage: python ann_diagram.py <outdir>  (writes fig_ann.pdf and fig_ann.png)"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
INK, EDGE, BOX = "#1a1a1a", "#b9b9b9", "#6b6b6b"
# (label, size label, neurons drawn, dots gap)
L = [("Input layer", r"$\in \mathbb{R}^{n}$", 10, True), ("1st hidden layer", r"$\in \mathbb{R}^{m_1},\ m_1=256$", 18, True),
     ("2nd hidden layer", r"$\in \mathbb{R}^{m_2},\ m_2=128$", 14, True), ("3rd hidden layer", r"$\in \mathbb{R}^{m_3},\ m_3=64$", 10, True),
     ("4th hidden layer", r"$\in \mathbb{R}^{m_4},\ m_4=32$", 7, True), ("5th hidden layer", r"$\in \mathbb{R}^{m_5},\ m_5=16$", 5, True),
     ("Output layer", r"$\in \mathbb{R}^{1}$", 1, False)]
W, H = 7.2, 4.3
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
xs = [1.0 + i * 0.86 for i in range(len(L))]
ymid, r, step = 1.85, 0.045, 0.165
pos = []
for (lab, sz, k, dots), x in zip(L, xs):
    if k == 1:
        ys = [ymid]
    else:
        half = k // 2
        ys = [ymid + (half - i) * step + (step * 0.6 if i < half else -step * 0.6) for i in range(k)]
    pos.append((x, ys, dots))
# connections (all-to-all between drawn neurons)
for (x0, y0s, _), (x1, y1s, _) in zip(pos[:-1], pos[1:]):
    for a in y0s:
        for b in y1s:
            ax.plot([x0, x1], [a, b], color=EDGE, lw=0.25, zorder=1)
for i, ((lab, sz, k, dots), (x, ys, _)) in enumerate(zip(L, pos)):
    for y in ys:
        ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.7, zorder=3))
    if dots:
        for d in (-0.06, 0, 0.06):
            ax.add_patch(Circle((x, ymid + d), 0.012, fc=INK, ec="none", zorder=3))
    y0, y1 = min(ys) - 0.12, max(ys) + 0.12
    ax.add_patch(FancyBboxPatch((x - 0.13, y0), 0.26, y1 - y0, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="none", ec=BOX, lw=0.7, ls=(0, (3, 2)), zorder=2))
    ty = y1 + 0.12
    ax.text(x, ty + 0.2, lab, ha="center", va="bottom", fontsize=7.2, color=INK)
    ax.text(x, ty, sz, ha="center", va="bottom", fontsize=6.8, color=INK)
# inputs and output arrows
xin = pos[0][0]
ins = pos[0][1]
labels = {0: r"$x_1$", 1: r"$x_2$", len(ins) - 2: r"$x_{n-1}$", len(ins) - 1: r"$x_n$"}
for j, y in enumerate(ins):
    if j in labels:
        ax.annotate("", xy=(xin - r - 0.01, y), xytext=(xin - 0.55, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
        ax.text(xin - 0.6, y, labels[j], ha="right", va="center", fontsize=8, color=INK)
xo, yo = pos[-1][0], pos[-1][1][0]
ax.annotate("", xy=(xo + 0.6, yo), xytext=(xo + r + 0.01, yo), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
ax.text(xo + 0.65, yo, r"$\hat{y}$", ha="left", va="center", fontsize=9, color=INK)
fig.savefig(out / "fig_ann.pdf"); fig.savefig(out / "fig_ann.png", dpi=600); plt.close(fig)
print("ok")
