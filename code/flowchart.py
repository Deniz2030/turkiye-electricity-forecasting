"""Draw the method flow diagram from a layout spec, as a 300-dpi PNG (for the manuscript)
and as an editable draw.io file. Usage: python flowchart.py <outdir>"""
import sys, html
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK2, BAND, MODEL, BENCH = "#1a1a1a", "#555555", "#f3f3f1", "#e6e6e3", "#ffffff"
FS = 7.6


def render(spec, png, drawio):
    W, H = spec["size"]
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cells = []; nid = [2]
    def new_id():
        nid[0] += 1; return f"c{nid[0]}"
    S = 96  # draw.io px per inch
    # bands
    for (y0, y1, lab) in spec["bands"]:
        ax.add_patch(Rectangle((0.02, y0), W - 0.04, y1 - y0, fc=BAND, ec="none", zorder=0))
        ax.text(0.17, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=FS + 0.4, fontweight="bold", color=INK2)
        cells.append(f'<mxCell id="{new_id()}" value="{html.escape(lab)}" style="rounded=0;whiteSpace=wrap;html=1;fillColor={BAND};strokeColor=none;'
                     f'horizontal=0;align=center;verticalAlign=middle;fontStyle=1;fontSize=10;fontColor={INK2};labelPosition=left;spacingLeft=4;" vertex="1" parent="1">'
                     f'<mxGeometry x="{0.02*S:.0f}" y="{y0*S:.0f}" width="{(W-0.04)*S:.0f}" height="{(y1-y0)*S:.0f}" as="geometry"/></mxCell>')
    ids = {}
    for k, b in spec["boxes"].items():
        x, y, w, h = b["xywh"]; kind = b.get("kind", "box")
        if kind == "hub":
            cid = new_id(); ids[k] = cid
            cells.append(f'<mxCell id="{cid}" value="" style="shape=waypoint;fillColor=none;strokeColor={INK};size=2;" vertex="1" parent="1">'
                         f'<mxGeometry x="{(x+w/2)*S-2:.0f}" y="{y*S-2:.0f}" width="4" height="4" as="geometry"/></mxCell>')
            continue
        fc = {"box": "white", "model": MODEL, "bench": BENCH, "note": "white"}[kind]
        ls = "--" if kind in ("bench", "note") else "-"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=INK, lw=0.8, ls=ls, zorder=2))
        lines = b["text"].split("\n")
        # title bold, rest regular
        n = len(lines); lh = FS * 1.32 / 72
        y0 = y + h / 2 - (n - 1) * lh / 2
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y0 + i * lh, t, ha="center", va="center", fontsize=FS, color=INK,
                    fontweight="bold" if i == 0 else "normal", zorder=3)
        cid = new_id(); ids[k] = cid
        val = "<b>" + html.escape(lines[0]) + "</b>" + "".join("<br>" + html.escape(t) for t in lines[1:])
        style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={INK};fontColor={INK};fontSize=10;"
                 + ("dashed=1;" if ls == "--" else ""))
        cells.append(f'<mxCell id="{cid}" value="{html.escape(val)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x*S:.0f}" y="{y*S:.0f}" width="{w*S:.0f}" height="{h*S:.0f}" as="geometry"/></mxCell>')
    for a in spec["arrows"]:
        s, t = a[0], a[1]; side = a[2] if len(a) > 2 else "v"
        xs, ys, ws, hs = spec["boxes"][s]["xywh"]; xt, yt, wt, ht = spec["boxes"][t]["xywh"]
        if side == "v":
            p0, p1 = (xs + ws / 2, ys + hs), (xt + wt / 2, yt)
            if abs(p0[0] - p1[0]) > 1e-3:  # orthogonal elbow
                ym = (p0[1] + p1[1]) / 2
                ax.plot([p0[0], p0[0], p1[0]], [p0[1], ym, ym], color=INK, lw=0.8, zorder=1)
                p0 = (p1[0], ym)
        else:
            p0, p1 = (xs + ws, ys + hs / 2), (xt, yt + ht / 2)
            if abs(p0[1] - p1[1]) > 1e-3:
                xm = (p0[0] + p1[0]) / 2
                ax.plot([p0[0], xm, xm], [p0[1], p0[1], p1[1]], color=INK, lw=0.8, zorder=1)
                p0 = (xm, p1[1])
        if spec["boxes"][t].get("kind") == "hub":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=INK, lw=0.8, zorder=1)
        else:
            ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=8), zorder=1)
        cells.append(f'<mxCell id="{new_id()}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow={"none" if spec["boxes"][t].get("kind") == "hub" else "block"};endFill=1;'
                     f'strokeColor={INK};" edge="1" parent="1" source="{ids[s]}" target="{ids[t]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    fig.savefig(png, dpi=300); plt.close(fig)
    Path(drawio).write_text('<mxfile host="app.diagrams.net"><diagram name="Page-1"><mxGraphModel dx="1000" dy="800" grid="1" '
                            'gridSize="10" page="1" pageWidth="827" pageHeight="1169"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
                            + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>", encoding="utf-8")


def row(xl, xr, y, h, keys, gap=0.12):
    n = len(keys); w = (xr - xl - gap * (n - 1)) / n
    return {k: (xl + i * (w + gap), y, w, h) for i, k in enumerate(keys)}


XL, XR = 0.42, 6.88
# ------------------------------------------------------------------ flow diagram
b = {}
r = row(XL, XR, 0.18, 0.62, ["teias", "tedas", "wb"])
b["teias"] = dict(xywh=r["teias"], text="TEİAŞ statistics\ninstalled capacity, gross production,\ngeneration by source, 1975–2022")
b["tedas"] = dict(xywh=r["tedas"], text="TEDAŞ sector report, Table 6\nnet consumption by consumer\ngroup, 1980–2022")
b["wb"] = dict(xywh=r["wb"], text="World Bank WDI\npopulation, GDP,\nimports, exports, 1975–2022")
r = row(XL, XR, 1.06, 0.62, ["merge", "est", "heat"])
b["merge"] = dict(xywh=r["merge"], text="Merge and verify\nagainst independent tabulations\n(TEİAŞ tables, OWID, 2022 report)")
b["est"] = dict(xywh=r["est"], text="Estimate unpublished values\nnet consumption 1976–1979;\nconsumer groups 1975–1979", kind="note")
b["heat"] = dict(xywh=r["heat"], text="Correlation heatmap\nselection of inputs\nfor three models")
r = row(XL, XR, 1.98, 0.80, ["m1", "m2", "m3", "bench"])
b["m1"] = dict(xywh=r["m1"], text="Model #1: EP → EP\ncapacity, generation\nshares, population,\nGDP, trade; LR | ANN", kind="model")
b["m2"] = dict(xywh=r["m2"], text="Model #2: EP → EC\ngross production,\nshares, population,\nGDP, trade; LR | ANN", kind="model")
b["m3"] = dict(xywh=r["m3"], text="Model #3: EC → EC\nfive consumer groups,\npopulation, GDP;\nLR | ANN", kind="model")
b["bench"] = dict(xywh=r["bench"], text="Benchmarks\nunivariate, for EP and EC:\nARIMA (AICc, parsimony)\nand naive drift", kind="bench")
b["hubM"] = dict(xywh=(XL, 2.97, XR - XL, 0), kind="hub", text="")
r = row(XL, XR, 3.24, 0.62, ["ho", "ro", "s80"])
b["ho"] = dict(xywh=r["ho"], text="Chronological hold-out\ntraining 1975–2012,\ntest 2013–2022")
b["ro"] = dict(xywh=r["ro"], text="Rolling-origin evaluation\norigins 2008–2015,\nhorizons 1–7 years")
b["s80"] = dict(xywh=r["s80"], text="Sample-start check\nall models re-estimated\non 1980–2022")
r = row(XL, XR, 4.16, 0.62, ["scen", "fc", "ex"])
b["scen"] = dict(xywh=r["scen"], text="Input scenario 2023–2035\nTUEP capacity, production, mix;\nTUEP-implied GDP; 2012–2022 trends")
b["fc"] = dict(xywh=r["fc"], text="Forecasts 2023–2035\nall models, ARIMA 95% PI,\nTUEP plan path")
b["ex"] = dict(xywh=r["ex"], text="Ex-post check 2023–2025\nofficial statistics;\nre-run with realised inputs")
b["sens"] = dict(xywh=(r["scen"][0], 5.00, r["scen"][2], 0.42), text="Scenario sensitivity\n±25% of projected input change", kind="bench")
b["whatif"] = dict(xywh=(r["ex"][0], 5.00, r["ex"][2], 0.42), text="What-if use of saved models\ncoal, Akkuyu and GDP examples", kind="bench")
SPEC = dict(size=(7.0, 5.58), boxes=b,
          bands=[(0.08, 1.78, "Data"), (1.88, 2.88, "Models"), (3.14, 3.96, "Evaluation"), (4.06, 5.52, "Forecasting")],
          arrows=[("teias", "merge"), ("tedas", "merge"), ("wb", "merge"), ("merge", "est", "h"), ("est", "heat", "h"),
                  ("heat", "m1"), ("heat", "m2"), ("heat", "m3"), ("heat", "bench"),
                  ("m1", "hubM"), ("m2", "hubM"), ("m3", "hubM"), ("bench", "hubM"),
                  ("hubM", "ho"), ("hubM", "ro"), ("hubM", "s80"), ("ro", "fc"), ("scen", "fc", "h"), ("fc", "ex", "h"), ("fc", "sens"), ("fc", "whatif")])

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    render(SPEC, out / "fig_flow.png", out / "fig_flow.drawio")
    print("ok")
