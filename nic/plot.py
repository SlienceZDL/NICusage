"""Offline plotting from human-readable, non-identifying time windows."""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

from protocol import F2, METHODS, OPS, labels, require


def appearance():
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import font_manager as fm

    if os.environ.get("NIC_FONT_DIR"):
        for path in Path(os.environ["NIC_FONT_DIR"]).glob("*.ttf"):
            try:
                fm.fontManager.addfont(str(path))
            except (OSError, RuntimeError, NotImplementedError):
                continue
    for family in ["Times New Roman", "Liberation Serif", "DejaVu Serif"]:
        try:
            fm.findfont(family, fallback_to_default=False)
            break
        except ValueError:
            continue
    print("Font", family, file=sys.stderr)
    ink = "#182e43"
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 15,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.titlesize": 17,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "xtick.labelsize": 14,
            "ytick.labelsize": 15,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "legend.frameon": False,
        }
    )
    return family


def load(path, op, nodes):
    group = {}
    devs = labels(nodes)
    with Path(path).open(newline="") as fp:
        reader = csv.DictReader(fp)
        expect = (
            ["algorithm", "run", "start_ms", "end_ms"]
            + [d + "_TX_pct" for d in devs]
            + [f"ALL{len(devs)}_TX_Gbps", "mean_full_TX_Gbps"]
        )
        require(reader.fieldnames == expect, "unexpected CSV columns, topology or order")
        for r in reader:
            alg = r["algorithm"]
            require(alg in METHODS or (alg == F2 and op == "ar"), "unknown algorithm")
            a, b = float(r["start_ms"]), float(r["end_ms"])
            pct = [float(r[d + "_TX_pct"]) for d in devs]
            avg = float(r[expect[-2]])
            full = float(r[expect[-1]])
            require(
                all(math.isfinite(x) and x >= 0 for x in [a, b, *pct, avg, full])
                and math.isclose(2 * sum(pct) / len(pct), avg, abs_tol=1.0e-7),
                "invalid rate",
            )
            require(r["run"] in ("r1", "r2", "r3", "r4", "r5"), "unexpected run")
            series = group.setdefault(alg, [])
            require(
                a == len(series) * 4
                and a < b <= a + 4
                and (not series or (series[-1][1] == a and series[-1][4:] == (full, r["run"]))),
                "gap, mixed runs or missing window",
            )
            series.append((a, b, pct, avg, full, r["run"]))
    require(set(METHODS) <= set(group), "incomplete algorithm set")
    for seq in group.values():
        require(
            math.isclose(
                sum((b - a) * v for a, b, p, v, mu, rep in seq) / seq[-1][1], seq[0][4], abs_tol=1.0e-7
            ),
            "time weighted mean mismatch",
        )
    return group


def draw(group, devs, out, op):
    family = appearance()
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink = "#182e43"
    navy = "#215985"
    gold = "#ad5421"
    seq = METHODS + ([F2] if F2 in group else [])
    m = len(devs)
    fig = plt.figure(figsize=(14.4, 10.5 if op == "ag" else 12.4))
    gs = fig.add_gridspec(
        len(seq),
        2,
        left=0.164,
        right=0.979,
        top=0.889,
        bottom=0.107,
        width_ratios=[1.55, 1],
        wspace=0.105,
        hspace=0.34,
    )
    pal = LinearSegmentedColormap.from_list(
        "ib", ["#f2f5f7", "#b2d9e5", "#54a5bf", "#2373a1", "#0f426f", "#0b213f"]
    )
    fig.text(
        0.022, 0.957, "AllGather" if op == "ag" else "AllReduce", weight="bold", fontsize=20, va="center"
    )
    fig.text(0.164, 0.957, "NIC TX utilization (%)", fontsize=18, weight="bold", va="center")
    fig.text(
        0.816, 0.957, "Mean TX rate per NIC (Gb/s)", fontsize=18, weight="bold", ha="center", va="center"
    )
    cm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 100), cmap=pal)
    cax = fig.add_axes([0.386, 0.949, 0.226, 0.017])
    cb = fig.colorbar(cm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cb.outline.set_linewidth(0.5)
    cax.tick_params(axis="x", labelsize=13, pad=2)
    peak = max(d[3] for rows in group.values() for d in rows)
    steps = [10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 300, 500, 1000, 2000]
    step = next((t for t in steps if 3 * t >= peak), math.ceil(peak / 3))
    for i, alg in enumerate(seq):
        v = group[alg]
        edges = np.r_[0.0, [e[1] for e in v]]
        pct = np.array([e[2] for e in v])
        avg = np.array([e[3] for e in v])
        mu = v[0][4]
        if np.max(pct) > 100:
            print(
                f"WARNING {op} {alg} | {np.sum(pct > 100)} cells > 100%, peak {np.max(pct):.2f}%. "
                "See timeline CSV and counter intervals.",
                file=sys.stderr,
            )
        ax = fig.add_subplot(gs[i, 0])
        right = fig.add_subplot(gs[i, 1])
        ax.pcolormesh(
            edges,
            np.arange(m + 1),
            pct.T,
            cmap=pal,
            vmin=0,
            vmax=100,
            shading="flat",
            linewidth=0,
            edgecolors="none",
            rasterized=True,
        )
        ax.set_yticks(np.arange(m) + 0.5, devs)
        ax.tick_params(axis="y", labelsize=13.2 if m == 8 else 6.8, pad=6)
        for k in range(1, m):
            ax.axhline(k, lw=1 if k % 4 == 0 else 0.45, color=ink if k % 4 == 0 else "white")
        ax.set_ylim(m, 0)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        bounds = gs[i, 0].get_position(fig)
        size = 16 if family == "Times New Roman" else 14
        if alg == F2 and m == 8 and family != "Times New Roman":
            size = 12.5
        fig.text(
            0.013,
            (bounds.y0 + bounds.y1) / 2,
            alg.replace("-F2", " F2"),
            fontsize=size,
            weight="bold",
            va="center",
        )
        right.set_yticks([0, step, 2 * step, 3 * step])
        right.set_ylim(0, 3.03 * step)
        right.grid(axis="y", color="#E3E9EF", linewidth=0.75)
        right.set_axisbelow(True)
        right.stairs(avg, edges, fill=True, color="#bedde9", alpha=0.7, baseline=0)
        right.stairs(avg, edges, color=navy, lw=1.45, baseline=None)
        right.axhline(mu, ls=(0, (4, 3)), lw=1.65, color=gold)
        ticks = MaxNLocator(nbins=5, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, edges[-1])
        for a in [ax, right]:
            loc = np.r_[ticks[(ticks >= 0) & (ticks <= 0.85 * edges[-1])], edges[-1]]
            digits = 0 if edges[-1] >= 10 else 1
            a.set_xticks(loc, [f"{t:.{digits}f}" for t in loc])
            a.set_xlim(0, edges[-1])
            a.tick_params(axis="x", pad=3)
            if i == len(seq) - 1:
                a.set_xlabel("Elapsed time (ms)", labelpad=3)
    fig.legend(
        handles=[
            Line2D([], [], lw=2, color=navy, label="4 ms windows"),
            Line2D([], [], lw=2, color=gold, ls=(0, (4, 3)), label="Full-call mean"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, -0.003),
        ncol=2,
        fontsize=14,
    )
    fig.savefig(
        out.with_suffix(".pdf"), dpi=300, facecolor="white", metadata={"Creator": "VeriCCL NIC study"}
    )
    fig.savefig(out.with_suffix(".png"), dpi=160, facecolor="white")
    plt.close(fig)


def draw_file(path, out, op, nodes):
    group = load(path, op, nodes)
    out.mkdir(parents=True, exist_ok=True)
    draw(group, labels(nodes), out / (op.upper() + "-NIC"), op)
    if F2 in group:
        draw({k: group[k] for k in METHODS}, labels(nodes), out / "AR-NIC-4", op)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nodes", type=int, choices=[2, 4])
    p.add_argument("op", choices=OPS)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--text", action="store_true", help="write validated table only, for manual copying")
    a = p.parse_args()
    group = load(a.csv, a.op, a.nodes)
    if a.text:
        # Rebuild from a fixed schema: do not pass through arbitrary fields, names or log text.
        import hashlib
        import io

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        devs = labels(a.nodes)
        writer.writerow(
            [
                "algorithm",
                "run",
                "start_ms",
                "end_ms",
                *[d + "_TX_pct" for d in devs],
                f"ALL{len(devs)}_TX_Gbps",
                "mean_full_TX_Gbps",
            ]
        )
        for alg, v in group.items():
            for l, r, pct, avg, mean, rep in v:
                writer.writerow([alg, rep, l, r, *pct, avg, mean])
        text = buf.getvalue()
        print("SHA256 (LF)", hashlib.sha256(text.encode()).hexdigest(), file=sys.stderr)
        sys.stdout.write(text)
    else:
        draw_file(a.csv, a.out, a.op, a.nodes)


if __name__ == "__main__":
    main()
