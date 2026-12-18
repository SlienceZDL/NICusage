"""Five real calls per row. Only the median-by-utilization call is drawn."""

import csv
import math
import statistics

from analyze import table, timeline
from protocol import F2, METHODS, OPS, labels, require, sha


def publish(root, nodes, records):
    out = root / "figures"
    out.mkdir(exist_ok=True)
    summary = []
    for op in OPS:
        rows = []
        group = [r for r in records if r["op"] == op]
        methods = METHODS + ([F2] if any(r["method"] == F2 for r in group) else [])
        table(out / f"{op}-measure.csv", [r for r in group if r["phase"] == "measure"])
        table(out / f"{op}-control.csv", [r for r in group if r["phase"] == "control"])
        for method in methods:
            cases = [r for r in group if r["method"] == method]
            measures = sorted(
                [r for r in cases if r["phase"] == "measure"], key=lambda r: (r["mean_tx_pct"], r["repeat"])
            )
            (control,) = [r for r in cases if r["phase"] == "control"]
            require(
                sorted(r["repeat"] for r in measures) == [1, 2, 3, 4, 5]
                and len({(r["key"], r["xml_sha256"], r["NCCL_BUFFSIZE"]) for r in cases}) == 1,
                "mixed samples",
            )
            r = measures[2]
            median = lambda k: statistics.median(v[k] for v in measures)
            summary.append(
                dict(
                    op=op,
                    algorithm=method,
                    key=r["key"],
                    file=r["file"],
                    xml_sha256=r["xml_sha256"],
                    NCCL_BUFFSIZE=r["NCCL_BUFFSIZE"],
                    channels=r["channels"],
                    chunk_bytes=r["chunk_bytes"],
                    rounds_per_chunk=r["rounds_per_chunk"],
                    median_AlgBW_GBps=median("algbw_GBps"),
                    median_TX_pct=median("mean_tx_pct"),
                    median_TX_Gbps=median("mean_tx_Gbps"),
                    median_RX_Gbps=median("mean_rx_Gbps"),
                    control_AlgBW_GBps=control["algbw_GBps"],
                    measured_vs_control_pct=100 * (median("algbw_GBps") / control["algbw_GBps"] - 1),
                    representative=r["run"],
                    plotted_AlgBW_GBps=r["algbw_GBps"],
                    plotted_ms=r["span_ms"],
                    over_100_display_windows=r["over_100_count"],
                )
            )
            raw = root / "runs" / r["run"].rsplit("-", 1)[0] / r["run"] / "200us.csv"
            with raw.open() as fp:
                data = [
                    {k: int(v) if k.endswith("_ns") else float(v) for k, v in row.items()}
                    for row in csv.DictReader(fp)
                ]
            written = 0
            for a, b, rates in timeline(data, nodes):
                written += sum(rates) * (b - a) / 8
                rows.append(
                    dict(
                        algorithm=method,
                        run="r" + str(r["repeat"]),
                        start_ms=a / 1e6,
                        end_ms=b / 1e6,
                        **{label + "_TX_pct": rate / 2 for label, rate in zip(labels(nodes), rates)},
                        **{f"ALL{4 * nodes}_TX_Gbps": statistics.mean(rates)},
                        mean_full_TX_Gbps=r["mean_tx_Gbps"],
                    )
                )
            require(math.isclose(written, r["tx_bytes"], rel_tol=1e-9), "timeline total")
        data_path = out / f"{op}-timeline.csv"
        table(data_path, rows)
        print(data_path, sha(data_path))
    table(out / "summary.csv", summary)
    from plot import draw_file

    for op in OPS:
        draw_file(out / f"{op}-timeline.csv", out, op, nodes)
    print("Verified summaries and figures", out)
