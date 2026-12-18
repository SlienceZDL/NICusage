"""Read-only TX audit for the 2x8 and 4x8 NICusage experiments. Python 3.10+."""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

NIC = Path(__file__).resolve().parents[2] / "nic"
sys.path.insert(0, str(NIC))
from analyze import clocks, parse, timeline
from buffers import schedule
from protocol import HOSTS, METHODS, OPS, labels, read, require, sha
from run import event_id, event_plan, smoke_plan

MS = 1_000_000
BYTES_PER_NS = 25  # One 200 Gb/s bond, TX only. Do not double for duplex.


def split(series, span, width):
    """Samples (mapped ns relative to call start, 4-byte words, read ns).

    For every window compare the original call-clipped estimator with a
    constant-rate estimate over each *whole* read interval. Neither clips
    rates. Lower/upper bounds assume exact timestamps and monotone counts.
    """
    require(span > 0 and width > 0 and series[0][0] <= 0 <= span <= series[-1][0],
            "invalid duration or uncovered call")
    windows = [
        dict(start_ns=x, end_ns=min(x + width, span), old_B=0.0, uniform_B=0.0,
             inner_B=0, outer_B=0, max_gap_ns=0, max_read_ns=0, zero_intervals=0, intervals=0,
             edge_intervals=0)
        for x in range(0, span, width)
    ]
    old_total = outside = 0
    residual = 0.0
    t, x, lat = series[0]
    require(x >= 0 and lat >= 0, "invalid initial sample")
    for u, y, next_lat in series[1:]:
        require(u > t and y >= x and next_lat >= 0, "time or counter rollback")
        size = 4 * (y - x)
        a, b = max(0, t), min(span, u)
        if b <= a:
            outside += size
        else:
            old_total += size
            residual += size * ((u - t) - (b - a)) / (u - t)
            for j in range(a // width, (b - 1) // width + 1):
                w = windows[j]
                left, right = w["start_ns"], w["end_ns"]
                ov = min(right, b) - max(left, a)
                w["old_B"] += size * ov / (b - a)
                w["uniform_B"] += size * ov / (u - t)
                w["outer_B"] += size
                if left <= t and u <= right:
                    w["inner_B"] += size
                w["max_gap_ns"] = max(w["max_gap_ns"], u - t)
                w["max_read_ns"] = max(w["max_read_ns"], lat, next_lat)
                w["intervals"] += 1
                w["zero_intervals"] += int(size == 0)
                # A full bin just before a short tail can share its last read interval.
                w["edge_intervals"] += int(t < 0 or u > span)
        t, x, lat = u, y, next_lat

    raw = 4 * (series[-1][1] - series[0][1])
    require(math.isclose(math.fsum(w["old_B"] for w in windows), old_total, abs_tol=0.01),
            "legacy byte conservation")
    require(math.isclose(math.fsum(w["uniform_B"] for w in windows) + residual + outside,
                         raw, abs_tol=0.01), "uniform byte conservation")
    for w in windows:
        duration = w["end_ns"] - w["start_ns"]
        w["part"] = ("tail" if duration < width else "first" if w["start_ns"] == 0
                     else "last" if w["end_ns"] == span else "interior")
        require(w["inner_B"] - 0.01 <= w["uniform_B"] <= w["old_B"] + 0.01
                and w["old_B"] <= w["outer_B"] + 0.01, "counter bound violated")
        for k in ("old", "uniform", "inner", "outer"):
            w[k + "_pct"] = w[k + "_B"] * 100 / (BYTES_PER_NS * duration)
    return windows


def raw_tx(log, nodes):
    """Replay the clock mapping after parse() has validated the entire trace."""
    pings, data = defaultdict(list), defaultdict(list)
    runs = []
    with log.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("@@P "):
                h, phase, *values = map(int, line.split()[1:])
                pings[h, phase].append(values)
            elif line.startswith("@@T "):
                rank, _, a, b = map(int, line.split()[1:5])
                runs.append((rank // 8, a, b))
            elif line.startswith("@@D "):
                h, i, t, words, lat = map(int, line.split()[1:])
                if i < 4:
                    data[h, i].append((t, words, lat))
    maps, _ = clocks(pings, nodes)
    start = min(maps[h](a) for h, a, b in runs)
    stop = max(maps[h](b) for h, a, b in runs)
    ports = {}
    for k, label in enumerate(labels(nodes)):
        h, i = divmod(k, 4)
        ports[label] = [(maps[h](t) - start, x, lat) for t, x, lat in data[h, i]]
    return stop - start, ports


def events(root, phase, run):
    payload = root / "payload"
    manifest = payload / "manifest.json"
    digest = sha(manifest)
    require(digest == (root / "manifest.sha256").read_text().strip(), "manifest digest mismatch")
    m = read(manifest)
    n = len(m["hosts"])
    require(n in HOSTS and m["hosts"] == HOSTS[n], "unknown placement")
    for name in ("analyze.py", "protocol.py", "buffers.py", "run.py"):
        require(sha(NIC / name) == m["scripts"][name], f"version mismatch for {name}")
    if phase == "measure":
        lock = read(root / "selection.json")
        require(lock["manifest"] == digest, "selection manifest mismatch")
        for op in OPS:
            require(set(METHODS) <= set(lock["selected"][op]), "incomplete selection")
        plan = event_plan(m["ops"], lock["selected"])
    else:
        plan = smoke_plan(m["ops"], n)
    found = False
    for event in plan:
        if event[0] != phase:
            continue
        ident = event_id(event)
        require(re.fullmatch(r"[A-Za-z0-9_.+-]+", ident), "invalid event ID")
        if run and run.rsplit("-", 1)[0] != ident:
            continue
        folder = root / "runs" / ident
        rec = read(folder / "accepted.json")
        attempt = rec["run"]
        require(re.fullmatch(re.escape(ident) + r"-[0-9a-f]{8}", attempt)
                and (not run or attempt == run), "unaccepted run ID")
        fields = ("phase", "repeat", "op", "method", "key", "NCCL_BUFFSIZE")
        require(tuple(rec[f] for f in fields) == event and rec["manifest"] == digest,
                "event identity mismatch")
        entry = m["ops"][rec["op"]][rec["key"]]
        buff = rec["NCCL_BUFFSIZE"]
        require(buff in entry["buffers"] and all(rec[k] == v for k, v in schedule(entry, buff).items())
                and rec["file"] == entry.get("file", "")
                and rec["xml_sha256"] == entry.get("sha256", ""), "frozen input mismatch")
        if rec["file"]:
            name = rec["file"]
            require(Path(name).name == name and sha(payload / name) == entry["sha256"], "XML mismatch")
        log = folder / attempt / "stdout.txt"
        require(sha(log) == rec["raw_sha256"], "raw log digest mismatch")
        found = True
        yield n, rec, log, entry["payload"]
    require(found, "run is not in this phase or selection")


def replay(nodes, rec, log, payload):
    stats, rows, _ = parse(log, nodes, rec["op"], True, payload)
    original = list(timeline(rows, nodes))
    span, ports = raw_tx(log, nodes)
    require(sha(log) == rec["raw_sha256"] and span / MS == stats["span_ms"], "raw trace changed")
    stats.update(
        max_display_pct=max(max(v) for a, b, v in original) / 2,
        over_100_count=sum(x > 200 for a, b, v in original for x in v),
        over_100_full_windows=sum(x > 200 for a, b, v in original if b - a == 4 * MS for x in v),
    )
    for key, value in stats.items():
        require(rec[key] == value, f"legacy replay mismatch for {key}")
    for k, series in enumerate(ports.values()):
        windows = split(series, span, 4 * MS)
        require(len(windows) == len(original), "inconsistent display windows")
        for w, (a, b, rates) in zip(windows, original):
            require((a, b) == (w["start_ns"], w["end_ns"])
                    and math.isclose(rates[k] / 2, w["old_pct"], abs_tol=1e-8, rel_tol=1e-10),
                    "independent 4 ms replay mismatch")
            # Preserve exact v1 threshold decisions even at a floating-point tie.
            w["old_pct"] = rates[k] / 2
        yield labels(nodes)[k], series, windows


def summarize(cells, span, port_count):
    """Time-weighted means. Never add bounds from adjacent windows."""
    hits = [w for w in cells if w["old_pct"] > 100]
    peak = max(cells, key=lambda w: w["old_pct"])
    cap = BYTES_PER_NS * span * port_count
    return dict(
        old_mean_pct=math.fsum(w["old_B"] for w in cells) * 100 / cap,
        uniform_mean_pct=math.fsum(w["uniform_B"] for w in cells) * 100 / cap,
        peak_port=peak["port"], peak_start_ns=peak["start_ns"], peak_part=peak["part"],
        old_max_pct=peak["old_pct"], uniform_at_peak_pct=peak["uniform_pct"],
        uniform_max_pct=max(w["uniform_pct"] for w in cells),
        old_over=len(hits), full_over=sum(w["part"] != "tail" for w in hits),
        interior_over=sum(w["part"] == "interior" for w in hits),
        untouched_over=sum(w["edge_intervals"] == 0 for w in hits),
        over_time_pct=sum(w["end_ns"] - w["start_ns"] for w in hits) * 100 / (span * port_count),
        tail_over=sum(w["part"] == "tail" for w in hits),
        uniform_over=sum(w["uniform_pct"] > 100 for w in cells),
        inner_over=sum(w["inner_pct"] > 100 for w in cells),
        max_gap_ns=max(w["max_gap_ns"] for w in cells),
        max_read_ns=max(w["max_read_ns"] for w in cells),
    )


def results(args):
    for n, rec, log, payload in events(args.root, args.phase, args.run):
        base = {k: rec[k] for k in ("op", "method", "repeat", "run")}
        span = round(rec["span_ms"] * MS)
        base.update(span_ns=span, clock_max_width_ns=rec["clock_max_width_ns"],
                    boundary_fraction=rec["boundary_fraction"])
        ports = list(replay(n, rec, log, payload))
        require(not args.port or args.port in labels(n), "unknown TX port")
        combined = []
        for label, series, four in ports:
            if args.port and args.port != label:
                continue
            if args.view == "intervals":
                for (a, x, left), (b, y, right) in zip(series, series[1:]):
                    yield dict(base, port=label, start_ns=a, end_ns=b, delta_B=4 * (y - x),
                               gap_ns=b - a, left_read_ns=left, right_read_ns=right,
                               sample_pct=4 * (y - x) * 100 / (BYTES_PER_NS * (b - a)))
                continue
            cells = four if args.width == 4 else split(series, span, args.width * MS)
            for w in cells:
                w["port"] = label
            if args.view == "windows":
                for w in cells:
                    yield dict(base, width_ms=args.width, **w)
            elif args.view == "ports":
                whole = split(series, span, span)[0]
                yield dict(base, width_ms=args.width, port=label,
                           call_inner_pct=whole["inner_pct"], call_outer_pct=whole["outer_pct"],
                           **summarize(cells, span, 1))
            else:
                combined.extend(cells)
        if args.view == "summary":
            result = summarize(combined, span, len(ports))
            require(math.isclose(result["old_mean_pct"], rec["mean_tx_pct"], abs_tol=1e-8),
                    "weighted mean mismatch")
            if args.width == 4:
                require((result["old_over"], result["full_over"]) ==
                        (rec["over_100_count"], rec["over_100_full_windows"]), "over-count mismatch")
            yield dict(base, width_ms=args.width, **result)


def demo():
    # Active from 0 to 4.05 ms, sampled every 100 us with known read lag.
    span = 4_050_000
    for lag in (0, 50_000):
        series = [(t, max(0, min(t - lag, span)) * 190 // 32, 10_000)
                  for t in range(-5_100_000, 9_200_000, 100_000)]
        for w in split(series, span, 4 * MS):
            yield dict(simulated_lag_us=lag // 1000, true_pct=95, **w)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, help="existing 2x8 or 4x8 run directory")
    p.add_argument("--demo", action="store_true", help="run a synthetic example without any logs")
    p.add_argument("--phase", choices=("measure", "smoke"), default="measure")
    p.add_argument("--run", help="exact accepted run ID, including its eight-character suffix")
    p.add_argument("--view", choices=("summary", "ports", "windows", "intervals"), default="summary")
    p.add_argument("--port", help="one logical TX bond, e.g. g1:b2 (except summary)")
    p.add_argument("--width", type=int, choices=(1, 2, 4, 8), default=4, help="display width in ms")
    args = p.parse_args()
    if (args.demo and len(sys.argv) != 2) or (not args.demo and not args.root):
        p.error("supply a run directory or use --demo alone")
    if args.port and args.view == "summary":
        p.error("use --view ports, windows or intervals with --port")
    if args.view == "intervals" and args.width != 4:
        p.error("raw read intervals are independent of display width")
    writer = None
    try:
        for row in (demo() if args.demo else results(args)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        p.exit(2, f"Audit incomplete. Discard partial CSV. {exc}\n")


if __name__ == "__main__":
    main()
