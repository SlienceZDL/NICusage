"""Rebuild per-call rates from actual read times. No network or GPU dependency."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from protocol import HOSTS, S, labels, require

BIN_NS = 200_000


def table(path, rows):
    it = iter(rows)
    first = next(it)
    with Path(path).open("w", newline="") as fp:
        w = csv.DictWriter(fp, list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(it)


def clocks(pings, nodes):
    require(set(pings) == {(h, p) for h in range(1, nodes) for p in (0, 1)}, "clock hosts")
    maps = [lambda t: t]
    widths = []
    for h in range(1, nodes):
        anchors = []
        for phase in (0, 1):
            rows = pings[h, phase]
            require(
                len(rows) == 80 and all(a <= d and b <= c for a, b, c, d in rows), "incomplete clock exchange"
            )
            low = max(c - d for a, b, c, d in rows)
            high = min(b - a for a, b, c, d in rows)
            require(0 <= high - low <= 200_000, f"host {h} clock bounds {high - low} ns")
            widths.append(high - low)
            anchors.append(((rows[0][1] + rows[-1][2]) // 2, (low + high) / 2))
        (x, u), (y, v) = anchors
        require(x < y and abs(v - u) <= max(200_000, (y - x) * 0.001), "invalid clock drift")
        maps.append(lambda t, x=x, y=y, u=u, v=v: t - round(u + (v - u) * (t - x) / (y - x)))
    return maps, max(widths)


def ring_range(routes, n, op):
    require(routes and sorted(routes) == list(range(len(routes))), "missing Ring channels")
    edges = []
    for nxt in routes.values():
        require(sorted(nxt) == list(range(n)), "invalid ring successors")
        seen = set()
        r = 0
        while r not in seen:
            seen.add(r)
            r = nxt[r]
        require(len(seen) == n and r == 0, "split ring")
        edges.append(sum(i // 8 != j // 8 for i, j in enumerate(nxt)))
    # With unequal cross-edge counts, unknown channel weights give bounds only.
    factor = S * (n - 1) // n * (2 if op == "ar" else 1)
    return min(edges) * factor, max(edges) * factor


def windowize(series, start, stop, align):
    """Assign a boundary-straddling increment to the part inside the measured call."""
    span = stop - start
    bins = [0.0] * ((span + BIN_NS - 1) // BIN_NS)
    require(len(series) >= 3, "empty counter trace")
    t0, x0, _ = series[0]
    last = align(t0)
    require(last <= start - 5_000_000 and align(series[-1][0]) >= stop + 5_000_000, "missing guard samples")
    gaps = []
    outside = lower = upper = 0
    for ts, x, lat in series[1:]:
        t = align(ts)
        require(t > last and x >= x0 and 0 <= lat, "counter rollback or non-monotone timestamp")
        delta = (x - x0) * 4
        a = max(last, start) - start
        b = min(t, stop) - start
        if a >= b:
            outside += delta
        else:
            gaps.append(t - last)
            upper += delta
            if last >= start and t <= stop:
                lower += delta
            if delta:
                for i in range(a // BIN_NS, (b - 1) // BIN_NS + 1):
                    overlap = min(b, (i + 1) * BIN_NS) - max(a, i * BIN_NS)
                    bins[i] += delta * overlap / (b - a)
        last, x0 = t, x
    require(gaps and math.isclose(sum(bins), upper, abs_tol=0.01), "counter integration")
    p95 = sorted(gaps)[math.ceil(0.95 * len(gaps)) - 1]
    return bins, dict(
        guard_bytes=outside,
        lower_bytes=lower,
        upper_bytes=upper,
        max_gap_ns=max(gaps),
        p95_gap_ns=p95,
        max_read_ns=max(t[2] for t in series),
    )


def parse(log, nodes, op, sampled, payload=None):
    n = nodes * 8
    trials = {}
    clocks_raw = defaultdict(list)
    samples = defaultdict(list)
    counts = {}
    network = {}
    rings = {}
    end = []
    with Path(log).open(errors="replace") as fp:
        for line in fp:
            if not line.startswith("@@"):
                continue
            tag, *fields = line.split()
            if tag == "@@T":
                r, g, a, b, w0, w1, w2, wrong = map(int, fields[:-1])
                bw = float(fields[-1])
                expect = (1, 11, 12) if payload is not None else (1, 1, 1)
                require(
                    r not in trials
                    and g == r % 8
                    and a < b
                    and (w0, w1, w2) == expect
                    and wrong == 0
                    and 0 < bw < 1e5,
                    f"rank {r} validation",
                )
                trials[r] = (a, b, bw)
            elif tag == "@@P":
                h, j, *times = map(int, fields)
                clocks_raw[h, j].append(times)
            elif tag == "@@D":
                h, i, t, x, lat = map(int, fields)
                samples[h, i].append((t, x, lat))
            elif tag == "@@C":
                h, i, k = map(int, fields)
                require((h, i) not in counts, "duplicate count")
                counts[h, i] = k
            elif tag == "@@R":
                i, *nxt = map(int, fields)
                require(i not in rings, "duplicate ring")
                rings[i] = nxt
            elif tag == "@@N":
                r, host, channels = fields
                r = int(r)
                require(r not in network and host == HOSTS[nodes][r // 8], "rank-host mapping")
                network[r] = int(channels)
            elif tag == "@@Z":
                end.append(int(fields[0]))
            else:
                raise ValueError("unexpected record " + tag)
    require(
        end == [n] and set(trials) == set(network) == set(range(n)) and sum(network.values()) > 0,
        "incomplete run or NET/IB channel evidence",
    )
    lower, upper = ring_range(rings, n, op) if payload is None else (payload, payload)
    require(payload is None or not rings, "unexpected ring data for XML")
    maps, bound = clocks(clocks_raw, nodes)
    start = min(maps[r // 8](a) for r, (a, b, bw) in trials.items())
    stop = max(maps[r // 8](b) for r, (a, b, bw) in trials.items())
    mean_ns = statistics.mean(b - a for a, b, bw in trials.values())
    bw = S / mean_ns
    require(all(math.isclose(bw, b, rel_tol=1e-8) for t, e, b in trials.values()), "AlgBW time mismatch")
    span = stop - start
    require(0 < span <= 120 * 10**9, "invalid call span")
    stats = dict(
        algbw_GBps=bw,
        mean_rank_ms=mean_ns / 1e6,
        span_ms=span / 1e6,
        clock_max_width_ns=bound,
        payload_low=lower,
        payload_high=upper,
        network_channels_logged=sum(network.values()),
    )
    if not sampled:
        require(not samples and not counts, "unexpected sampling")
        return stats, [], []
    keys = {(h, i) for h in range(nodes) for i in range(8)}
    require(set(samples) == keys == set(counts), "missing counter")
    series = {}
    devices = []
    for h, i in sorted(keys):
        s = samples[h, i]
        require(len(s) == counts[h, i], "dropped text records")
        vals, info = windowize(s, start, stop, maps[h])
        k = h * 4 + i % 4
        series[i // 4, k] = vals
        devices.append(
            dict(device=labels(nodes)[k], direction="rx" if i >= 4 else "tx", reads=len(s), **info)
        )
    tx, rx = [sum(d["upper_bytes"] for d in devices if d["direction"] == name) for name in ("tx", "rx")]
    require(
        all(0.95 * lower <= v <= 1.20 * upper for v in (tx, rx)),
        f"counter coverage vs expected bytes | {tx} TX {rx} RX vs [{lower},{upper}]",
    )
    require(abs(tx - rx) <= 0.05 * max(tx, rx), "aggregate TX/RX mismatch")
    background = sum(x["guard_bytes"] for x in devices)
    require(background <= max(131072, 0.001 * (tx + rx)), f"guard traffic {background} bytes")
    worst = max(x["max_gap_ns"] for x in devices)
    require(
        worst <= 2_000_000 and max(x["p95_gap_ns"] for x in devices) <= 1_000_000,
        f"counter sampling too sparse, max {worst} ns",
    )
    m = 4 * nodes
    rows = []
    for j, a in enumerate(range(0, span, BIN_NS)):
        b = min(span, a + BIN_NS)
        row = {"start_ns": a, "end_ns": b}
        for direction, prefix in enumerate(["tx", "rx"]):
            for k, label in enumerate(labels(nodes)):
                row[label + "_" + prefix + "_bytes"] = series[direction, k][j]
        rows.append(row)
    stats.update(
        mean_tx_pct=tx * 8 / span / m / 2,
        mean_tx_Gbps=tx * 8 / span / m,
        mean_rx_Gbps=rx * 8 / span / m,
        tx_bytes=tx,
        rx_bytes=rx,
        guard_bytes=background,
        max_gap_ns=worst,
        boundary_fraction=sum(d["upper_bytes"] - d["lower_bytes"] for d in devices) / (tx + rx),
    )
    return stats, rows, devices


def timeline(rows, nodes):
    for i in range(0, len(rows), 20):
        group = rows[i : i + 20]
        left, right = group[0]["start_ns"], group[-1]["end_ns"]
        rates = [sum(r[label + "_tx_bytes"] for r in group) * 8 / (right - left) for label in labels(nodes)]
        yield left, right, rates


def analyze(directory, nodes, op, sampled, payload):
    stats, rows, devices = parse(directory / "stdout.txt", nodes, op, sampled, payload)
    if sampled:
        table(directory / "200us.csv", rows)
        table(directory / "counters.csv", devices)
        v = list(timeline(rows, nodes))
        stats["max_display_pct"] = max(max(r) for a, b, r in v) / 2
        stats["over_100_count"] = sum(x > 200 for a, b, r in v for x in r)
        stats["over_100_full_windows"] = sum(x > 200 for a, b, r in v if b - a == 4000000 for x in r)
        require(
            math.isclose(sum(sum(r) * (b - a) / 8 for a, b, r in v), stats["tx_bytes"], rel_tol=1e-9),
            "TX conservation",
        )
    return stats
