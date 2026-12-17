"""Synthetic fixtures only. No SSH, NVIDIA devices or writes outside the test directory."""

import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "nic"))
import analyze
from protocol import HOSTS, OPS, S, xml_info
from run import Controller, event_plan, select


def fixture(file, nodes, op, xml=True, sampled=True, repeat=1):
    n = 8 * nodes
    # Intentionally different clock origins. Rank spans have a partial last window.
    span = (27 if op == "ag" else 58) * 1_000_000 + repeat * 584000
    start = 1000000000000
    drift = [0, 918765432, -183401512, 291431]
    payload = S * (nodes - 1) * (1 if op == "ag" else 2)
    if not xml:
        payload = S * (n - 1) // n * nodes * (1 if op == "ag" else 2)
    words = payload // (4 * nodes) // 4
    out = io.StringIO()

    def emit(*fields):
        print(*fields, file=out)

    for rank in range(n):
        stamp = start + drift[rank // 8]
        emit("@@T", rank, rank % 8, stamp, stamp + span, 1, 11 if xml else 1, 12 if xml else 1, 0, S / span)
        emit("@@N", rank, HOSTS[nodes][rank // 8], 1)
    for h in range(1, nodes):
        for phase, t in enumerate([start - 20_000_000, start + span + 20_000_000]):
            for j in range(80):
                x = t + j * 10000
                emit("@@P", h, phase, x, x + drift[h] + 500, x + drift[h] + 600, x + 1100)
    if sampled:
        for h in range(nodes):
            for i in range(8):
                k = 0
                for dt in range(-7000000, span + 7500000, 200000):
                    f = min(1, max(0, dt / span))
                    value = f + 0.23 * math.sin((h + i % 4 + 1) * f * math.tau) / ((h + i % 4 + 1) * math.tau)
                    emit("@@D", h, i, start + drift[h] + dt, 2**55 + round(value * words), 12000)
                    k += 1
                emit("@@C", h, i, k)
    emit("@@Z", n)
    if not xml:
        emit("@@R", 0, *[(i + 1) % n for i in range(n)])
    file.write_text(out.getvalue())
    return payload if xml else None


class Pipeline(unittest.TestCase):
    def test_coverage_clock_count_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "log"
            for n in (2, 4):
                for op in OPS:
                    for xml in (True, False):
                        p = fixture(f, n, op, xml)
                        stats, rows, devices = analyze.parse(f, n, op, True, p)
                        self.assertEqual(len(devices), 8 * n)
                        self.assertEqual(stats["tx_bytes"], stats["payload_low"])
                        self.assertEqual(stats["clock_max_width_ns"], 1000)
                        self.assertAlmostEqual(stats["span_ms"], (27 if op == "ag" else 58) + 0.584)
                        self.assertGreater(stats["tx_bytes"], 2**31 - 1)
                        self.assertEqual(rows[-1]["end_ns"], round(stats["span_ms"] * 1e6))
                        self.assertEqual(stats["guard_bytes"], 0)
            p = fixture(f, 2, "ar")
            content = f.read_text()
            for change in ["@@D ", "@@C ", "@@P ", "@@N ", "@@Z ", "@@T ", "1 11 12 0 "]:
                f.write_text(content.replace(change, "BAD ", 1))
                with self.assertRaises(ValueError):
                    analyze.parse(f, 2, "ar", True, p)
            f.write_text(content)
            with self.assertRaises(ValueError):
                analyze.parse(f, 2, "ar", True, p * 2)

    def test_missing_time_reset_no_clipping(self):
        rows = [
            (-8000000, 0, 1),
            (-100000, 0, 1),
            (150000, 1, 1),
            (250000, 2, 1),
            (450000, 3, 1),
            (8000000, 3, 1),
        ]
        values, stats = analyze.windowize(rows, 0, 400000, lambda t: t)
        self.assertEqual(values, [6, 6])
        self.assertEqual(stats["lower_bytes"], 4)
        self.assertEqual(stats["upper_bytes"], 12)
        rows[-1] = (8000000, 2, 1)
        with self.assertRaises(ValueError):
            analyze.windowize(rows, 0, 400000, lambda t: t)
        with self.assertRaises(ValueError):
            analyze.ring_range({0: [1, 0, 3, 2]}, 4, "ag")

    def test_selection(self):
        ops = {op: {k: dict(sha256=k) for k in ["A", "B", "NCCL", "TE-CCL", "SyCCL"]} for op in OPS}
        records = [
            dict(op=op, key=k, algbw_GBps=([50, 1, 1] if k == "A" else [5, 5, 5])[i - 1])
            for phase, i, op, method, k in event_plan(ops)
        ]
        win, values = select(ops, records)
        self.assertEqual(win, dict(ag="B", ar="B"))
        self.assertEqual(len(list(event_plan(ops, win))), 48)
        with self.assertRaises(ValueError):
            select(ops, records[:-1])

    def test_paths_and_ranks(self):
        xml = BASE / "xml/2x8/ag/rail-s1-c1.xml"
        self.assertEqual(xml_info(xml, 2, "ag")["payload"], S)
        for n, op in [(2, "ar"), (4, "ag")]:
            with self.assertRaises(ValueError):
                xml_info(xml, n, op)
        with tempfile.TemporaryDirectory() as tmp:
            c = Controller.__new__(Controller)
            c.n = 4
            c.hosts = HOSTS[4]
            c.root = c.payload = Path(tmp)
            c.mfile = xml
            for phase in ["measure", "smoke", "control", "tune"]:
                for key in ["NCCL", "TE-CCL"]:
                    cmd, env, e = c.launch((phase, 1, "ag", key, key), "foo")
                    self.assertEqual(e["NIC_SAMPLE"], "1" if phase in ("measure", "smoke") else "0")
                    self.assertNotIn("mlx5_bond_0", e["NCCL_IB_HCA"])
                    self.assertIn("gpu3:8,gpu2:8,gpu1:8,gpu0:8", cmd)
                    self.assertEqual("MSCCL_XML_FILES" in env, key != "NCCL")
                    self.assertEqual(e["NCCL_ALGO"], "RING" if key == "NCCL" else "MSCCL,RING")


if __name__ == "__main__":
    unittest.main()
