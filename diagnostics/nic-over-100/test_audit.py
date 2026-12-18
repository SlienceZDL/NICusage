"""Synthetic CPU-only checks for audit.py and compare_ports.py."""

import contextlib
import csv
import io
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import audit
import compare_ports as phy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from offline import fixture, mock_deployment, run
from analyze import windowize


class Windows(unittest.TestCase):
    def test_lag_and_identifiability(self):
        rows = list(audit.demo())
        self.assertEqual([w["old_pct"] for w in rows], [95, 95, 93.8125, 190])
        self.assertEqual([w["uniform_pct"] for w in rows], [95, 47.5, 93.8125, 95])
        for two in (rows[:2], rows[2:]):
            self.assertEqual(sum(w["old_B"] for w in two), 96_187_500)
            s = audit.summarize([dict(w, port="p") for w in two], 4_050_000, 1)
            self.assertEqual(s["old_mean_pct"], 95)
            self.assertEqual(s["full_over"], 0)
        self.assertEqual(s["tail_over"], 1)

    def test_single_interval_spanning_both_edges(self):
        big = 2**60
        w = audit.split([(-10, big, 4), (30, big + 100, 4)], 10, 20)[0]
        self.assertEqual((w["inner_B"], w["old_B"], w["uniform_B"], w["outer_B"]), (0, 400, 100, 400))
        self.assertEqual(w["old_pct"], 160)
        self.assertEqual(w["part"], "tail")

    def test_complete_and_interior(self):
        # Repeated readings followed by a burst. Reweighting the call edges cannot fix it.
        rows = [(t, v, 7) for t, v in [(0, 0), (100, 0), (200, 1250), (300, 1875)]]
        cells = audit.split(rows, 300, 100)
        self.assertEqual([w["part"] for w in cells], ["first", "interior", "last"])
        self.assertEqual([w["old_pct"] for w in cells], [0, 200, 100])
        result = audit.summarize([dict(w, port="p") for w in cells], 300, 1)
        for key in ("interior_over", "full_over", "inner_over", "uniform_over"):
            self.assertEqual(result[key], 1)
        self.assertEqual(result["uniform_mean_pct"], 100)

    def test_full_first_and_last_can_straddle(self):
        v = [(-100, 0, 1), (100, 800, 1), (200, 800, 1), (400, 1600, 1)]
        w = audit.split(v, 300, 100)
        self.assertEqual([r["old_pct"] for r in w], [128, 0, 128])
        self.assertEqual([r["uniform_pct"] for r in w], [64, 0, 64])
        self.assertEqual(sum(r["inner_B"] for r in w), 0)

    def test_full_window_can_share_the_tail_sample(self):
        # A sample from 7.95 to 8.15 ms intersects both the second full
        # window and a 50 us tail. Its entire delta is packed into 100 us.
        times = list(range(0, 7_950_001, 50_000)) + [8_150_000]
        cells = audit.split([(t, t * 25 // 4, 2) for t in times], 8_050_000, 4_000_000)
        self.assertEqual([w["edge_intervals"] for w in cells], [0, 1, 1])
        self.assertEqual([w["uniform_pct"] for w in cells], [100, 100, 100])
        result = audit.summarize([dict(w, port="p") for w in cells], 8_050_000, 1)
        self.assertEqual((result["interior_over"], result["tail_over"], result["untouched_over"]),
                         (1, 1, 0))
        self.assertAlmostEqual(result["over_time_pct"], 100 * 4.05 / 8.05)

    def test_random_legacy_parity_and_window_invariance(self):
        rng = random.Random(795)
        for _ in range(25):
            span = rng.randrange(1, 20_000_001)
            t, val = -6_000_000, 2**56
            data = [(t, val, 1)]
            while t <= span + 5_000_000:
                t += rng.randint(25_000, 1_900_000)
                val += rng.randrange(1_000_000)
                data.append((t, val, 5))
            orig, stats = windowize(data, 0, span, lambda t: t)
            call = audit.split(data, span, span)[0]
            self.assertEqual(call["inner_B"], stats["lower_bytes"])
            self.assertEqual(call["outer_B"], stats["upper_bytes"])
            for ms in (1, 2, 4, 8):
                windows = audit.split(data, span, ms * audit.MS)
                self.assertAlmostEqual(math.fsum(w["uniform_B"] for w in windows), call["uniform_B"], delta=.01)
                for j, w in enumerate(windows):
                    self.assertAlmostEqual(w["old_B"], sum(orig[j * 5 * ms:(j + 1) * 5 * ms]), delta=.01)

    def test_inconsistent_samples(self):
        for samples in ([(0, 8, 1), (10, 7, 1)], [(0, 1, 1), (0, 1, 1), (10, 1, 1)],
                        [(0, 1, 1), (9, 1, 1)], [(0, 1, 1), (10, 1, -1)]):
            with self.assertRaises(ValueError):
                audit.split(samples, 10, 10)


class Deployment(unittest.TestCase):
    def test_accepted_replay_is_read_only(self):
        for n, method in ((2, "NCCL"), (4, "TE-CCL")):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                ctrl = mock_deployment(root, n)
                plan = run.smoke_plan(audit.read(ctrl.mfile)["ops"], n)
                ev = next(e for e in plan if e[3] == method)
                def simulate(argv, env, stdout, stderr):
                    fixture(Path(stdout.name), n, ev[2], method != "NCCL")
                    return SimpleNamespace(returncode=0)
                with patch.object(run, "sp", SimpleNamespace(run=simulate)), contextlib.redirect_stdout(io.StringIO()):
                    rec = ctrl.trial(ev)

                def snapshot():
                    return {p: audit.sha(p) for p in root.rglob("*") if p.is_file()}

                before = snapshot()
                args = SimpleNamespace(root=root, phase="smoke", run=rec["run"], width=4, port=None, view="summary")
                summary, = audit.results(args)
                self.assertAlmostEqual(summary["old_mean_pct"], rec["mean_tx_pct"])
                self.assertEqual(summary["old_over"], rec["over_100_count"])
                args.view = "ports"
                self.assertEqual(len(list(audit.results(args))), n * 4)
                args.port = summary["peak_port"]
                args.view = "windows"
                self.assertTrue(all(w["port"] == args.port for w in audit.results(args)))
                args.view = "intervals"
                self.assertTrue(any(w["start_ns"] < 0 for w in audit.results(args)))
                self.assertEqual(before, snapshot())
                log = root / "runs" / run.event_id(ev) / rec["run"] / "stdout.txt"
                log.write_text(log.read_text() + "\n")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    list(audit.results(args))

    def test_demo_csv(self):
        stream = io.StringIO()
        with patch.object(sys, "argv", ["audit.py", "--demo"]), contextlib.redirect_stdout(stream):
            audit.main()
        self.assertEqual(len(list(csv.DictReader(io.StringIO(stream.getvalue())))), 4)


class Physical(unittest.TestCase):
    def test_lacp_mapping_guard(self):
        rdma = Path("/sys/class/infiniband/mlx5_bond_1/ports/1")
        values = {
            "slaves": "p0 p1", "mode": "802.3ad 4", "xmit_hash_policy": "layer3+4 1",
            "carrier": "1", "state": "4: ACTIVE", "link_layer": "Ethernet",
            "bond1": "Number of ports: 2", "ndevs": "bond1", "types": "RoCE v2",
        }

        def read_text(path):
            if path.name == "speed":
                return "200000" if path.parent.name == "bond1" else "100000"
            return values[path.parent.name if path.name == "3" else path.name]

        with patch.object(Path, "read_text", read_text):
            self.assertEqual(phy.members("bond1", rdma), ["p0", "p1"])
            for key, bad in (("ndevs", "bond2"), ("slaves", "p0 p0"), ("carrier", "0"),
                             ("bond1", "Number of ports: 1"), ("state", "1: DOWN")):
                with patch.dict(values, {key: bad}), self.assertRaises(ValueError):
                    phy.members("bond1", rdma)

    def test_timestamps_and_reset(self):
        before = [(10, 20, 300), (30, 40, 60), (50, 60, 70)]
        after = [(1010, 1020, 10300), (2030, 2040, 12060), (4050, 4060, 16070)]
        result = phy.compare(before, after)
        self.assertEqual(result["rdma"]["Gbps"], 80)
        self.assertEqual(result["physical_sum_Gbps"], 80)
        self.assertEqual(result["end_spread_ms"], 3050 / 1e6)
        after[1] = (2030, 2040, 59)
        with self.assertRaises(ValueError):
            phy.compare(before, after)

    def test_exact_phy_name(self):
        with patch.object(phy.subprocess, "run") as fake:
            fake.return_value.stdout = "tx_bytes: 10\n  tx_bytes_phy: 234\n"
            self.assertEqual(phy.physical("p0"), 234)
            for text in ("tx_bytes: 10\n", "tx_bytes_phy: 1\ntx_bytes_phy: 1\n"):
                fake.return_value.stdout = text
                with self.assertRaises(ValueError):
                    phy.physical("p0")


if __name__ == "__main__":
    unittest.main()
