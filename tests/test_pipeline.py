"""Synthetic fixtures only. No SSH, NVIDIA devices or writes outside the test directory."""

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "nic"))
import analyze
import rank as worker
from buffers import configure, schedule
from protocol import BIN, HOSTS, MIB, OPS, S, sha, write, xml_info
from run import Controller, catalog, event_plan, plan_ops, select, smoke_plan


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
        ops = {
            op: {
                k: configure(dict(sha256=k, chunks=128, channels=4, max_count=1))
                for k in ["A", "B", "TE-CCL", "SyCCL"]
            }
            for op in OPS
        }
        for group in ops.values():
            group["NCCL"] = configure(dict(payload=None))
        records = [
            dict(
                phase=phase,
                repeat=i,
                op=op,
                method=method,
                key=k,
                NCCL_BUFFSIZE=b,
                algbw_GBps=([50, 1, 1] if k == "A" else [5, 5, 5])[i - 1] + (b == 8 * MIB),
            )
            for phase, i, op, method, k, b in event_plan(ops)
        ]
        win, values = select(ops, records)
        self.assertEqual([win[op]["VeriCCL"]["key"] for op in OPS], ["B", "B"])
        self.assertTrue(
            all(row["NCCL_BUFFSIZE"] == 8 * MIB for group in win.values() for row in group.values())
        )
        self.assertEqual(len(list(event_plan(ops, win))), 48)
        for bad in [records[:-1], records[:-1] + records[:1]]:
            with self.assertRaises(ValueError):
                select(ops, bad)

    def test_buffers(self):
        for k, expected in [(512, 8), (256, 16), (128, 32), (64, 64), (32, 64), (8, 64)]:
            entry = configure(dict(chunks=k, channels=8, max_count=1))
            self.assertEqual(entry["start_bytes"], expected * MIB)
            for b in entry["buffers"]:
                s = schedule(entry, b)
                self.assertEqual((s["rounds_per_chunk"] - 1) * (b // 2) + s["last_round_bytes"], S // k)
                self.assertEqual(s["rounds_per_chunk"], max(1, S // k // (b // 2)))
            self.assertEqual(configure(entry, "start")["buffers"], [expected * MIB])
            self.assertEqual(configure(entry, "fixed16")["buffers"], [16 * MIB])
        multi = configure(dict(chunks=512, channels=4, max_count=3))
        self.assertEqual(schedule(multi, 16 * MIB)["count_limit"], 2)
        self.assertEqual(schedule(multi, 4 * MIB)["rounds_per_chunk"], 2)
        for k in (0, 7):
            with self.assertRaises(ValueError):
                schedule(dict(chunks=k, max_count=1), 4 * MIB)
        with self.assertRaises(ValueError):
            configure(entry, "invalid")

    def test_excluded_channels(self):
        sys.path.insert(0, str(BASE / "synthesis"))
        from generate import recipe

        xml = BASE / catalog(2, "ag")["candidates"]["rail-s1-c1"]["xml"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.xml"
            for c in (3, 5, 6, 7):
                with self.assertRaises(ValueError):
                    recipe(2, "ag", 16, c)
                path.write_text(xml.read_text().replace('nchannels="1"', f'nchannels="{c}"'))
                with self.assertRaises(ValueError):
                    xml_info(path, 2, "ag")

    def test_multichannel_plan(self):
        config = {"2x8": {}}
        for op, s in (("ag", 2), ("ar", 16)):
            cases = catalog(2, op)["candidates"]
            config["2x8"][op] = {
                "TE-CCL": str(BASE / cases[f"rail-s{s}-c1"]["xml"]),
                "SyCCL": str(BASE / cases[f"rail-s{s}-c2"]["xml"]),
                "VeriCCL": "4+8",
            }
        ops = plan_ops(2, config)
        self.assertEqual(len(list(event_plan(ops))), 270)
        trials = [
            (op, ops[op][k]["channels"], b)
            for phase, i, op, method, k, b in smoke_plan(ops, 2)
            if method == "VeriCCL"
        ]
        self.assertEqual(
            trials, [("ag", 4, 16 * MIB), ("ag", 8, 16 * MIB), ("ar", 4, 32 * MIB), ("ar", 8, 32 * MIB)]
        )
        for op in OPS:
            self.assertEqual(
                {v["channels"] for k, v in ops[op].items() if k.startswith(("rail-", "tree-"))}, {4, 8}
            )

    def test_numbered_xml(self):
        sys.path.insert(0, str(BASE / "synthesis"))
        from generate import export_stem

        for nodes in HOSTS:
            for op, count in (("ag", 14), ("ar", 22)):
                cases = catalog(nodes, op)["candidates"]
                names = {Path(v["xml"]).name for v in cases.values()}
                self.assertEqual(names, {f"vericcl-{op}-{nodes}x8-{i}.xml" for i in range(1, count + 1)})
                for key, item in cases.items():
                    _, s, c = key.split("-")
                    self.assertEqual(
                        export_stem(nodes, op, int(s[1:]), int(c[1:]), item["sha256"]), Path(item["xml"]).stem
                    )
        inputs = {"2x8": {}}
        for op, s in (("ag", 2), ("ar", 16)):
            cases = catalog(2, op)["candidates"]
            inputs["2x8"][op] = {
                "TE-CCL": str(BASE / cases[f"rail-s{s}-c1"]["xml"]),
                "SyCCL": str(BASE / cases[f"rail-s{s}-c2"]["xml"]),
                "VeriCCL": f"vericcl-{op}-2x8-1.xml",
            }
        inputs["2x8"]["ar"]["VeriCCL-F2"] = "historical"
        ops = plan_ops(2, inputs)
        self.assertEqual(ops["ag"]["rail-s16-c4"]["file"], "vericcl-ag-2x8-1.xml")
        self.assertEqual(ops["ar"]["rail-s128-c4"]["file"], "vericcl-ar-2x8-1.xml")
        self.assertEqual(ops["ar"]["VeriCCL-F2"]["file"], "vericcl-ar-2x8-23.xml")

    def test_semantic_audit(self):
        sys.path.insert(0, str(BASE / "synthesis"))
        from check_rounds import audit

        path = BASE / catalog(2, "ag")["candidates"]["rail-s1-c1"]["xml"]
        entry = configure(xml_info(path, 2, "ag"))
        self.assertEqual(audit(path, entry, "ag")["cross_bytes_per_channel"], S)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "wrong.xml"
            for before, after in [('dstoff="8"', 'dstoff="1"'), ('hasdep="1"', 'hasdep="0"')]:
                bad.write_text(path.read_text().replace(before, after, 1))
                with self.assertRaises(ValueError):
                    audit(bad, entry, "ag")

    def test_worker_receives_matching_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "2x8/payload"
            root.mkdir(parents=True)
            (Path(tmp) / "permit").write_text("gpu1 isolated")
            for f in ("protocol.py", "rank.py", BIN["ag"], "in.xml"):
                (root / f).write_text(f)
            buff = 32 * MIB
            j = root / "manifest.json"
            write(
                j,
                dict(
                    hosts=HOSTS[2],
                    original_hosts=dict(gpu1="fixture"),
                    scripts={f: sha(root / f) for f in ("protocol.py", "rank.py")},
                    binaries={"ag": sha(root / BIN["ag"])},
                    ops={
                        "ag": {
                            "rail-s8-c8": dict(
                                file="in.xml",
                                sha256=sha(root / "in.xml"),
                                chunks=128,
                                channels=8,
                                buffers=[16 * MIB, buff],
                            )
                        }
                    },
                ),
            )
            args = (2, "ag", "rail-s8-c8", f"tune-1-ag-VeriCCL-rail-s8-c8-b{buff}-12345678", sha(j))
            env = dict(
                OMPI_COMM_WORLD_RANK="1",
                OMPI_COMM_WORLD_LOCAL_RANK="1",
                OMPI_COMM_WORLD_LOCAL_SIZE="8",
                OMPI_COMM_WORLD_SIZE="16",
                NCCL_BUFFSIZE=str(16 * MIB),
            )

            def fake_binary(cmd, env, check):
                self.assertEqual(env["NCCL_BUFFSIZE"], str(buff))
                self.assertEqual(env["NIC_XML_CHANNELS"], "8")
                self.assertEqual(env["NIC_XML_CHUNKS"], "128")
                Path(env["NCCL_DEBUG_FILE"]).write_text(
                    "Using network IB via NET/IB/ "
                    + " ".join(f"[{i}]mlx5_bond_{i}:1/RoCE" for i in range(1, 5))
                    + " MSCCL: Parsing algorithm "
                    + env["MSCCL_XML_FILES"]
                )

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(worker, "__file__", str(root / "rank.py")))
                stack.enter_context(patch.object(worker.socket, "gethostname", return_value="fixture"))
                mock_os = stack.enter_context(patch.object(worker, "os"))
                mock_os.readlink.return_value = "isolated"
                mock_os.environ = env
                binary = stack.enter_context(patch.object(worker.sp, "run", side_effect=fake_binary))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                with self.assertRaisesRegex(ValueError, "buffer mismatch"):
                    worker.main(*args)
                binary.assert_not_called()
                env["NCCL_BUFFSIZE"] = str(buff)
                worker.main(*args)
                binary.assert_called_once()

    def test_paths_and_ranks(self):
        xml = BASE / catalog(2, "ag")["candidates"]["rail-s1-c1"]["xml"]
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
                    cmd, env, e = c.launch(
                        (phase, 1, "ag", key, key, 8 * MIB), "foo", {"file": "ag-TE-CCL.xml"}
                    )
                    self.assertEqual(e["NCCL_BUFFSIZE"], str(8 * MIB))
                    self.assertEqual(e["NIC_SAMPLE"], "1" if phase in ("measure", "smoke") else "0")
                    self.assertNotIn("mlx5_bond_0", e["NCCL_IB_HCA"])
                    self.assertIn("gpu3:8,gpu2:8,gpu1:8,gpu0:8", cmd)
                    self.assertEqual("MSCCL_XML_FILES" in env, key != "NCCL")
                    self.assertEqual(e["NCCL_ALGO"], "RING" if key == "NCCL" else "MSCCL,RING")


if __name__ == "__main__":
    unittest.main()
