"""Exercise control flow with synthetic output in a disposable directory. No MPI or SSH."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nic"))
import run
from buffers import configure
from plot import load
from protocol import BIN, F2, F2_XML, HOSTS, METHODS, OPS, S, read, require, sha, write
from test_pipeline import BASE, fixture


def mock_deployment(root, nodes):
    ctrl = run.Controller.__new__(run.Controller)
    ctrl.n = nodes
    ctrl.hosts = HOSTS[nodes]
    ctrl.root = root
    ctrl.payload = root / "payload"
    ctrl.payload.mkdir(parents=True)
    ctrl.mfile = ctrl.payload / "manifest.json"
    ctrl.probes = lambda: {h: dict(lib_sha="fixture", errors={}) for h in ctrl.hosts}
    ops = {}
    for op in OPS:
        (ctrl.payload / BIN[op]).write_text("inert test fixture")
        group = {"NCCL": configure(dict(payload=None))}
        keys = METHODS[1:3] + list(run.catalog(nodes, op)["candidates"])
        if nodes == 2 and op == "ar":
            keys.append(F2)
        for key in keys:
            item = run.catalog(nodes, op)["candidates"].get(
                key, dict(chunks=64 if key == F2 else 32, channels=2)
            )
            name = F2_XML if key == F2 else item.get("xml", f"{op}-{key}.xml")
            path = ctrl.payload / Path(name).name
            path.write_text("inert fixture " + key)
            group[key] = configure(
                dict(
                    file=path.name,
                    sha256=sha(path),
                    payload=S * (nodes - 1) * (2 if op == "ar" else 1),
                    chunks=item["chunks"],
                    channels=item["channels"],
                    max_count=1,
                )
            )
        ops[op] = group
    write(
        ctrl.mfile,
        dict(
            ops=ops,
            lib_sha="fixture",
            hosts=ctrl.hosts,
            binaries={op: sha(ctrl.payload / exe) for op, exe in BIN.items()},
            scripts={p.name: sha(p) for p in (BASE / "nic").glob("*.py")},
        ),
    )
    (root / "manifest.sha256").write_text(sha(ctrl.mfile))
    return ctrl


def exercise(root, nodes):
    ctrl = mock_deployment(root, nodes)
    calls = []

    def fake_run(argv, env, stdout, stderr):
        op, key, ident, digest = argv[-4:]
        require(digest == sha(ctrl.mfile), "manifest")
        require(
            "NCCL_BUFFSIZE" in argv and ident.rsplit("-", 2)[-2] == "b" + env["NCCL_BUFFSIZE"],
            "buffer export",
        )
        if key != "NCCL":
            filename = read(ctrl.mfile)["ops"][op][key]["file"]
            require(Path(env["MSCCL_XML_FILES"]) == ctrl.payload / filename, "staged XML name")
        repeat = int(ident.split("-")[1])
        fixture(Path(stdout.name), nodes, op, key != "NCCL", env["NIC_SAMPLE"] == "1", repeat)
        calls.append(ident)
        return SimpleNamespace(returncode=0)

    with patch.object(run, "sp", SimpleNamespace(run=fake_run)), contextlib.redirect_stdout(io.StringIO()):
        ctrl.run("smoke")
        ctrl.run("all")
        ctrl.run("report")
        require(len(calls) == (656 if nodes == 2 else 613) == len(set(calls)), "duplicate or missing run")
        require(
            len((root / "best-by-xml.csv").read_text().splitlines()) == 41 + (nodes == 2),
            "missing per-XML scores",
        )
        require(len((root / "best-by-channel.csv").read_text().splitlines()) == 9, "missing channel scores")
        require(
            all(
                r["NCCL_BUFFSIZE"] == 4 * 2**20
                for group in read(root / "selection.json")["selected"].values()
                for r in group.values()
            ),
            "tie-break",
        )
        cached = next((root / "runs").glob("tune-*/accepted.json"))
        saved = read(cached)
        altered = dict(saved, NCCL_BUFFSIZE=7)
        write(cached, altered)
        try:
            ctrl.tune(False)
        except ValueError as exc:
            require("cached event mismatch" in str(exc), "unexpected buffer error")
        else:
            raise RuntimeError("modified buffer accepted")
        write(cached, saved)
        require(len(list((root / "runs").glob("*/accepted.json"))) == len(calls), "acceptance")
        cached = next((root / "runs").glob("tune-*/accepted.json"))
        edited = read(cached)
        edited["algbw_GBps"] += 1
        write(cached, edited)
        try:
            ctrl.tune(False)
        except ValueError as exc:
            require("tuning replay" in str(exc), "unexpected error")
        else:
            raise RuntimeError("modified result accepted")
    out = root / "figures"
    for op in OPS:
        data = out / (op + "-timeline.csv")
        expect = load(data, op, nodes)
        require(len(expect) == 4 + int(nodes == 2 and op == "ar"), "row count")
        require(all(row[-1] == "r3" for group in expect.values() for row in group), "median selection")
        require((out / (op.upper() + "-NIC.pdf")).read_bytes().startswith(b"%PDF-"), "missing PDF")
        cmd = [sys.executable, str(BASE / "nic/plot.py"), str(nodes), op]
        proc = subprocess.run([*cmd, str(data), "--text"], capture_output=True, check=True)
        saved = root / f"{op}-copy.csv"
        saved.write_bytes(proc.stdout)
        require(
            sha(saved) == proc.stderr.decode().strip().split()[-1] and load(saved, op, nodes) == expect,
            "terminal table",
        )
        subprocess.run([*cmd, str(saved), "--out", str(root / "replot")], check=True)
        name = op.upper() + "-NIC.png"
        require(sha(out / name) == sha(root / "replot" / name), "replot")
    print(f"{nodes}x8 | {len(calls)} simulated starts | verified replay, tamper detection, and both plots")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        os.environ["MPLCONFIGDIR"] = str(Path(temp) / "mpl")
        for count in (2, 4):
            exercise(Path(temp) / str(count), count)
