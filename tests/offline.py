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
from plot import load
from protocol import BIN, F2, HOSTS, METHODS, OPS, S, read, require, sha, write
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
        group = {"NCCL": dict(payload=None)}
        keys = METHODS[1:3] + list(run.catalog(nodes, op)["candidates"])
        if nodes == 2 and op == "ar":
            keys.append(F2)
        for key in keys:
            path = ctrl.payload / f"{op}-{key}.xml"
            path.write_text("inert fixture " + key)
            group[key] = dict(
                file=path.name, sha256=sha(path), payload=S * (nodes - 1) * (2 if op == "ar" else 1)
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
        repeat = int(ident.split("-")[1])
        fixture(Path(stdout.name), nodes, op, key != "NCCL", env["NIC_SAMPLE"] == "1", repeat)
        calls.append(ident)
        return SimpleNamespace(returncode=0)

    with patch.object(run, "sp", SimpleNamespace(run=fake_run)), contextlib.redirect_stdout(io.StringIO()):
        ctrl.run("smoke")
        ctrl.run("all")
        ctrl.run("report")
        require(len(calls) == (153 if nodes == 2 else 146), "duplicate or missing run")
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
