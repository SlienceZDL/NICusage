"""Local validation or gpu3-only controller. Nothing here publishes results."""

import argparse
import collections
import fcntl
import json
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess as sp
import tarfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import analyze, table
from protocol import (
    BIN,
    CUDA,
    F2,
    HCA,
    HOSTS,
    LIB,
    METHODS,
    MPI,
    OPS,
    read,
    require,
    sha,
    write,
    xml_info,
)

SRC = Path(__file__).resolve().parents[1]
PY = "/usr/bin/python3"
SSH = [
    "-oBatchMode=yes",
    "-oStrictHostKeyChecking=yes",
    "-oForwardAgent=no",
    "-oClearAllForwardings=yes",
    "-oUpdateHostKeys=no",
    "-oConnectTimeout=10",
    "-oControlMaster=no",
    "-oControlPath=none",
]
PORT = "17997"
TRIALS = 3
REPEATS = 5


def catalog(n, op):
    return read(SRC / "xml/index.json")[f"{n}x8-{op}"]


def validate():
    for n in HOSTS:
        for op in OPS:
            index = catalog(n, op)
            cases = index["candidates"]
            seen = set()
            for key, item in cases.items():
                got = xml_info(SRC / item["xml"], n, op)
                require(
                    all(got[k] == item[k] for k in got)
                    and item["verify"]
                    and item["parser_ranks"] == n * 8
                    and len(item["symbolic"]) == 9
                    and set(item["symbolic"].values()) == {"valid"},
                    item["xml"],
                )
                require(got["sha256"] not in seen, "duplicate candidate")
                seen.add(got["sha256"])
            first = min(cases, key=lambda k: (cases[k]["predicted_us"], k))
            require(first == index["model_first"], "index order")
            print(f"{n}x8 {op} | {len(cases)} XML | model {first}")
    xml_info(SRC / "xml/historical-F2-2x8-ar.xml", 2, "ar")


def plan_ops(nodes, config):
    result = {}
    for op in OPS:
        raw = config[f"{nodes}x8"][op]
        require(set(raw) in (set(METHODS[1:]), set(METHODS[1:] + [F2])), f"input keys for {op}")
        entries = {"NCCL": dict(payload=None)}

        def add(key, path, expected=None):
            path = Path(path)
            require(path.is_absolute() and path.suffix == ".xml" and path.is_file(), f"check XML path {path}")
            info = xml_info(path, nodes, op)
            if expected:
                require(info["sha256"] == expected, "XML hash mismatch")
            require(
                all(e.get("sha256") != info["sha256"] for e in entries.values()), f"duplicate input {path}"
            )
            entries[key] = dict(file=f"{op}-{key}.xml", src=str(path), **info)

        for alg in METHODS[1:3]:
            add(alg, raw[alg])
        index = catalog(nodes, op)
        chosen = raw["VeriCCL"]
        if chosen == "auto":
            keys = sorted(index["candidates"])
        elif chosen in index["candidates"]:
            keys = [chosen]
        else:
            keys = []
            add("manual", chosen)
        for key in keys:
            item = index["candidates"][key]
            add(key, SRC / item["xml"], item["sha256"])
        if raw.get(F2):
            require(op == "ar", "F2 is AR only")
            path = raw[F2]
            if path == "historical":
                require(nodes == 2, "historical F2 requires 16 ranks")
                path = SRC / "xml/historical-F2-2x8-ar.xml"
            add(F2, path)
        result[op] = entries
    return result


def event_plan(ops, winners=None):
    rng = random.Random(20261217)
    if winners is None:
        grid = [(op, "VeriCCL", key) for op in OPS for key in sorted(ops[op]) if key not in METHODS + [F2]]
        for i in range(1, TRIALS + 1):
            rng.shuffle(grid)
            for op, alg, key in grid:
                yield "tune", i, op, alg, key
    else:
        grid = [
            (op, alg, winners[op] if alg == "VeriCCL" else alg)
            for op in OPS
            for alg in METHODS + ([F2] if F2 in ops[op] else [])
        ]
        for i in range(1, REPEATS + 2):
            rng.shuffle(grid)
            for op, alg, key in grid:
                yield ("measure" if i <= REPEATS else "control"), i, op, alg, key


def event_id(event):
    phase, i, op, alg, key = event
    return f"{phase}-{i}-{op}-{alg}-{key}"


def select(ops, records):
    grouped = collections.defaultdict(list)
    for r in records:
        grouped[r["op"], r["key"]].append(r["algbw_GBps"])
    scores = []
    for op, key in sorted(grouped):
        vals = grouped[op, key]
        require(len(vals) == TRIALS, f"missing tuning runs {key}")
        scores.append(
            dict(
                op=op,
                key=key,
                median=statistics.median(vals),
                minimum=min(vals),
                maximum=max(vals),
                sha256=ops[op][key]["sha256"],
            )
        )
    winners = {
        op: min((r for r in scores if r["op"] == op), key=lambda row: (-row["median"], row["key"]))["key"]
        for op in OPS
    }
    return winners, scores


class Controller:
    def __init__(self, nodes, job):
        require(re.fullmatch(r"[A-Za-z0-9_-]{3,32}", job) is not None, "set NIC_JOB first")
        self.n = nodes
        self.hosts = HOSTS[nodes]
        self.base = Path("/root") / ("nic-" + job)
        self.root = self.base / f"{nodes}x8"
        self.payload = self.root / "payload"
        self.mfile = self.payload / "manifest.json"
        self.probe_code = (SRC / "nic/probe.py").read_text()
        require(
            os.geteuid() == 0 and self.base.resolve() == self.base and not self.root.is_symlink(),
            "private job root",
        )
        self.probe("gpu3", "controller")
        self.root.mkdir(exist_ok=True, mode=0o700)
        self.lock = (self.root / "lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def command(self, host, args, **kwargs):
        require(host in self.hosts + ["gpu3"], "unknown host")
        if host != "gpu3":
            args = ["ssh", *SSH, "-p", PORT, "root@" + host, shlex.join([str(x) for x in args])]
        return sp.run(args, check=True, text=True, timeout=90, **kwargs)

    def probe(self, host, kind="worker"):
        proc = self.command(
            host, [PY, "-I", "-B", "-", self.base, host, kind], input=self.probe_code, stdout=sp.PIPE
        )
        return json.loads(proc.stdout)

    def probes(self):
        with ThreadPoolExecutor(max_workers=self.n) as ex:
            res = dict(zip(self.hosts, ex.map(self.probe, self.hosts)))
        require(len({r["lib_sha"] for r in res.values()}) == 1, "libnccl hashes differ")
        require(len({r["hostname"] for r in res.values()}) == self.n, "duplicate hostnames")
        for host, r in res.items():
            require(
                set(r["addresses"]).isdisjoint(
                    a for h, b in res.items() if h != host for a in b["addresses"]
                ),
                "duplicate management address",
            )
            import socket

            require(socket.gethostbyname(host) in r["addresses"], "controller alias resolution")
        return res

    def check(self):
        snapshots = self.probes()
        require(
            self.probe("gpu3", "controller")["lib_sha"] == snapshots[self.hosts[0]]["lib_sha"],
            "controller MSCCL mismatch",
        )
        write(self.root / "check.json", snapshots)
        for host, row in snapshots.items():
            print(
                host,
                row["driver"],
                "lib bytes",
                row["lib_bytes"],
                "free GiB",
                row["free"] // 2**30,
                "idle max Gb/s",
                round(max(row["idle_Gbps"]), 5),
            )
        print("MSCCL SHA256", snapshots[self.hosts[0]]["lib_sha"])
        return snapshots

    def stage(self, config):
        require(not self.mfile.exists(), "deployment frozen, choose a fresh job for changed inputs")
        snapshots = self.check()
        ops = plan_ops(self.n, read(config))
        attempt = uuid.uuid4().hex[:10]
        build = self.root / ("build-" + attempt)
        sp.run(["bash", SRC / "nic/build.sh", build, CUDA, MPI, LIB.parent], check=True)
        folder = build / "payload"
        folder.mkdir()
        for name in ["rank.py", "protocol.py"]:
            shutil.copyfile(SRC / "nic" / name, folder / name)
        for exe in BIN.values():
            shutil.copy2(build / "bin" / exe, folder / exe)
        for group in ops.values():
            for e in group.values():
                if "file" in e:
                    dst = folder / e["file"]
                    shutil.copyfile(e.pop("src"), dst)
                    require(sha(dst) == e["sha256"], "XML changed while staging")
        write(
            folder / "manifest.json",
            dict(
                ops=ops,
                hosts=self.hosts,
                original_hosts={h: v["hostname"] for h, v in snapshots.items()},
                lib_sha=snapshots[self.hosts[0]]["lib_sha"],
                binaries={op: sha(folder / exe) for op, exe in BIN.items()},
                scripts={p.name: sha(p) for p in (SRC / "nic").glob("*.py")},
                generation=attempt,
            ),
        )
        with tarfile.open(build / "deploy.tgz", "w:gz") as out:
            for f in sorted(folder.iterdir()):
                out.add(f, arcname=f.name)
        digest = sha(build / "deploy.tgz")
        for host in self.hosts:
            if host == "gpu3":
                continue
            # The permit and known host key must match before the first write.
            self.probe(host)
            dest = self.root / ("incoming-" + attempt)
            self.command(
                host,
                [
                    "bash",
                    "-ec",
                    f"umask 077 && test ! -L {self.root} && mkdir -p {self.root}/tmp && mkdir {dest}",
                ],
            )
            sp.run(
                ["scp", *SSH, "-P", PORT, build / "deploy.tgz", f"root@{host}:{dest}/deploy.tgz"],
                check=True,
                timeout=180,
            )
            self.command(
                host,
                [
                    "bash",
                    "-ec",
                    f'''umask 077
cd {dest}
echo "{digest}  deploy.tgz" | sha256sum -c -
mkdir files
tar -xzf deploy.tgz -C files
test ! -e {self.payload}
mv files {self.payload}''',
                ],
            )
        (self.root / "tmp").mkdir(exist_ok=True)
        folder.rename(self.payload)
        (self.root / "manifest.sha256").write_text(sha(self.mfile) + "\n")
        print("Staged", self.root, sha(self.mfile))

    def manifest(self):
        m = read(self.mfile)
        require(sha(self.mfile) == (self.root / "manifest.sha256").read_text().strip(), "manifest mismatch")
        require(
            m["hosts"] == self.hosts and all(sha(SRC / "nic" / k) == v for k, v in m["scripts"].items()),
            "controller or placement changed",
        )
        for op, entries in m["ops"].items():
            require(sha(self.payload / BIN[op]) == m["binaries"][op], "local binary changed")
            for entry in entries.values():
                if "file" in entry:
                    require(sha(self.payload / entry["file"]) == entry["sha256"], "local payload XML changed")
        return m

    def launch(self, event, run):
        part, _, op, _, key = event
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("NCCL_", "MSCCL_", "LD_PRELOAD", "OMPI_"))
        }
        env.update(
            PATH=f"{MPI}/bin:/usr/bin:/bin",
            LD_LIBRARY_PATH=f"{LIB.parent}:{MPI}/lib:{CUDA}/lib64",
            NCCL_ALGO="RING" if key == "NCCL" else "MSCCL,RING",
            NIC_SAMPLE=str(int(part in ("measure", "smoke"))),
            NCCL_IB_HCA=HCA,
            NCCL_IB_GID_INDEX="3",
            NCCL_SOCKET_IFNAME="bond0",
            NCCL_BUFFSIZE="16777216",
            NCCL_PROTO="Simple",
            NCCL_IB_DISABLE="0",
        )
        exports = [
            "LD_LIBRARY_PATH",
            "NIC_SAMPLE",
            "NCCL_ALGO",
            "NCCL_IB_HCA",
            "NCCL_IB_GID_INDEX",
            "NCCL_SOCKET_IFNAME",
            "NCCL_BUFFSIZE",
            "NCCL_PROTO",
            "NCCL_IB_DISABLE",
        ]
        if key != "NCCL":
            env["MSCCL_XML_FILES"] = str(self.payload / f"{op}-{key}.xml")
            exports.append("MSCCL_XML_FILES")
        cmd = [
            str(MPI / "bin/mpirun"),
            "--prefix",
            str(MPI),
            "--allow-run-as-root",
            "--timeout",
            "300",
            "--host",
            ",".join(h + ":8" for h in self.hosts),
            "-np",
            str(self.n * 8),
            "--map-by",
            "ppr:8:node",
            "--rank-by",
            "slot",
            "--bind-to",
            "none",
            "--wdir",
            str(self.payload),
        ]
        options = dict(
            plm_rsh_agent="ssh",
            plm_rsh_no_tree_spawn="1",
            plm_rsh_args=" ".join(["-p", PORT, *SSH]),
            orte_tmpdir_base=str(self.root / "tmp"),
            pml="ob1",
            btl="tcp,self,vader",
            osc="^ucx",
            btl_tcp_if_include="bond0",
            oob_tcp_if_include="bond0",
        )
        for name, value in options.items():
            cmd.extend(["--mca", name, value])
        for name in exports:
            cmd.extend(["-x", name + "=" + env[name] if name == "NCCL_ALGO" else name])
        cmd.extend(
            [PY, "-B", "-E", "-s", str(self.payload / "rank.py"), str(self.n), op, key, run, sha(self.mfile)]
        )
        return cmd, env, {k: env[k] for k in exports}

    def trial(self, event):
        phase, i, op, method, key = event
        code = event_id(event)
        root = self.root / "runs" / code
        accepted = root / "accepted.json"
        if accepted.exists():
            return self.cached(event)
        run = code + "-" + uuid.uuid4().hex[:8]
        dest = root / run
        dest.mkdir(parents=True)
        print("Running", run, flush=True)
        m = self.manifest()
        entry = m["ops"][op][key]
        before = self.probes()
        write(dest / "before.json", before)
        require(all(r["lib_sha"] == m["lib_sha"] for r in before.values()), "library changed")
        cmd, env, exported = self.launch(event, run)
        write(dest / "launch.json", dict(argv=cmd, export=exported))
        with (dest / "stdout.txt").open("x") as out, (dest / "stderr.txt").open("x") as err:
            proc = sp.run(cmd, env=env, stdout=out, stderr=err)
        require(proc.returncode == 0, f"mpirun exit {proc.returncode} | see {dest} and per-host debug/{run}")
        after = self.probes()
        write(dest / "after.json", after)
        require(all(before[h]["errors"] == after[h]["errors"] for h in before), "RDMA error counter changed")
        stats = analyze(dest, self.n, op, phase in ("measure", "smoke"), entry["payload"])
        record = dict(
            phase=phase,
            repeat=i,
            op=op,
            method=method,
            key=key,
            run=run,
            manifest=sha(self.mfile),
            raw_sha256=sha(dest / "stdout.txt"),
            xml_sha256=entry.get("sha256", ""),
            **stats,
        )
        write(accepted, record)
        print("Accepted", code, round(record["algbw_GBps"], 3), "GB/s", flush=True)
        return record

    def cached(self, event):
        root = self.root / "runs" / event_id(event)
        data = read(root / "accepted.json")
        phase, i, op, method, key = event
        require(
            (data["phase"], data["repeat"], data["op"], data["method"], data["key"]) == event
            and re.fullmatch(re.escape(event_id(event)) + r"-[0-9a-f]{8}", data["run"]),
            "cached event mismatch",
        )
        entry = read(self.mfile)["ops"][op][key]
        require(
            data["manifest"] == sha(self.mfile)
            and data["raw_sha256"] == sha(root / data["run"] / "stdout.txt")
            and data["xml_sha256"] == entry.get("sha256", ""),
            "cached input mismatch",
        )
        if phase == "tune":
            stats = analyze(root / data["run"], self.n, op, False, entry["payload"])
            require(
                all(data[k] == v for k, v in stats.items()),
                "tuning replay mismatch",
            )
        return data

    def tune(self, execute):
        ops = self.manifest()["ops"]
        records = [(self.trial if execute else self.cached)(evt) for evt in event_plan(ops)]
        winners, scores = select(ops, records)
        lock = dict(
            manifest=sha(self.mfile),
            selected=winners,
            scores=scores,
            evidence=[r["raw_sha256"] for r in records],
        )
        path = self.root / "selection.json"
        if path.exists():
            require(read(path) == lock, "selection changed")
        else:
            require(execute, "first complete tune")
            table(self.root / "tuning.csv", scores)
            write(path, lock)
        for op, key in winners.items():
            print("Selected", op, self.payload / ops[op][key]["file"], ops[op][key]["sha256"])
        return winners

    def run(self, mode):
        ops = self.manifest()["ops"]
        if mode in ("all", "measure", "report"):
            # Fail early when the controller's plotting environment is incomplete.
            import importlib

            for name in ["matplotlib", "numpy"]:
                importlib.import_module(name)
        if mode == "smoke":
            for op in OPS:
                for method in METHODS + ([F2] if F2 in ops[op] else []):
                    if method == "VeriCCL":
                        keys = sorted(k for k in ops[op] if k not in METHODS + [F2])
                        preferred = catalog(self.n, op)["model_first"]
                        key = preferred if preferred in keys else keys[0]
                    else:
                        key = method
                    self.trial(("smoke", 1, op, method, key))
            return
        if mode == "all":
            self.run("smoke")
        winners = self.tune(mode in ("tune", "all"))
        if mode == "tune":
            return
        records = []
        for event in event_plan(ops, winners):
            data = (self.cached if mode == "report" else self.trial)(event)
            if mode == "report":
                d = self.root / "runs" / event_id(event) / data["run"]
                payload = ops[data["op"]][data["key"]]["payload"]
                new = analyze(d, self.n, data["op"], data["phase"] == "measure", payload)
                require(all(data[k] == v for k, v in new.items()), "replay mismatch")
            records.append(data)
        from report import publish

        publish(self.root, self.n, records)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nodes", choices=["2", "4", "verify"])
    p.add_argument(
        "action", nargs="?", choices=["plan", "check", "stage", "smoke", "tune", "measure", "report", "all"]
    )
    p.add_argument("--config", type=Path, default=SRC / "inputs.json")
    a = p.parse_args()
    if a.nodes == "verify":
        validate()
        return
    n = int(a.nodes)
    if a.action == "plan":
        ops = plan_ops(n, read(a.config))
        print(HOSTS[n], len(list(event_plan(ops))), "selection runs")
        for op, group in ops.items():
            for key, entry in group.items():
                print(op, key, entry.get("src", "RING"), entry.get("sha256", ""))
        return
    if not a.action:
        p.error("missing action")
    c = Controller(n, os.environ.get("NIC_JOB", ""))
    if a.action == "check":
        c.check()
    elif a.action == "stage":
        c.stage(a.config)
    else:
        c.run(a.action)


if __name__ == "__main__":
    main()
