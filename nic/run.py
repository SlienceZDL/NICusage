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
from buffers import configure, describe, schedule
from protocol import (
    BIN,
    CUDA,
    F2,
    F2_XML,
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
            require(
                len(cases) == {"ag": 14, "ar": 22}[op]
                and {v["channels"] for v in cases.values()} == {1, 2, 4, 8},
                "incomplete candidates",
            )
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
                configure(got)
                require(got["sha256"] not in seen, "duplicate candidate")
                seen.add(got["sha256"])
            first = min(cases, key=lambda k: (cases[k]["predicted_us"], k))
            require(first == index["model_first"], "index order")
            print(f"{n}x8 {op} | {len(cases)} XML | model {first}", cases[first]["xml"])
    xml_info(SRC / F2_XML, 2, "ar")


def plan_ops(nodes, config):
    result = {}
    policy = config.get("buffer_policy", "auto")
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
            filename = path.name if expected or path == SRC / F2_XML else f"{op}-{key}.xml"
            entries[key] = dict(file=filename, src=str(path), **info)

        for alg in METHODS[1:3]:
            add(alg, raw[alg])
        index = catalog(nodes, op)
        chosen = raw["VeriCCL"]
        aliases = {
            alias: k
            for k, item in index["candidates"].items()
            for p in [Path(item["xml"])]
            for alias in (p.name, p.stem, str(p), str(SRC / p))
        }
        chosen = aliases.get(chosen, chosen)
        if chosen in ("auto", "4+8"):
            keys = sorted(
                k for k, v in index["candidates"].items() if chosen == "auto" or v["channels"] in (4, 8)
            )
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
            if path in ("historical", F2_XML, Path(F2_XML).name, str(SRC / F2_XML)):
                require(nodes == 2, "historical F2 requires 16 ranks")
                path = SRC / F2_XML
            add(F2, path)
        result[op] = {k: configure(v, policy) for k, v in entries.items()}
    return result


def algorithm(key):
    return key if key in METHODS + [F2] else "VeriCCL"


def smoke_plan(ops, nodes):
    for op, group in ops.items():
        models = catalog(nodes, op)["candidates"]
        keys = [k for k in group if algorithm(k) == "VeriCCL"]
        preferred = []
        for c in (4, 8):
            pool = [k for k in keys if group[k]["channels"] == c]
            if pool:
                preferred.append(min(pool, key=lambda k: (models.get(k, {}).get("predicted_us", 0), k)))
        for key in [*METHODS[:3], *(preferred or keys[:1]), *([F2] if F2 in group else [])]:
            yield "smoke", 1, op, algorithm(key), key, group[key]["start_bytes"]


def event_plan(ops, winners=None):
    rng = random.Random(20261217)
    if winners is None:
        grid = [
            (op, algorithm(key), key, b)
            for op in sorted(ops)
            for key in sorted(ops[op])
            for b in ops[op][key]["buffers"]
        ]
        for i in range(1, TRIALS + 1):
            rng.shuffle(grid)
            for item in grid:
                yield "tune", i, *item
    else:
        grid = [
            (op, alg, r["key"], r["NCCL_BUFFSIZE"]) for op in OPS for alg, r in sorted(winners[op].items())
        ]
        for i in range(1, REPEATS + 2):
            rng.shuffle(grid)
            for item in grid:
                yield ("measure" if i <= REPEATS else "control"), i, *item


def event_id(event):
    phase, i, op, alg, key, buff = event
    return f"{phase}-{i}-{op}-{alg}-{key}-b{buff}"


def best(rows):
    return min(rows, key=lambda r: (-r["median"], r["NCCL_BUFFSIZE"], r["key"]))


def select(ops, records):
    grouped = collections.defaultdict(list)
    expected = set(event_plan(ops))
    for r in records:
        event = (r["phase"], r["repeat"], r["op"], r["method"], r["key"], r["NCCL_BUFFSIZE"])
        require(event in expected, f"unexpected or repeated tuning run {event}")
        expected.remove(event)
        grouped[r["op"], r["key"], r["NCCL_BUFFSIZE"]].append(r["algbw_GBps"])
    require(not expected, f"missing {len(expected)} tuning runs")
    scores = []
    for (op, key, buff), vals in sorted(grouped.items()):
        entry = ops[op][key]
        scores.append(
            dict(
                op=op,
                method=algorithm(key),
                key=key,
                file=entry.get("file", ""),
                **schedule(entry, buff),
                median=statistics.median(vals),
                minimum=min(vals),
                maximum=max(vals),
                sha256=entry.get("sha256", ""),
            )
        )
    winners = {}
    for op in OPS:
        winners[op] = {}
        for method in METHODS + ([F2] if F2 in ops[op] else []):
            winners[op][method] = best(r for r in scores if r["op"] == op and r["method"] == method)
    return winners, scores


def rankings(root, scores):
    table(root / "tuning.csv", scores)
    by_xml, by_channel = collections.defaultdict(list), collections.defaultdict(list)
    for row in scores:
        if row["method"] != "NCCL":
            by_xml[row["op"], row["key"]].append(row)
        if row["method"] == "VeriCCL":
            by_channel[row["op"], row["channels"]].append(row)
    table(root / "best-by-xml.csv", [best(g) for g in by_xml.values()])
    table(root / "best-by-channel.csv", [best(by_channel[k]) for k in sorted(by_channel)])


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
        table(
            self.root / "buffer-plan.csv",
            [
                dict(
                    op=op,
                    key=key,
                    file=entry.get("file", "RING"),
                    sha256=entry.get("sha256", ""),
                    start_bytes=entry["start_bytes"],
                    **schedule(entry, b),
                )
                for op, group in ops.items()
                for key, entry in group.items()
                for b in entry["buffers"]
            ],
        )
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

    def launch(self, event, run, entry):
        part, _, op, _, key, buff = event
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
            NCCL_BUFFSIZE=str(buff),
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
            env["MSCCL_XML_FILES"] = str(self.payload / entry["file"])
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
        phase, i, op, method, key, buff = event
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
        require(buff in entry["buffers"], "wrong buffer for XML")
        before = self.probes()
        write(dest / "before.json", before)
        require(all(r["lib_sha"] == m["lib_sha"] for r in before.values()), "library changed")
        cmd, env, exported = self.launch(event, run, entry)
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
            file=entry.get("file", ""),
            xml_sha256=entry.get("sha256", ""),
            **schedule(entry, buff),
            **stats,
        )
        write(accepted, record)
        print("Accepted", code, round(record["algbw_GBps"], 3), "GB/s", flush=True)
        return record

    def cached(self, event):
        root = self.root / "runs" / event_id(event)
        data = read(root / "accepted.json")
        phase, i, op, method, key, buff = event
        require(
            (data["phase"], data["repeat"], data["op"], data["method"], data["key"], data["NCCL_BUFFSIZE"])
            == event
            and re.fullmatch(re.escape(event_id(event)) + r"-[0-9a-f]{8}", data["run"]),
            "cached event mismatch",
        )
        entry = read(self.mfile)["ops"][op][key]
        require(
            data["manifest"] == sha(self.mfile)
            and data["raw_sha256"] == sha(root / data["run"] / "stdout.txt")
            and data["file"] == entry.get("file", "")
            and data["xml_sha256"] == entry.get("sha256", "")
            and buff in entry["buffers"]
            and all(data[k] == v for k, v in schedule(entry, buff).items()),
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
            write(path, lock)
        rankings(self.root, scores)
        for op, group in winners.items():
            for method, row in group.items():
                entry = ops[op][row["key"]]
                print(
                    "Selected",
                    op,
                    method,
                    self.payload / entry["file"] if "file" in entry else "RING",
                    f"NCCL_BUFFSIZE={row['NCCL_BUFFSIZE']}",
                    "rounds",
                    row["rounds_per_chunk"] or "-",
                    "median GB/s",
                    row["median"],
                    row["sha256"],
                )
        return winners

    def run(self, mode):
        ops = self.manifest()["ops"]
        if mode in ("all", "measure", "report"):
            # Fail early when the controller's plotting environment is incomplete.
            import importlib

            for name in ["matplotlib", "numpy"]:
                importlib.import_module(name)
        if mode == "smoke":
            for event in smoke_plan(ops, self.n):
                self.trial(event)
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
        smoke, trials = len(list(smoke_plan(ops, n))), len(list(event_plan(ops)))
        rows = sum(len(METHODS) + int(F2 in g) for g in ops.values())
        print(
            HOSTS[n],
            trials,
            "selection runs |",
            smoke,
            "smoke |",
            smoke + trials + rows * (REPEATS + 1),
            "total starts",
        )
        for op, group in ops.items():
            for key, entry in group.items():
                print(op, key, describe(entry), entry.get("src", "RING"), entry.get("sha256", ""))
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
