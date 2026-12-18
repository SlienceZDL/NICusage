"""Case definitions and checks shared by deployment, collection and reanalysis."""

import collections
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

S = 2**31
MIB = 1 << 20
CHANNELS = (1, 2, 4, 8)
BUFFER_GRID = tuple(m * MIB for m in (4, 8, 16, 32, 64))
OPS = {"ag": "allgather", "ar": "allreduce"}
METHODS = ["NCCL", "TE-CCL", "SyCCL", "VeriCCL"]
F2 = "VeriCCL-F2"
F2_XML = "xml/vericcl-ar-2x8-23.xml"
HOSTS = {2: ["gpu1", "gpu2"], 4: ["gpu3", "gpu2", "gpu1", "gpu0"]}
MPI = Path("/usr/local/mpi")
CUDA = Path("/usr/local/cuda-12.4")
LIB = Path("/mnt/agtest/msccl/build/lib/libnccl.so.2.12.12")
IB = Path("/sys/class/infiniband")
NET = Path("/sys/class/net")
HCA = "=" + ",".join("mlx5_bond_%d:1" % i for i in range(1, 5))
BIN = {"ag": "all_gather_perf", "ar": "all_reduce_perf"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def xml_info(path, nodes, op):
    """Preflight legacy MSCCL steps. Numerical correctness is tested again for each run."""
    n = nodes * 8
    raw = Path(path).read_bytes()
    require(0 < len(raw) < 128 * 2**20 and b"<!" not in raw.replace(b"<!--", b""), "XML declaration or size")
    x = ET.fromstring(raw)

    def ok(test, issue):
        require(test, f"{path} | {issue}")

    ok(x.tag == "algo" and x.get("coll") == OPS[op] and int(x.get("ngpus")) == n, "collective / ranks")
    ok(x.get("inplace") == "1" and x.get("proto") == "Simple", "need in-place Simple")
    lo, hi = int(x.get("minBytes", 0)), int(x.get("maxBytes", 1 << 27))
    ok(0 <= lo <= S < hi <= 2**63 - 1, "need minBytes <= 2147483648 < maxBytes")
    c, k = int(x.get("nchannels")), int(x.get("nchunksperloop"))
    ok(
        c in CHANNELS and k > 0 and (S // 4) % k == 0 and (op != "ag" or k % n == 0),
        "need 1/2/4/8 channels and integral FP32 chunks",
    )
    ok(sorted(int(g.get("id")) for g in x.findall("gpu")) == list(range(n)), "rank list")
    threads = int(x.get("nthreads", 0))
    ok(threads >= 0 and threads % 32 == 0, "nthreads")
    for default in (256, 512):
        active = min(default, threads or default)
        ok(all((b // 2) % (active * 8) == 0 for b in BUFFER_GRID), "Simple alignment")
    out, inc = collections.defaultdict(list), collections.defaultdict(list)
    max_count = 1
    send = {"s", "rrcs", "rrs", "rcs"}
    recv = {"r", "rrc", "rrcs", "rrs", "rcs"}
    scratch = 0
    for g in x.findall("gpu"):
        r = int(g.get("id"))
        cap = {b: int(g.get(b + "_chunks")) for b in "ios"}
        ok(
            cap["i"] in (0, k // n if op == "ag" else k)
            and cap["o"] in (0, k)
            and cap["i"] + cap["o"] > 0
            and cap["s"] >= 0,
            "buffer shape",
        )
        scratch = max(scratch, hi * cap["s"] // k)
        blocks = g.findall("tb")
        ids = {int(t.get("id")): t for t in blocks}
        ok(0 < len(blocks) <= 216 and sorted(ids) == list(range(len(blocks))), "block IDs")
        lanes = collections.Counter()
        for t in blocks:
            tx, rx, ch = [int(t.get(i)) for i in ["send", "recv", "chan"]]
            ok(-1 <= tx < n and -1 <= rx < n and r not in (tx, rx) and 0 <= ch < c, "peer/channel")
            ok(len(t) <= 256, "more than 256 steps in a block")
            for j, a in enumerate(t):
                typ = a.get("type")
                count = int(a.get("cnt"))
                dep, step = int(a.get("depid")), int(a.get("deps"))
                ok(
                    a.tag == "step" and int(a.get("s")) == j and a.get("hasdep") in ("0", "1"),
                    "step numbering",
                )
                ok(dep == -1 or (dep in ids and dep <= 127 and 0 <= step < len(ids[dep])), "dependency")
                ok(typ in send | recv | {"nop", "cpy", "re", "ra"}, "unknown step " + str(typ))
                if typ == "nop":
                    continue
                ok(1 <= count < 72, "cnt")
                max_count = max(max_count, count)
                for field, used in [
                    ("src", {"s", "rrc", "rrs", "rrcs", "cpy", "re", "ra"}),
                    ("dst", {"r", "rrc", "rrcs", "rcs", "cpy", "re", "ra"}),
                ]:
                    b = a.get(field + "buf")
                    off = int(a.get(field + "off"))
                    ok(
                        b in cap and (typ not in used or 0 <= off <= min(32767, cap[b] - count)),
                        "buffer bounds",
                    )
                if typ in send:
                    ok(tx >= 0, "missing send peer")
                    out[r, tx, ch].append(count)
                if typ in recv:
                    ok(rx >= 0, "missing recv peer")
                    inc[rx, r, ch].append(count)
            for peer, d in [(tx, "tx"), (rx, "rx")]:
                if peer >= 0:
                    lanes[ch, d] += 1
        ok(max(lanes.values(), default=0) <= 32, "too many peers per channel")
    ok(out == inc, "send/receive count sequence by rank pair and channel")
    cross = sum(sum(counts) for (r, t, ch), counts in out.items() if r // 8 != t // 8)
    ok(cross > 0 and scratch <= 8 * 2**30, "no inter-host traffic or excessive scratch allocation")
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        channels=c,
        chunks=k,
        max_count=max_count,
        min_bytes=lo,
        max_bytes=hi,
        payload=cross * (S // k),
        scratch_bytes=scratch,
    )


def labels(nodes):
    return [f"g{h[3:]}:b{b}" for h in HOSTS[nodes] for b in range(1, 5)]
