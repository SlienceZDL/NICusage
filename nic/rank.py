"""Private per-rank wrapper. No SSH or file transfers here."""

import os
import re
import socket
import subprocess as sp
import sys
from pathlib import Path

from protocol import BIN, CUDA, HCA, HOSTS, LIB, MPI, read, require, sha


def main(nodes, op, key, run, manifest_hash):
    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    local = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    root = Path(__file__).resolve().parent
    host = HOSTS[nodes][rank // 8]
    require(
        local == rank % 8
        and int(os.environ["OMPI_COMM_WORLD_LOCAL_SIZE"]) == 8
        and int(os.environ["OMPI_COMM_WORLD_SIZE"]) == nodes * 8,
        "wrong MPI placement",
    )
    require(
        (root.parents[1] / "permit").read_text().strip() == host + " " + os.readlink("/proc/self/ns/mnt"),
        "wrong target container",
    )
    require(sha(root / "manifest.json") == manifest_hash, "deployment mismatch")
    manifest = read(root / "manifest.json")
    for filename in ("rank.py", "protocol.py"):
        require(sha(root / filename) == manifest["scripts"][filename], "worker script mismatch")
    require(manifest["hosts"] == HOSTS[nodes], "host order")
    require(socket.gethostname() == manifest["original_hosts"][host], "rank host")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "0,1,2,3,4,5,6,7"), "CUDA mask")
    entry = manifest["ops"][op][key]
    buff = int(os.environ["NCCL_BUFFSIZE"])
    require(buff in entry["buffers"] and run.rsplit("-", 2)[-2] == f"b{buff}", "buffer mismatch")
    exe = root / BIN[op]
    require(sha(exe) == manifest["binaries"][op], "binary changed")
    logdir = root.parent / "debug" / run
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f"{rank}.log"
    require(not log.exists(), "refusing to overwrite a log")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NCCL_", "MSCCL_", "LD_PRELOAD", "CUDA_CACHE_"))
    }
    env.update(
        NCCL_ALGO="RING" if key == "NCCL" else "MSCCL,RING",
        NCCL_SOCKET_IFNAME="bond0",
        NCCL_PROTO="Simple",
        NCCL_BUFFSIZE=str(buff),
        NCCL_IB_HCA=HCA,
        NCCL_IB_GID_INDEX="3",
        NCCL_IB_DISABLE="0",
        NCCL_DEBUG="INFO",
        NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH,TUNING,ENV",
        NCCL_DEBUG_FILE=str(log),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_CACHE_PATH=str(root.parent / "cache"),
        TMPDIR=str(root.parent / "tmp"),
        NIC_LIBRARY=str(LIB),
        LD_LIBRARY_PATH=f"{LIB.parent}:{MPI}/lib:{CUDA}/lib64",
        LD_PRELOAD=str(LIB),
    )
    if key != "NCCL":
        xml = root / entry["file"]
        require(sha(xml) == entry["sha256"], "wrong XML")
        env["MSCCL_XML_FILES"] = str(xml)
        env["NIC_XML_CHANNELS"] = str(entry["channels"])
        env["NIC_XML_CHUNKS"] = str(entry["chunks"])
    if local == 0:
        require(sha(LIB) == manifest["lib_sha"], "MSCCL changed")
        links = sp.check_output(["ldd", str(exe)], env=env, text=True)
        require(
            "not found" not in links
            and str(LIB) in links
            and str(MPI / "lib/libmpi.") in links
            and str(CUDA / "lib64/libcudart.so.12") in links,
            "runtime library mismatch\n" + links,
        )
    cmd = [
        str(exe),
        "-g",
        "1",
        "-d",
        "float",
        "-b",
        "2G",
        "-e",
        "2G",
        "-f",
        "2",
        "-w",
        "10",
        "-n",
        "1",
        "-c",
        "1",
        "-T",
        "120",
    ]
    if op == "ar":
        cmd.extend(["-o", "sum"])
    sp.run(cmd, env=env, check=True)
    info = log.read_text(errors="replace")
    require("Using network IB" in info and "via NET/Socket" not in info, "network fallback")
    found = set(re.findall(r"\[\d+\](mlx5_bond_\d+):1/RoCE", info))
    require(found == {f"mlx5_bond_{i}" for i in range(1, 5)}, "NET/IB active HCA set")
    if key != "NCCL":
        require("MSCCL: Parsing algorithm " + str(xml) in info, "no parser log")
    print("@@N", rank, host, info.count("via NET/IB/"), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(int(sys.argv[1]), *sys.argv[2:])
