"""Runs from stdin, inside an explicitly marked container. No writes or config changes."""

import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess as sp
import sys
import time
from pathlib import Path


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(*args):
    return sp.check_output(args, text=True, timeout=20).strip()


def read(p):
    return Path(p).read_text().strip()


def addr(dev):
    links = json.loads(command("ip", "-j", "-4", "addr", "show", "dev", dev))
    return [a["local"] for l in links for a in l["addr_info"]]


def main(folder, host, kind):
    folder = Path(folder)
    check(os.geteuid() == 0 and folder.resolve() == folder and folder.parent == Path("/root"), "private root")
    check(
        not (folder / "permit").is_symlink()
        and read(folder / "permit") == host + " " + os.readlink("/proc/self/ns/mnt"),
        "unmarked container",
    )
    check(folder.stat().st_uid == 0 and folder.stat().st_mode & 0o077 == 0, "workspace must be private")
    addresses = addr("bond0")
    check(socket.gethostbyname(host) in addresses, "alias does not match bond0")
    free = shutil.disk_usage(folder).free
    check(free >= 2**30, "need >=1 GiB free in this work directory")
    mpi = "/usr/local/mpi/bin/mpirun"
    lib = Path("/mnt/agtest/msccl/build/lib/libnccl.so.2.12.12")
    cuda = Path("/usr/local/cuda-12.4")
    check("4.1.5" in command(mpi, "--version"), "Open MPI version")
    check(lib.is_file() and lib.stat().st_size > 0, "MSCCL library missing")
    check((lib.parent / "libnccl.so.2").samefile(lib), "libnccl SONAME link")
    check((cuda / "lib64/libcudart.so.12").is_file(), "missing CUDA 12.4 runtime")
    ret = dict(
        host=host,
        free=free,
        lib_bytes=lib.stat().st_size,
        lib_sha=hashlib.sha256(lib.read_bytes()).hexdigest(),
        addresses=addresses,
        hostname=socket.gethostname(),
        errors={},
    )
    if kind == "controller":
        check("release 12.4" in command(str(cuda / "bin/nvcc"), "--version"), "nvcc")
        check(all(shutil.which(s) for s in ("g++", "make", "scp", "ssh", "tar", "ldd")), "build tools")
        print(json.dumps(ret))
        return
    check(shutil.disk_usage("/dev/shm").free >= 512 * 2**20, "insufficient shared memory")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "0,1,2,3,4,5,6,7"), "GPU mask in shell")
    check(
        not command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"),
        "GPU compute job present",
    )
    rows = command(
        "nvidia-smi",
        "--query-gpu=name,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits",
    ).splitlines()
    check(len(rows) == 8, "8 GPUs required")
    buses = []
    for row in rows:
        model, bus, total, used, util, driver = [s.strip() for s in row.split(",")]
        check("A100" in model and "SXM" in model and int(total) >= 79000, "A100 SXM 80 GB required")
        check(int(used) < 1024 and int(util) < 5, "GPU memory or utilization is busy")
        buses.append(bus.lower().split(":")[-2])
    check(sorted(buses) == ["13", "19", "48", "4d", "89", "8e", "ad", "b3"], "GPU PCI bus mapping")
    matrix = command("nvidia-smi", "topo", "-m")
    check(
        len(re.findall(r"(?m)^GPU[0-7]\s.*", matrix)) >= 8 and matrix.count("NV12") >= 56,
        "GPU NVSwitch topology differs",
    )
    # Some driver builds include a NIC legend. Validate GPU adjacency when available.
    legend = dict(re.findall(r"(?m)^\s*(NIC\d+):\s+(mlx5_bond_\d+)\s*$", matrix))
    columns = next(line.split() for line in matrix.splitlines() if "GPU0" in line and "GPU1" in line)
    for line in matrix.splitlines():
        if not re.match(r"^GPU[0-7]\s", line):
            continue
        gpu = int(line[3])
        cells = dict(zip(columns, line.split()[1:]))
        if legend:
            check(
                any(
                    cells.get(col) == "PXB" and dev == f"mlx5_bond_{gpu // 2 + 1}"
                    for col, dev in legend.items()
                ),
                f"GPU {gpu} PXB adjacency differs",
            )
    ret.update(driver=driver, topology=matrix, devices=rows, nic_legend=legend)
    counters = []
    for i in range(1, 5):
        bond = f"bond{i}"
        net = Path("/sys/class/net") / bond
        ib = Path(f"/sys/class/infiniband/mlx5_bond_{i}/ports/1")
        check(read(net / "speed") == "200000" and read(net / "carrier") == "1", bond + " aggregate speed")
        check(
            "802.3ad" in read(net / "bonding/mode") and "layer3+4" in read(net / "bonding/xmit_hash_policy"),
            bond + " LACP mode or hash",
        )
        slaves = read(net / "bonding/slaves").split()
        check(
            len(slaves) == 2
            and all(
                read(net.parent / s / "carrier") == "1" and read(net.parent / s / "speed") == "100000"
                for s in slaves
            ),
            bond + " requires two live 100G members",
        )
        lacp = read("/proc/net/bonding/" + bond)
        check(re.search(r"Number of ports:\s*2\b", lacp), bond + " LACP aggregator")
        check(
            read(ib / "state").startswith("4:") and read(ib / "link_layer") == "Ethernet",
            bond + " RDMA state",
        )
        check(
            read(ib / "gid_attrs/ndevs/3") == bond and read(ib / "gid_attrs/types/3").lower() == "roce v2",
            bond + " GID 3 type or netdev",
        )
        mapped = ipaddress.IPv6Address(read(ib / "gids/3")).ipv4_mapped
        check(mapped and str(mapped) in addr(bond), bond + " GID 3 IPv4 mismatch")
        for d in ["xmit", "rcv"]:
            counters.append(ib / "counters" / f"port_{d}_data")
        for key in ("port_rcv_errors", "port_xmit_discards", "link_downed", "link_error_recovery"):
            p = ib / "counters" / key
            if p.is_file():
                ret["errors"][bond + "/" + key] = int(read(p))

    def snapshot():
        return [(int(read(p)), time.monotonic_ns()) for p in counters]

    first = snapshot()
    time.sleep(0.25)
    last = snapshot()
    ret["idle_Gbps"] = [(b - a) * 32 / (v - u) for (a, u), (b, v) in zip(first, last)]
    check(all(0 <= x < 0.01 for x in ret["idle_Gbps"]), "background RDMA or counter rollback")
    print(json.dumps(ret))


if __name__ == "__main__":
    main(*sys.argv[1:])
