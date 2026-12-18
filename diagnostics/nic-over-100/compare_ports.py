"""Optional passive, long-window cross-check on one authorized experiment host."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def members(bond, rdma):
    net = Path("/sys/class/net")
    dev = net / bond
    names = sorted((dev / "bonding/slaves").read_text().split())
    check(len(set(names)) == len(names) == 2, "expected two distinct members")
    check(all(re.fullmatch(r"[A-Za-z0-9_][\w.:-]*", x) for x in names), "unexpected member name")
    check("802.3ad" in (dev / "bonding/mode").read_text(), "not 802.3ad")
    check("layer3+4" in (dev / "bonding/xmit_hash_policy").read_text(), "hash policy differs")
    check(re.search(r"Number of ports:\s*2\b", (Path("/proc/net/bonding") / bond).read_text()),
          "active aggregator size differs")
    check((rdma / "gid_attrs/ndevs/3").read_text().strip() == bond, "GID 3 mapping differs")
    check((rdma / "gid_attrs/types/3").read_text().strip().lower() == "roce v2", "GID type differs")
    check((rdma / "state").read_text().startswith("4:") and
          (rdma / "link_layer").read_text().strip() == "Ethernet", "RDMA state differs")
    for name in [bond] + names:
        link = net / name
        check(int((link / "carrier").read_text()) == 1, "carrier down")
        check(int((link / "speed").read_text()) == (200000 if name == bond else 100000),
              "unexpected speed in Mb/s")
    return names


def physical(name):
    output = subprocess.run(["ethtool", "-S", name], capture_output=True, text=True, timeout=5,
                            check=True).stdout
    matches = re.findall(r"(?m)^[ \t]*tx_bytes_phy:[ \t]*(\d+)[ \t]*$", output)
    check(len(matches) == 1, "expected exactly one tx_bytes_phy per physical member")
    return int(matches[0])


def snapshot(rdma, names):
    values = []
    for name in [None] + names:
        start = time.monotonic_ns()
        value = (4 * int((rdma / "counters/port_xmit_data").read_text())
                 if name is None else physical(name))
        end = time.monotonic_ns()
        check(value >= 0, "invalid counter")
        values.append((start, end, value))
    return values


def compare(before, after):
    result = {}
    for key, a, b in zip(("rdma", "member_1", "member_2"), before, after):
        delta = b[2] - a[2]
        ns = ((b[0] + b[1]) - (a[0] + a[1])) / 2
        check(delta >= 0 and ns > 0 and b[0] > a[1], "counter reset or invalid timing")
        result[key] = dict(delta_B=delta, span_ms=ns / 1e6, Gbps=8 * delta / ns,
                           start_read_ms=(a[1] - a[0]) / 1e6, end_read_ms=(b[1] - b[0]) / 1e6)
    result["physical_sum_Gbps"] = result["member_1"]["Gbps"] + result["member_2"]["Gbps"]
    result["start_spread_ms"] = (before[-1][1] - before[0][0]) / 1e6
    result["end_spread_ms"] = (after[-1][1] - after[0][0]) / 1e6
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bond", type=int, choices=(1, 2, 3, 4), help="one compute bond index")
    parser.add_argument("--seconds", type=int, default=10, help="pause between snapshots (default 10 s)")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    bond = f"bond{args.bond}"
    rdma = Path(f"/sys/class/infiniband/mlx5_bond_{args.bond}/ports/1")
    try:
        names = members(bond, rdma)
        before = snapshot(rdma, names)
        time.sleep(args.seconds)
        after = snapshot(rdma, names)
        check(names == members(bond, rdma), "member list changed")
        print(json.dumps(dict(bond=bond, members=names, **compare(before, after)), indent=2))
    except (OSError, subprocess.SubprocessError, ValueError, OverflowError) as exc:
        parser.exit(2, f"Physical cross-check unavailable. {exc}\n")


if __name__ == "__main__":
    main()
