"""Independent in-place audit for the cnt=1 instruction subset in the delivered files."""

from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from xml.etree import ElementTree as ET

from buffers import schedule
from protocol import S, require


def audit(path, entry, op):
    """Replay one arbitrary component per logical chunk, including scratch and aliasing."""
    x = ET.parse(path).getroot()
    n, k, channels = len(x), entry["chunks"], entry["channels"]
    blocks = max(len(g) for g in x)
    deps = defaultdict(set)
    ops = {}
    out, inc = defaultdict(list), defaultdict(list)
    tx, rx = Counter(), Counter()
    for g in x:
        r = int(g.get("id"))
        for t in g:
            bid, ch = int(t.get("id")), int(t.get("chan"))
            src, dst = int(t.get("recv")), int(t.get("send"))
            for j, s in enumerate(t):
                u = r, bid, j
                kind = s.get("type")
                require(
                    kind in {"nop", "cpy", "s", "r", "rrc"} and s.get("cnt") == "1", "unsupported audit step"
                )
                ops[u] = s
                deps[u] = set()
                if j:
                    deps[u].add((r, bid, j - 1))
                if s.get("depid") != "-1":
                    deps[u].add((r, int(s.get("depid")), int(s.get("deps"))))
                if kind == "nop":
                    require(
                        j + 1 < len(t) and s.get("depid") != "-1" and s.get("hasdep") == "0", "dangling nop"
                    )
                if kind == "s":
                    out[r, dst, ch].append(u)
                    if r // 8 != dst // 8:
                        tx[r, ch] += 1
                elif kind in ("r", "rrc"):
                    inc[src, r, ch].append(u)
                    if src // 8 != r // 8:
                        rx[r, ch] += 1
    for u, s in ops.items():
        if s.get("depid") != "-1":
            producer = (u[0], int(s.get("depid")), int(s.get("deps")))
            require(ops[producer].get("hasdep") == "1", f"missing completion flag {producer}")

    require(out.keys() == inc.keys(), "missing streams")
    recv_from = {}
    for edge, sends in out.items():
        receives = inc[edge]
        require(len(sends) == len(receives), "unequal FIFO lengths")
        for seq in (sends, receives):
            require(len({u[1] for u in seq}) == 1, "ambiguous stream ownership")
        for send, recv in zip(sends, receives):
            deps[recv].add(send)
            recv_from[recv] = send
    # Check data ordering without assuming any ordering from flow control.
    order = list(TopologicalSorter(deps).static_order())
    ix = {u: i for i, u in enumerate(order)}
    ancestors = {}
    mem, sent, writers = {}, {}, {}
    readers = defaultdict(set)
    for r in range(n):
        start, end = (r * (k // n), (r + 1) * (k // n)) if op == "ag" else (0, k)
        for j in range(start, end):
            mem[r, False, j] = (j, 1 << r)

    for u in order:
        s = ops[u]
        r, kind = u[0], s.get("type")
        before = 0
        for v in deps[u]:
            before |= ancestors[v] | (1 << ix[v])
        ancestors[u] = before

        def address(side):
            buf = s.get(side + "buf")
            idx = int(s.get(side + "off"))
            if buf == "i" and op == "ag":
                idx += r * (k // n)
            return r, buf == "s", idx

        def ordered(v):
            require(before & (1 << ix[v]), f"unordered accesses {v} {u}")

        if kind == "nop":
            continue
        if kind in ("s", "rrc", "cpy"):
            a = address("src")
            if a in writers:
                ordered(writers[a])
            require(a in mem, f"uninitialized read {a}")
            readers[a].add(u)
            value = mem[a]
        if kind == "s":
            sent[u] = value
            continue
        if kind in ("r", "rrc"):
            incoming = sent[recv_from[u]]
            if kind == "rrc":
                require(
                    op == "ar" and value[0] == incoming[0] and not (value[1] & incoming[1]), "wrong reduction"
                )
                value = (value[0], value[1] | incoming[1])
            else:
                value = incoming
        a = address("dst")
        if a in writers:
            ordered(writers[a])
        for v in readers.pop(a, ()):
            if v != u:
                ordered(v)
        writers[a], mem[a] = u, value
    for j in range(k):
        expected = 1 << (j // (k // n)) if op == "ag" else (1 << n) - 1
        for r in range(n):
            require(mem.get((r, False, j)) == (j, expected), f"wrong output {r},{j}")

    # Check finite FIFO space as well. Across rounds the same edges only point forward.
    for edge, sends in out.items():
        for recv, send in zip(inc[edge], sends[2:]):
            deps[send].add(recv)
    require(len(list(TopologicalSorter(deps).static_order())) == len(ops), "bounded FIFO cycle")
    q = S // k
    for b in entry["buffers"]:
        p = schedule(entry, b)
        step, loops, tail = b // 2, p["rounds_per_chunk"], p["last_round_bytes"]
        require((S + step * k - 1) // (step * k) == loops, "host/device loop disagreement")
        cursor = 0
        for i in range(loops):
            offset = i * step
            length = min(q - offset, step)
            require(offset == cursor and length > 0 and length % 4 == 0, "gap or overlap")
            cursor += length
        require(
            cursor == q and length == tail and cursor * sum(tx.values()) == entry["payload"], "byte coverage"
        )
    active = {(r, c) for r in range(n) for c in range(channels)}
    require(set(tx) == active and set(rx) == active, "inactive inter-host channel")
    totals = [sum(tx[r, c] for r in range(n)) * q for c in range(channels)]
    require(len(set(totals)) == 1, f"unequal cross-node channel totals {totals}")
    return dict(
        max_blocks=blocks,
        cross_bytes_per_channel=totals[0],
        max_dependency=max(int(s.get("depid")) for s in ops.values()),
    )
