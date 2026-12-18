"""Convert a single-chunk, switch-free TE-CCL A100 4x8 AG schedule with msccl-tools."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from msccl.language import Buffer, Check, MSCCLProgram, ThreadblockPolicy, chunk
from msccl.language.collectives import AllGather, AllReduce
from msccl.language.ir import Program
from msccl.language.passes import check_dependency_cycles, check_threadblock_ordering
from msccl.language.tb_assignment import manual_assign_tbs
from msccl.topologies import fully_connected

RANKS = 32


def parse(pattern, text):
    match = re.fullmatch(pattern, text)
    if not match:
        raise ValueError(f"Unexpected TE-CCL record {text!r}")
    return tuple(map(int, match.groups()))


def transfers(schedule):
    """Deduplicate shared hops and check them against TE-CCL's independent flow list."""
    edges, seen = set(), set()
    for demand, path in schedule["8-Chunk paths"].items():
        dst, owner, deadline = parse(r"Demand at (\d+) for chunk 0 from (\d+) met by epoch (\d+)", demand)
        if (owner, dst) in seen:
            raise ValueError(f"Duplicate demand {demand}")
        seen.add((owner, dst))
        rank, last = owner, -1
        for hop in path:
            src, peer, epoch = parse(r"(\d+)->(\d+) in epoch (\d+)", hop)
            if rank != src or not (0 <= peer < RANKS) or src == peer or not (last < epoch <= deadline):
                raise ValueError(f"Invalid path {demand} / {hop}")
            edges.add((epoch, owner, src, peer))
            rank, last = peer, epoch
        if rank != dst:
            raise ValueError(f"Wrong destination {demand}")
    pairs = {(i, j) for i in range(RANKS) for j in range(RANKS) if i != j}
    if seen != pairs or len(edges) != len(pairs) or {(i, j) for _, i, _, j in edges} != pairs:
        raise ValueError("Expected a spanning tree per owner with exactly one delivery per peer")
    flows = []
    for flow in schedule["7-Flows"]:
        owner, src, peer, epoch = parse(r"Chunk 0 from (\d+) traveled over (\d+)->(\d+) in epoch (\d+)", flow)
        flows.append((epoch, owner, src, peer))
    if sorted(flows) != sorted(edges):
        raise ValueError("TE-CCL flow/path mismatch")
    return sorted(edges)


class ScheduleProgram(MSCCLProgram):
    """Preserve TE-CCL order on both ends of each FIFO before inferring dependencies."""

    def lower(self):
        dag = self.instr_dag
        dag.convert_set_list()
        dag._complete_metadata()
        manual_assign_tbs(dag)
        # The default priority sort can order two transfers differently at
        # their endpoints when reductions and copies share a channel.
        for rank in dag.tbs:
            for tb in rank.values():
                tb.ops.sort(key=lambda op: self.order[op.src.rank, op.dst.rank, op.src.index])
                for i, op in enumerate(tb.ops):
                    op.step = i
        dag.lower_pt1(self.instances)
        gpus = dag.lower_pt2(self.instances, self.interleaved_replication)
        check_dependency_cycles(dag.tbs)
        check_threadblock_ordering(dag)
        return Program(self.name, self.collective.name, self.collective.inplace, self.protocol, gpus)


def check_streams(root, order, instances):
    """Check the serialized per-channel send and receive order against the route."""
    want_send, want_recv = defaultdict(list), defaultdict(list)
    for src, dst, owner, kind in order:
        for ch in range(instances):
            offset = owner * instances + ch
            want_send[src, dst, ch].append(offset)
            want_recv[src, dst, ch].append((kind, offset))
    send, recv = defaultdict(list), defaultdict(list)
    for gpu in root:
        rank = int(gpu.attrib["id"])
        for tb in gpu:
            ch = int(tb.attrib["chan"])
            for step in tb:
                kind = step.attrib["type"]
                if kind == "nop":
                    continue
                if step.attrib["cnt"] != "1":
                    raise ValueError("Unexpected grouped transfer")
                if kind == "s":
                    send[rank, int(tb.attrib["send"]), ch].append(int(step.attrib["srcoff"]))
                else:
                    recv[int(tb.attrib["recv"]), rank, ch].append((kind, int(step.attrib["dstoff"])))
    if send != want_send or recv != want_recv:
        raise ValueError("Exported XML streams do not match the TE-CCL routes")


def convert(steps, op, instances):
    name = f"teccl-{op}-4x8-i{instances}"
    ag = op == "ag"
    collective = AllGather(RANKS, 1, True) if ag else AllReduce(RANKS, RANKS, True)
    buf = Buffer.output if ag else Buffer.input
    program = ScheduleProgram(
        name, fully_connected(RANKS), collective, instances, protocol="Simple",
        threadblock_policy=ThreadblockPolicy.manual, interleaved_replication=True,
        instr_fusion=False, check_xml=True,
    )
    order = [(p, c, owner, "r") for _, owner, p, c in steps]
    if not ag:
        order = [(c, p, owner, "rrc") for p, c, owner, _ in reversed(order)] + order
    program.order = {key[:3]: i for i, key in enumerate(order)}
    if len(program.order) != len(order):
        raise ValueError("Ambiguous peer and chunk order")
    with program:
        # One send TB per destination and one receive TB per source. Each
        # instance gets its own channel through msccl-tools replication.
        for src, dst, owner, kind in order:
            sender = chunk(src, buf, owner)
            if kind == "rrc":
                chunk(dst, buf, owner).reduce(sender, sendtb=dst, recvtb=RANKS + src, ch=0)
            else:
                sender.copy(dst, buf, owner, sendtb=dst, recvtb=RANKS + src, ch=0)
        if not Check():
            raise ValueError(f"Collective check failed for {name}")
        root = ET.fromstring(program.generate_xml())
    if int(root.get("nchannels")) != instances or int(root.get("nchunksperloop")) != RANKS * instances:
        raise ValueError(f"Replication mismatch for {name}")
    check_streams(root, order, instances)
    # v0.7.4 defaults to a smaller upper bound, below this experiment's 2 GiB.
    root.set("minBytes", "0")
    root.set("maxBytes", str(1 << 32))
    return name + ".xml", ET.tostring(root, encoding="unicode") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    steps = transfers(json.loads(args.schedule.read_text()))
    print(f"{len(steps)} AG transfers verified against paths and flows")
    args.output.mkdir(parents=True, exist_ok=True)
    for op in ("ag", "ar"):
        for instances in (2, 4):
            name, xml = convert(steps, op, instances)
            with (args.output / name).open("x") as stream:
                stream.write(xml)
            print(f"{name} Check + streams OK, {instances} channels")


if __name__ == "__main__":
    main()
