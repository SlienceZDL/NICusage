"""Offline only. Give this script a *private copy* of the compatible VeriCCL tree."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

S = 2**31
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def recipe(nodes, op, slices, channels):
    n = nodes * 8
    ranks = range(n)
    size = S // n if op == "ag" else S
    # Give every inter-node channel an integral number of tiles per GPU.
    stride = 8 if op == "ar" else 1
    if (
        op not in ("ag", "ar")
        or channels not in (1, 2, 4, 8)
        or slices < channels * stride
        or size % slices
        or slices % (channels * stride)
    ):
        raise ValueError("need integral chunks and at least one cross-node chunk per lane and GPU")
    topology = dict(
        name=f"{nodes}x8 A100 NVSwitch four 200G RoCE LAGs",
        ranks=n,
        nodes=[],
        directed_links=[],
        shared_resources=[],
        local_costs=[],
    )
    resources = topology["shared_resources"]
    for h in range(nodes):
        ids = list(range(h * 8, h * 8 + 8))
        topology["nodes"].append(dict(id=h, ranks=ids, gateways=ids))
        for direction in ["tx", "rx"]:
            for p in range(4):
                resources.append(
                    dict(id=f"n{h}b{p + 1}-{direction}", kind="nic", capacity_bytes_per_us=25000)
                )
            for r in ids:
                resources.append(
                    dict(id=f"nv{r}-{direction}", kind="switch_port", capacity_bytes_per_us=300000)
                )
    for r in ranks:
        topology["local_costs"].append(
            dict(
                rank=r,
                copy=dict(alpha_us=0.3, beta_us_per_byte=1 / 700000),
                reduce=dict(alpha_us=0.5, beta_us_per_byte=1 / 500000),
            )
        )
        for t in ranks:
            if r == t:
                continue
            local = r // 8 == t // 8
            if not local and r % 8 != t % 8:
                continue
            res = (
                [f"nv{r}-tx", f"nv{t}-rx"]
                if local
                else [f"n{r // 8}b{r % 8 // 2 + 1}-tx", f"n{t // 8}b{t % 8 // 2 + 1}-rx"]
            )
            topology["directed_links"].append(
                dict(
                    src=r,
                    dst=t,
                    resources=res,
                    max_channels=16,
                    alpha_us=2.0 if local else 6.0,
                    beta_us_per_byte=1 / (300000 if local else 25000),
                    physical_path=["gpu", "nvswitch", "gpu"]
                    if local
                    else ["gpu", "pcie", "roce", "pcie", "gpu"],
                )
            )
    atom = dict(
        synthesis_method="hierarchy",
        strategies=dict(shortest_paths=True, symmetric_sketch="rail"),
        replication=dict(enabled=False),
    )
    sketch = dict(
        collective=dict(
            operator={"ag": "allgather", "ar": "allreduce"}[op], datatype="float32", inplace=True
        ),
        hyperparameters=dict(total_size_bytes=size, slice_size_bytes=size // slices),
        solver=dict(
            backend="scip",
            cpu_budget=1,
            max_channels=channels,
            channel_candidates=[channels],
            max_parallel_models=1,
            max_threads_per_model=1,
            per_model_timeout_s=120,
            solver_seed=0,
        ),
        budgets=dict(
            cleanup_reserve_s=2,
            max_initial_synthesis_s=600,
            max_run_wall_s=1200,
            max_tuning_rounds=2,
            max_repair_per_round_s=180,
            max_repair_total_s=360,
            max_offline_validation_per_round_s=360,
            max_offline_validation_total_s=600,
        ),
        tolerances=dict(absolute=1e-5, relative=1e-5),
        calibration=dict(enabled=False),
        trace_and_measure=dict(enabled=False),
        symbolic=dict(enabled=True, max_hotspot_candidates=2),
        repair=dict(
            analysis_batch_size=1,
            candidate_batch_size=1,
            replay_selection=True,
            refinement_factors=[],
            hotspot=dict(max_hotspots=3, bucket_count=32),
            bottleneck=dict(max_plans=5, max_scope_operations=16),
        ),
    )
    runtime = dict(
        protocol="Simple",
        tb_layout="separate",
        device_memory_budget_bytes=72 * 2**30,
        scratch_bytes_per_rank=512 * 2**20,
        rank_map=[dict(rank=r, host=f"worker{r // 8}", device=r % 8) for r in ranks],
        environment=dict(NCCL_BUFFSIZE="16777216", NCCL_PROTO="Simple"),
        xml_size_range=dict(min_bytes=S, max_bytes=S + 1),
        output_homes="causal",
    )
    return dict(topology=topology, atom=atom, sketch=sketch, runtime=runtime)


def adapt(root, tree=False):
    """Specialize just the symmetric planner. Verification and lowering stay unchanged."""
    path = root / "vericcl/planner/symmetric.py"
    if path.resolve() != path or path.stat().st_nlink != 1:
        raise ValueError("Use an isolated, non-linked copy of the planner")
    if sha(path) != "4985802fa7fbd27fe23d179600a06862835ad114d192d6530438febb68b8cbb3":
        raise ValueError("Unexpected planner version or already adapted")
    s = path.read_text()
    old = "tuple(edge.get('resources', ()))"
    new = """tuple(edge.get('resources', ())) == (f'nv{base+a}-tx', f'nv{base+b}-rx') )
                if not cost[2]:
                    raise SemanticError('unexpected per-GPU switch ports')"""
    # Compare isomorphic switch endpoints, keeping their distinct resource IDs for replay.
    assert s.count(old + ")") == 1
    s = s.replace(old + ")", new)
    old = "    yield NetworkCandidate(inputs.rank_count, n, inputs.hyperparameters.slice_size_bytes, tuple(operations),"
    assert s.count(old) == 1
    s = s.replace(
        old,
        """    from dataclasses import replace
    width = inputs.request_config['sketch']['solver']['max_channels']
    stride = 8 if kind is CollectiveKind.ALL_REDUCE else 1
    def lane(op):
        tag = min(op.target_contributors)
        tile = (tag % n) // stride
        if width <= 4 or op.src_rank // size == op.dst_rank // size:
            return tile % min(4, width)
        if kind is CollectiveKind.ALL_GATHER:
            origin = (tag // n) // size
            hop = (op.src_rank // size - origin) % nodes
            return ((op.src_rank * (nodes - 1) + hop) * n + tile) % width
        tiles = n // size
        owner = op.src_rank % size
        rotation = tile // width - (tiles - 1) // width
        return (tile + rotation + owner * (tiles % width or 1)) % width
    operations = [replace(op, channel=lane(op)) for op in operations]
"""
        + old,
    )
    if tree:
        # Per slice, choose a rotating root. Binomial gather, then reverse dissemination.
        start = s.index("        # 2. recursive doubling")
        end = s.index("        # 3. intra-node broadcast", start)
        s = (
            s[:start]
            + """        root = (position // size) % nodes
        for d in range(dims):
            for base_node in range(0,nodes,2 << d):
                src = ((base_node+(1<<d)) ^ root)*size+owner
                dst = (base_node ^ root)*size+owner
                state[dst] = rrc('%sq%d.%d' % (prefix,d,base_node),src,dst,1+d,float(rdepth+1+d))
        for d in reversed(range(dims)):
            for base_node in range(0,nodes,2 << d):
                src = (base_node ^ root)*size+owner
                dst = ((base_node+(1<<d)) ^ root)*size+owner
                key = '%sv%d.%d' % (prefix,d,base_node)
                stage = 2*dims-d
                out.emit(key,'send',src,dst,target,target,frozenset([state[src][1]]),stage,float(rdepth+stage))
                state[dst] = (target,key)
"""
            + s[end:].replace(
                "1 + dims, float(rdepth + dims + step)", "1 + 2*dims, float(rdepth + 2*dims + step)"
            )
        )
    compile(s, str(path), "exec")
    path.write_text(s)
    for name in ["input", "output"]:
        (root / "examples/nic" / name).mkdir(parents=True, exist_ok=True)


def export_stem(nodes, op, slices, channels, digest):
    # Only identical regenerations inherit a published number, including single-case reruns.
    index = Path(__file__).resolve().parents[1] / "xml/index.json"
    if index.is_file():
        group = json.loads(index.read_text()).get(f"{nodes}x8-{op}", {})
        for item in group.get("candidates", {}).values():
            if item["sha256"] == digest:
                return Path(item["xml"]).stem
    return f"s{slices}-c{channels}"


def run(root, nodes, op, slices, channels):
    name = f"{nodes}x8-{op}-s{slices}-c{channels}"
    config = recipe(nodes, op, slices, channels)
    inp = root / "examples/nic/input" / name
    inp.mkdir()
    args = ["--project-root", str(root), "--case", "nic"]
    for key, val in config.items():
        file = inp / (key + ".json")
        file.write_text(json.dumps(val, indent=2) + "\n")
        args.extend(["--" + key, str(file)])
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        VERICCL_CORE="require",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def invoke(action, ident, extra=()):
        with (inp / (action + ".log")).open("x") as log:
            subprocess.run(
                [sys.executable, "-m", "vericcl", action, *args, "--run-id", ident, *extra],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1300,
            )
        return root / "examples/nic/output" / ident

    read = lambda p: json.loads(p.read_text())
    output = invoke("solve", name)
    a = read(output / "best/accepted.json")
    candidate = a["candidate"]
    xml = output / candidate["xml"]
    checks = candidate["checks"]["semantic"]["evidence"]["symbolic_bdd"]
    summary = read(output / "run-summary.json")
    assert summary["contract_met"] and sha(xml) == a["xml_sha256"]
    assert len(checks) >= 9 and set(checks.values()) == {"valid"}
    v = invoke(
        "verify",
        name + "-check",
        [
            "--xml",
            str(xml),
            "--sidecar",
            str(output / candidate["sidecar"]),
            "--model",
            str(output / "models" / (a["model_version"] + ".json")),
        ],
    )
    assert read(v / "run-summary.json")["contract_met"]
    dest = root.parent / "candidates" / f"{nodes}x8" / op
    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / export_stem(nodes, op, slices, channels, sha(xml))
    stem.with_suffix(".xml").write_bytes(xml.read_bytes())
    record = dict(
        name=name,
        sha256=sha(xml),
        predicted_us=a["t_pred_us"],
        symbolic=checks,
        rounds=read(output / "reports/timing.json")["started_rounds"],
        stop=summary["stop_reason"],
        verify=True,
        inputs={k: sha(inp / (k + ".json")) for k in config},
    )
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(name, record["predicted_us"], record["rounds"], record["stop"], record["sha256"], flush=True)
    return stem.with_suffix(".xml")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--adapt", action="store_true")
    p.add_argument(
        "--tree", action="store_true", help="select rotating roots when adapting a separate source tree"
    )
    p.add_argument("--nodes", type=int, choices=[2, 4])
    p.add_argument("--case", nargs=3, metavar=("OP", "SLICES", "CHANNELS"))
    a = p.parse_args()
    if a.adapt:
        adapt(a.root.resolve(), a.tree)
    if a.case:
        run(a.root.resolve(), a.nodes, a.case[0], int(a.case[1]), int(a.case[2]))
