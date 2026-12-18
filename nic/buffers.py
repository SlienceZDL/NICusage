"""Simple / FP32 buffer policy. All sizes are bytes, per connector for NCCL_BUFFSIZE."""

from protocol import BUFFER_GRID, MIB, S, require


def schedule(entry, buff):
    """Mirror the MSCCL v0.7.4 loop and max-count calculation, including grouped cnt."""
    require(buff in BUFFER_GRID, "unexpected NCCL_BUFFSIZE")
    result = dict(
        NCCL_BUFFSIZE=buff,
        channels=entry.get("channels", ""),
        chunks=entry.get("chunks", ""),
        chunk_bytes="",
        rounds_per_chunk="",
        last_round_bytes="",
        max_count=entry.get("max_count", ""),
        count_limit="",
    )
    if "chunks" not in entry:
        require(entry["payload"] is None, "missing XML chunk count")
        return result  # NCCL Ring uses its own chunk scheduling.
    k = entry["chunks"]
    require(k > 0 and (S // 4) % k == 0, "nonintegral FP32 chunks")
    q, capacity = S // k, buff // 2
    loops = (q + capacity - 1) // capacity
    limit = min(71, max(1, capacity // q))
    tail = q - (loops - 1) * capacity
    require(0 < loops <= 65536 and 0 < tail <= capacity and tail % 4 == 0, "Simple loop bounds")
    require(min(q, capacity) * min(limit, entry["max_count"]) <= capacity, "oversized transfer")
    result.update(chunk_bytes=q, rounds_per_chunk=loops, last_round_bytes=tail, count_limit=limit)
    return result


def configure(entry, policy="auto"):
    """Keep the matched 16 MiB comparison. Prune buffers beyond useful XML batching."""
    keep = 16 * MIB
    if "chunks" in entry:
        q = S // entry["chunks"]
        start = min(BUFFER_GRID[-1], max(BUFFER_GRID[0], 2 * q))
        useful = max(BUFFER_GRID[0], 2 * q * entry["max_count"])
        grid = [b for b in BUFFER_GRID if b <= useful or b == keep]
    else:
        start, grid = keep, list(BUFFER_GRID)
    if policy == "fixed16":
        start, grid = keep, [keep]
    elif policy == "start":
        grid = [start]
    else:
        require(policy == "auto", "buffer_policy must be auto, fixed16 or start")
    require(start in grid, "no initial buffer")
    for buff in grid:
        schedule(entry, buff)
    return dict(entry, start_bytes=start, buffers=grid)


def describe(entry):
    start = entry["start_bytes"]
    text = f"NCCL_BUFFSIZE={start}"
    if "chunks" in entry:
        text += f" c={entry['channels']} K={entry['chunks']} Q={S // entry['chunks']} bytes"
        text += " MiB/rounds=" + ",".join(
            f"{b // MIB}/{schedule(entry, b)['rounds_per_chunk']}" for b in entry["buffers"]
        )
    else:
        text += " MiB=" + ",".join(str(b // MIB) for b in entry["buffers"])
    return text
