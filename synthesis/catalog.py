"""Verify the checked-in schedules and regenerate the per-file buffer tables."""

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nic"))
from buffers import configure, schedule
from check_rounds import audit
from protocol import CHANNELS, F2_XML, MIB, read, require, xml_info


def produce():
    rows = []
    index = read(ROOT / "xml/index.json")
    md = [
        "# 每份 XML 的 NCCL_BUFFSIZE",
        "",
        "[参数原理和实测步骤](buffers.md) · [完整 CSV](../xml/buffers.csv) · [实验首页](../README.md)",
        "",
        "适用于 2 GiB、FP32、in-place、Simple。起测值按字节传给 NCCL_BUFFSIZE，实际选择见目标机的 best-by-xml.csv。",
        "K 为 nchunksperloop，Q 为每个逻辑 chunk 的 MiB 数。最后一列按缓冲区 MiB → 每个 chunk 的执行轮数列出调优组合。",
        "VeriCCL 每个算子和规模单独从 1 编号。编号沿用原表顺序，原文件名可用于对照合成参数。双机 AR 的 23 号是单独的历史 F2 对照。",
        "16 MiB 作为统一对照保留。VeriCCL 优先列出 4、8 channel。[四机 TE-CCL](../xml/teccl/4x8/README.md) 的 i2、i4 直接表示实例数。表中的轮数与求解器修复轮数相互独立。",
    ]
    teccl = Path("xml/teccl/4x8")
    extra = {"2x8-ar-F2": [("historical-F2-2x8-ar.xml", dict(xml=F2_XML))]}
    for op in ("ag", "ar"):
        files = []
        for i in (2, 4):
            filename = f"teccl-{op}-4x8-i{i}.xml"
            files.append((filename, dict(xml=str(teccl / filename), instances=i)))
        extra[f"4x8-{op}-TE-CCL"] = files
    for name in [*index, *extra]:
        group = index.get(name)
        scale, op = name.split("-")[:2]
        nodes = int(scale[0])
        if group is not None:
            count = {"ag": 14, "ar": 22}[op]
            by_path = {v["xml"]: (key + ".xml", v) for key, v in group["candidates"].items()}
            folder = Path("xml") / scale / op
            paths = [str(folder / f"vericcl-{op}-{scale}-{i}.xml") for i in range(1, count + 1)]
            require(len(group["candidates"]) == count and set(by_path) == set(paths), f"{name} numbering")
            require({ROOT / p for p in paths} == set((ROOT / folder).glob("*.xml")), "unindexed file")
            entries = [by_path[p] for p in paths]
        else:
            entries = extra[name]
        lines = []
        for original, item in entries:
            rel = item["xml"]
            path = ROOT / rel
            info = xml_info(path, nodes, op)
            require(info["channels"] in CHANNELS, rel)
            if group is not None:
                require(all(item[k] == v for k, v in info.items()), rel)
            if "instances" in item:
                i = item["instances"]
                require(info["channels"] == i and info["chunks"] == 32 * i, f"{rel} replication")
            entry = configure(info)
            result = audit(path, entry, op)
            b = entry["start_bytes"]
            p = schedule(entry, b)
            q = p["chunk_bytes"]
            rounds = [schedule(entry, buff)["rounds_per_chunk"] for buff in entry["buffers"]]
            grid = ", ".join(f"{buff // MIB}→{r}" for buff, r in zip(entry["buffers"], rounds))
            rows.append(
                dict(
                    scale=scale,
                    op=op,
                    xml=rel,
                    original_filename=original,
                    **p,
                    one_round_min_bytes=2 * q,
                    **result,
                    grid_MiB_to_rounds=grid,
                    sha256=info["sha256"],
                )
            )
            c = info["channels"]
            lines.append(
                f"| [{path.name}](../{rel}) | {original} | {c} | {info['chunks']} | {q // MIB} | `{b}` | {p['rounds_per_chunk']} | {grid} |"
            )
        md += [
            "",
            "## " + name.replace("x", "×").replace("-", " ", 2).upper(),
            "",
            "| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |",
            "|---|---|---:|---:|---:|---:|---:|---|",
            *lines,
        ]
        print(name, len(lines), "XML checked")
    text = io.StringIO()
    writer = csv.DictWriter(text, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(
        len(rows),
        "XML including F2 and TE-CCL |",
        sum(1 + r["grid_MiB_to_rounds"].count(",") for r in rows),
        "buffer settings",
    )
    return {"xml/buffers.csv": text.getvalue(), "docs/xml-table.md": "\n".join(md) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate tables after validation")
    opts = parser.parse_args()
    for filename, content in produce().items():
        if opts.write:
            (ROOT / filename).write_text(content)
        else:
            require((ROOT / filename).read_text() == content, f"stale {filename}")
