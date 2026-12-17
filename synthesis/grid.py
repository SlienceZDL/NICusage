"""Check all saved recipe fingerprints, or replay the grid on private adapted source trees."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from generate import recipe, run

ROOT = Path(__file__).resolve().parents[1]


def grid(nodes):
    index = json.loads((ROOT / "xml/index.json").read_text())
    for op, count in [("ag", 12), ("ar", 18)]:
        group = index[f"{nodes}x8-{op}"]["candidates"]
        if len(group) != count:
            raise ValueError("incomplete grid")
        for name, item in group.items():
            family, s, c = re.fullmatch(r"(rail|tree)-s(\d+)-c(\d+)", name).groups()
            args = (nodes, op, int(s), int(c))
            cfg = recipe(*args)
            hashes = {
                k: hashlib.sha256((json.dumps(v, indent=2) + "\n").encode()).hexdigest()
                for k, v in cfg.items()
            }
            if hashes != item["inputs"]:
                raise ValueError(f"recipe mismatch: {nodes}x8 {op} {name}")
            yield family, args, item


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=int, choices=[2, 4], required=True)
    p.add_argument("--execute", type=Path, help="Private directory containing rail/source and tree/source")
    a = p.parse_args()
    jobs = list(grid(a.nodes))
    print(len(jobs), "input sets verified")
    if a.execute:
        if not __debug__:
            raise RuntimeError("do not disable assertions")
        for family, params, item in jobs:
            root = a.execute.resolve() / family / "source"
            run(root, *params)
            n, op, s, c = params
            xml = root.parent / "candidates" / f"{n}x8" / op / f"s{s}-c{c}.xml"
            ident = hashlib.sha256(xml.read_bytes()).hexdigest()
            print("Match" if ident == item["sha256"] else "Different XML, revalidate before use", xml)
