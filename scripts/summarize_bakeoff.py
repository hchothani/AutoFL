"""Summarise outputs/context_bakeoff/*.json: per (encoder, rule, k), how many configurations pass.

  strict  no cross-phase merges, <= 2 contexts per phase, test routing >= 0.9
  split   no cross-phase merges, test routing >= 0.9, any number of contexts per phase (b3)
Encoder 'sig' means: init for ResNet (pretrained), ctx for SimpleCNN (separate ImageNet encoder).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main(folder="outputs/context_bakeoff"):
    rows = []
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        model = "resnet18" if d["name"].startswith("resnet18") else "simple_cnn"
        split = d["name"].rsplit("_", 1)[1]
        for r in d["rows"]:
            rows.append({**r, "name": d["name"], "model": model, "split": split})

    groups = defaultdict(list)
    for r in rows:
        groups[(r["encoder"], r["rule"], r["k"])].append(r)
        if (r["model"], r["encoder"]) in (("resnet18", "init"), ("simple_cnn", "ctx")):
            groups[("sig", r["rule"], r["k"])].append(r)

    print(f"{'encoder':8s} {'rule':9s} {'k':>5s} | {'n':>3s} {'strict':>6s} {'split':>6s} | "
          f"{'iid str':>7s} {'niid str':>8s} {'niid spl':>8s} | {'mixed':>5s} {'frag':>5s} {'route':>5s}")
    for (enc, rule, k), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] or 0)):
        def ok(r, strict):
            route_ok = r["route"] is None or r["route"] >= 0.9
            return r["mixed"] == 0 and route_ok and (r["frag"] <= 2 or not strict)
        iid = [r for r in rs if r["split"] == "iid"]
        niid = [r for r in rs if r["split"] == "niid"]
        routes = [r["route"] for r in rs if r["route"] is not None]
        print(f"{enc:8s} {rule:9s} {str(k):>5s} | {len(rs):3d} {sum(ok(r, True) for r in rs):6d} "
              f"{sum(ok(r, False) for r in rs):6d} | {sum(ok(r, True) for r in iid):3d}/{len(iid):<3d} "
              f"{sum(ok(r, True) for r in niid):4d}/{len(niid):<3d} {sum(ok(r, False) for r in niid):4d}/{len(niid):<3d} | "
              f"{max(r['mixed'] for r in rs):5d} {sum(r['frag'] for r in rs) / len(rs):5.2f} "
              + (f"{sum(routes) / len(routes):5.3f}" if routes else "  n/a"))


if __name__ == "__main__":
    main(*sys.argv[1:])
