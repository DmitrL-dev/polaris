#!/usr/bin/env python3
"""Print the published data behind the 3D page as JSON. Runs no model."""
import collections, csv, json, math, random, sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "assets/src"))
import trajectory as T
rows = lambda p: list(csv.DictReader(open(R / p), delimiter="\t"))
child = T.birth(); w = child["sim"]["w"]; adj = w["adj"]; n = len(adj)
edges = sorted({(min(a, b), max(a, b)) for a, l in enumerate(adj) for b in l}); assert len(edges) == 39
food = {s["node"]: s["kind"] for s in w["src"]}
main = rows("assets/data/trajectory.tsv"); assert len(main) == 3092
fix = rows("research/data/fix_trace.tsv")
arm = lambda a: {int(r["tick"]): r for r in fix if r["arm"] == a}
hist, off = arm("history"), arm("off")
for r in main[2836:]: assert float(hist[int(r["tick"])]["atp"]) == float(r["atp"]) and hist[int(r["tick"])]["node"] == r["node"]
code = lambda a: {"M": 1, "H": 2, "I": 3 if a.startswith("In") else 0, "C": 4, "T": 5}[a[0]]
row = lambda r: [int(r["node"]), float(r["atp"]), code(r["action"])]
life = [[0, 40.0, 0]] + [row(r) for r in main] + [row(hist[t]) for t in range(3093, 3209)]
alt = [row(off[t]) for t in range(2837, 3493)]
swaps = []
for r in main:
    k = 0 if r["poisoned_kind"] == "A" else 1
    if not swaps or swaps[-1][1] != k: swaps.append([int(r["tick"]), k])
def bites(seq, first, before):
    out = []
    for i, (nd, e, a) in enumerate(seq):
        if a == 2 and e < before: out.append([first + i, nd])
        before = e
    return out
# After 3,092 the schedule is not published. It is read from the tested meals.
prev, k = life[3042][1], swaps[-1][1]; later = []
for i, (nd, e, a) in enumerate(alt):
    t = 2837 + i
    if t > 3092 and a == 2:
        bad = food[nd] if e < prev else 1 - food[nd]
        if bad != k: k = bad; later.append([t, k])
    prev = e
births = collections.defaultdict(lambda: [0] * 256)
for r in rows("research/data/hungry_confirm.tsv"):
    births[r["arm"]][int(r["world"])] = int(r["life"]) if r["alive"] == "0" else 1201
births = {a: births[a] for a in ("Full", "NoDates", "NoHeritage", "NoMap", "NoPoisonMemory", "NoMemory")}
# Layout is ours: a spring model, because the world itself has no coordinates.
random.seed(9); P = [[random.gauss(0, 1) for _ in range(3)] for _ in range(n)]; E = set(edges)
for it in range(2500):
    F = [[0.0] * 3 for _ in range(n)]; c = 0.12 * (1 - it / 2500)
    for a in range(n):
        for b in range(a):
            d = [P[a][i] - P[b][i] for i in range(3)]; l = math.sqrt(sum(x * x for x in d)) + 1e-6
            f = 1.5 / l ** 2 - ((l - 1.0) * 0.9 if (b, a) in E else 0)
            for i in range(3): F[a][i] += f * d[i] / l; F[b][i] -= f * d[i] / l
    for a in range(n):
        F[a][1] -= P[a][1] * 0.75
        l = math.sqrt(sum(x * x for x in F[a])) + 1e-6
        for i in range(3): P[a][i] += F[a][i] / l * min(l * 0.05, c)
m = [sum(p[i] for p in P) / n for i in range(3)]; s = max(math.hypot(p[0] - m[0], p[2] - m[2]) for p in P)
P = [[round((p[i] - m[i]) / s * 5, 3) for i in range(3)] for p in P]
# The body: names and purposes are written by hand, states and links come from the measurement.
parts = {r["part"]: r for r in rows("research/data/anatomy.tsv")}
organs = [[r["key"], r["system"], r["name"], r["meant to"], parts[r["key"]]["asleep"], parts[r["key"]]["awake"]] for r in rows("assets/src/page/organs.tsv")]
place = {o[0]: i for i, o in enumerate(organs)}
# `without_attention` is a switch of ours, not a part of her.
reach = {w: {k: [v for v in r["reaches_" + w].split(",") if v] for k, r in parts.items() if k != "without_attention"} for w in ("asleep", "awake")}
body = dict(parts=len(parts), organs=organs, rest=[[r["asleep"], r["awake"]] for k, r in parts.items() if k not in place],
            links={w: [[place[a], place[b]] for a, l in reach[w].items() for b in l if a in place and b in place] for w in reach},
            all={w: sum(map(len, reach[w].values())) for w in reach},
            more={w: {place[a]: sum(b not in place for b in l) for a, l in reach[w].items() if a in place and any(b not in place for b in l)} for w in reach})
lived = collections.defaultdict(list)
for r in rows("research/data/organ_lives.tsv"): lived[r["arm"]].append(1201 if r["alive"] == "1" else int(r["life"]))
body["lives"] = {a: lived[a] for a in ("cut", "organ", "last_meal", "whole")}; assert all(len(v) == 64 for v in body["lives"].values())
out = dict(body=body, pos=P, edges=edges, food=food, life=life, alt=alt, swaps=swaps, swapsLater=later,
           bites=bites(life[1:], 1, 40.0), altBites=bites(alt, 2837, life[2836][1]), births=births)
print(json.dumps(out, separators=(",", ":")))
