#!/usr/bin/env python3
"""wishes_score.py DIR : what she takes and whether it does her good, by NATURE_WISHES_PROTOCOL_RU.md."""
import sys, statistics as st
from collections import Counter, defaultdict
D = sys.argv[1]; G = ["food", "body", "thought", "memory", "past", "look"]
rows = [l.rstrip("\n").split("\t") for l in open(f"{D}/ask.txt")][1:]
for size in ("3", "6", "12", "24", "48"):
    first, tally = Counter(), Counter()
    for r in rows:
        if r[0] != size: continue
        n = [int(v) for v in r[2:8]]; tally.update(dict(zip(G, n))); top = max(n); w = [g for g, v in zip(G, n) if v == top]
        first["/".join(w)] += 1
    print(f"gift {size:>2}: first choice of lineages {dict(first.most_common())}; all askings {dict(tally.most_common())}")
for r in rows:
    if r[0] == "12": print("  lineage", r[1], " ".join(f"{g} {v}" for g, v in zip(G, r[2:8])), "| hope", " ".join(r[8:14]))
def ci(v):
    m, s, t = st.mean(v), st.stdev(v) / len(v) ** .5, {12: 2.201}.get(len(v), 2.2); return f"{m:+.4f} [{m - t * s:+.4f}; {m + t * s:+.4f}]"
worth, took = defaultdict(lambda: defaultdict(dict)), Counter()
for l in range(12):
    for line in open(f"{D}/exam_{l}.txt"):
        f = line.rstrip("\n").split("\t"); worth[l][f[1]][(f[2], f[3])] = float(f[11]) + float(f[12])
        if f[2] == "hers": took[f[4]] += 1
print("taken in the exam:", dict(took.most_common()), f"look {took['look'] / sum(took.values()):.3f}, by lot 0.167, limit 0.083")
def by(a, b):  # a and b give the worth of a line in one world
    return [st.mean(a(w) - b(w) for w in worth[l].values()) for l in worth]
arm = lambda k: lambda w: st.mean(w[(k, g)] for g in "012")
lot = lambda w: st.mean(arm(g)(w) for g in G)
print("hers - gift by lot ", ci(by(arm("hers"), lot)))
for g in G + ["nobody"]: print(f"hers - always {g:8}", ci(by(arm("hers"), arm(g))), f"| {g} - nobody", ci(by(arm(g), arm("nobody"))) if g != "nobody" else "")
