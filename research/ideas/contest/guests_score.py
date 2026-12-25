#!/usr/bin/env python3
"""guests_score.py EXAM.tsv : what the ideas brought in 2025, by NATURE_GUESTS_PROTOCOL_RU.md. Student's 95 per cent over gatherings."""
import sys, statistics as st
from collections import defaultdict
d = defaultdict(dict)
for l in list(open(sys.argv[1]))[1:]:
    f = l.rstrip("\n").split("\t"); d[f[0]][f[1]] = [float(v) for v in f[2:]]
def show(what, k, a, b):
    v = [x[a][k] - x[b][k] for x in d.values()]; m, s = st.mean(v), st.stdev(v) / len(v) ** .5; t = {12: 2.201, 11: 2.228}.get(len(v), 2.2)
    print(f"{what:9}{a:>8} - {b:8}{m:+9.4f} [{m - t * s:+.4f}; {m + t * s:+.4f}]  better in {sum(x > 0 for x in v)} of {len(v)}")
for arm in ("none", "won", "lot", "strange", "grew", "fresh"): print(arm, "ideas %.1f eaten %.1f lived %.4f known %.4f promised %.1f" % tuple(st.mean(x[arm][k] for x in d.values()) for k in (0, 1, 3, 4, 5)))
for k, what in ((1, "eaten"), (3, "lived"), (4, "known")):
    for a, b in (("won", "none"), ("won", "lot"), ("won", "strange"), ("grew", "won"), ("grew", "fresh"), ("grew", "none")): show(what, k, a, b)
