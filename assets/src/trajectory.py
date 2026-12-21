#!/usr/bin/env python3
"""Turn the output of run-forecast.sh into the small table behind the figures.

    python3 assets/src/trajectory.py /path/to/forecast.jsonl

The input must match the published digest. The food map and the first two
poison swaps come from the public birth checkpoint, later swaps from the
environment draws printed by the launcher. As a consistency check, every
harvest in the output must agree with the derived poison schedule.
This script only reformats an existing result. It never runs the model.
"""
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORECAST = "d82a6818ff09298b72c93b82bbed6250fd8455ceec3ac76512a8d5fda3aced95"
BIRTH = "aada871330dc255e0eb4d118188f621a5a7d5f66af7fc29989b797fbf2299ad4"
BACK = 100  # nrgraph10_a1base.rs: the first swap is undone 100 ticks later


def cbor(b, i=0):
    """Decode the CBOR subset used by the checkpoint."""
    major, a = b[i] >> 5, b[i] & 31
    i += 1
    if major == 7:
        if a in (20, 21, 22):
            return {20: False, 21: True, 22: None}[a], i
        fmt, size = {25: (">e", 2), 26: (">f", 4), 27: (">d", 8)}[a]
        return struct.unpack(fmt, b[i:i + size])[0], i + size
    n = a
    if a >= 24:
        size = {24: 1, 25: 2, 26: 4, 27: 8}[a]
        n = int.from_bytes(b[i:i + size], "big")
        i += size
    if major == 0:
        return n, i
    if major == 1:
        return -1 - n, i
    if major == 2:
        return b[i:i + n], i + n
    if major == 3:
        return b[i:i + n].decode(), i + n
    if major == 4:
        items = []
        for _ in range(n):
            x, i = cbor(b, i)
            items.append(x)
        return items, i
    if major != 5:
        raise ValueError(f"unsupported CBOR major type {major}")
    table = {}
    for _ in range(n):
        k, i = cbor(b, i)
        table[k], i = cbor(b, i)
    return table, i


def birth():
    raw = zlib.decompress((ROOT / "birth/chunks-zlib-v1" / BIRTH).read_bytes())
    assert len(raw) == 2505 and hashlib.sha256(raw).hexdigest() == BIRTH
    return cbor(raw)[0]["state"]["life"]["Child"]


def main(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FORECAST:
        sys.exit("forecast.jsonl does not match the published digest")
    child = birth()
    world = child["sim"]["w"]
    kind = {s["node"]: s["kind"] for s in world["src"]}
    tox, eaten = list(world["tox"]), 0
    out = ["tick\taction\tnode\tatp\tpoisoned_kind\ttoxic"]
    for row in map(json.loads, raw.splitlines()):
        tick, g = row["cycle"], row["graph"]
        draw = row["draw_bits"]
        swap = tick in (child["tp"], child["tp"] + BACK)
        if draw is not None:
            swap |= struct.unpack(">d", draw.to_bytes(8, "big"))[0] < 1 / 200
        if swap:
            tox.reverse()
        toxic = g["toxic_harvests"] > eaten
        eaten = g["toxic_harvests"]
        if row["action"] == "Harvest":
            assert tox[kind[g["node"]]] == toxic, f"poison schedule at {tick}"
        out.append(f'{tick}\t{row["action"]}\t{g["node"]}\t{g["t_atp"]}\t{"AB"[tox.index(True)]}\t{int(toxic)}')
    (ROOT / "assets/data/trajectory.tsv").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
