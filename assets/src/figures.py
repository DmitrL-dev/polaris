#!/usr/bin/env python3
"""Draw every Polaris image. Python 3 standard library only.

    python3 assets/src/figures.py

Data comes from assets/data/trajectory.tsv, the public birth checkpoint and
node9/decision.json. Output goes to assets/. Runs are deterministic.
"""
import json
import math
from pathlib import Path

from trajectory import birth

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets"

INK, PANEL, NIGHT, LINE = "#05070d", "#0a101d", "#111d36", "#22304a"
WHITE, SILVER, DIM, ICE, DEEP = "#eef4fb", "#b4c0d1", "#8291a8", "#8fd3ff", "#4d8fc4"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace"

ROWS = [l.split("\t") for l in (OUT / "data/trajectory.tsv").read_text().splitlines()[1:]]
TICKS = len(ROWS)
NODE = [int(r[2]) for r in ROWS]
ATP = [float(r[3]) for r in ROWS]
POISON = [r[4] for r in ROWS]
TOXIC = [(int(r[0]), int(r[2])) for r in ROWS if r[5] == "1"]
WORLD = birth()["sim"]["w"]
KIND = {s["node"]: "AB"[s["kind"]] for s in WORLD["src"]}
DECISION = json.loads((ROOT / "node9/decision.json").read_text())
FOOD_A, FOOD_B = [2, 9, 7], [3, 8, 18]
ROADS = [5, 16, 0, 1, 14, 17, 28, 24]
assert TICKS == 3092 and set(NODE) == set(FOOD_A + FOOD_B + ROADS)
assert all(KIND[n] == "A" for n in FOOD_A) and all(KIND[n] == "B" for n in FOOD_B)


def runs(values):
    """Yield (value, first index, end index) for stretches of equal values."""
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            yield values[start], start, i
            start = i


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def f(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


def text(x, y, s, size=14, fill=SILVER, weight=400, anchor="start", mono=False, extra=""):
    fam = f' font-family="{MONO}"' if mono else ""
    return (f'<text x="{f(x)}" y="{f(y)}" font-size="{f(size)}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{fam}{extra}>{esc(s)}</text>')


def lines(x, y, rows, size=14, lead=1.42, **kw):
    return "".join(text(x, y + i * size * lead, r, size, **kw) for i, r in enumerate(rows))


def rect(x, y, w, h, fill="none", stroke="none", rx=0, extra=""):
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}"{extra}/>'


def path(d, stroke=LINE, width=1, fill="none", extra=""):
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{f(width)}"{extra}/>'


def circle(x, y, r, fill="none", stroke="none", width=1, extra=""):
    return f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(width)}"{extra}/>'


def svg(name, w, h, title, desc, body, frame=True, defs=""):
    back = rect(.5, .5, w - 1, h - 1, INK, LINE, 14) if frame else ""
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        f'aria-labelledby="t d" font-family="{SANS}">\n<title id="t">{esc(title)}</title>\n<desc id="d">{esc(desc)}</desc>\n'
        + (f"<defs>{defs}</defs>\n" if defs else "") + back + body + "\n</svg>\n")


# ------------------------------------------------------------------ identity

def star(x, y, r, waist=.085, side=.62):
    """Four-point star, taller than wide, with concave edges."""
    q, s = r * waist, r * side
    return (f"M{f(x)} {f(y-r)}Q{f(x+q)} {f(y-q)} {f(x+s)} {f(y)}Q{f(x+q)} {f(y+q)} {f(x)} {f(y+r)}"
            f"Q{f(x-q)} {f(y+q)} {f(x-s)} {f(y)}Q{f(x-q)} {f(y-q)} {f(x)} {f(y-r)}Z")


def polar(cx, cy, r, deg):
    a = math.radians(deg - 90)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def arc(cx, cy, r, a, b):
    x0, y0 = polar(cx, cy, r, a)
    x1, y1 = polar(cx, cy, r, b)
    return f"M{f(x0)} {f(y0)}A{f(r)} {f(r)} 0 {int(b - a > 180)} 1 {f(x1)} {f(y1)}"


def mark(cx, cy, r, ink, accent):
    """Star, one open trail and the traveller at its end."""
    x, y = polar(cx, cy, r * .86, 322)
    return (path(arc(cx, cy, r * .86, 38, 322), accent, r * .07, extra=' stroke-linecap="round"')
            + circle(x, y, r * .105, ink) + path(star(cx, cy, r * .62, .1, .56), "none", 0, ink))


def wordmark(x, y, h, color, accent):
    """POLARIS as strokes, cap height h. The O repeats the mark."""
    k = h / 100
    glyphs = [
        (0, "M0 100V0H32A27 27 0 0 1 32 54H0", 60), (88, None, 100),
        (218, "M0 0V100H50", 50), (292, "M0 100L42 0L84 100", 84),
        (408, "M0 100V0H32A27 27 0 0 1 32 54H0M30 54L62 100", 62), (504, "M0 0V100", 0),
        (538, "M58 17C52 6 43 0 31 0C15 0 5 10 5 24C5 39 17 45 32 49C49 53 60 60 60 75C60 90 48 100 31 100C16 100 5 93 0 81", 60),
    ]
    out = f'<g transform="translate({f(x)} {f(y)}) scale({k:.4f})" fill="none" stroke="{color}" stroke-width="7.5" stroke-linejoin="round" stroke-linecap="round">'
    for dx, d, _ in glyphs:
        if d:
            out += f'<path transform="translate({dx} 0)" d="{d}"/>'
        else:
            out += path(arc(dx + 50, 50, 50, 38, 322), color, 7.5)
            out += path(star(dx + 50, 50, 25, .1, .56), "none", 0, accent)
    return out + "</g>"


WORD_W = 5.98


def trails(cx, cy, r0, step, width):
    """Star trails made of data. Ring = node, angle = tick, arc = a stay."""
    out = ""
    for i, node in enumerate(FOOD_A + FOOD_B + ROADS):
        r = r0 + i * step
        color = ICE if node in FOOD_A else WHITE if node in FOOD_B else DEEP
        d = "".join(arc(cx, cy, r, a * 360 / TICKS, max(b, a + 2.2) * 360 / TICKS)
                    for n, a, b in runs(NODE) if n == node)
        out += circle(cx, cy, r, stroke="#1c2f55", width=1) + path(d, color, width, extra=' opacity=".95"')
    return out


HERO = {
    "en": ("One agent. One recorded life.", ["3,092 actions recomputed from a", "2,505-byte birth graph, a fixed world", "and an external schedule."],
           ["Star trails drawn from data. Each ring is a place,", "each arc is a stay, one turn is 3,092 ticks."]),
    "ru": ("Один агент. Одна записанная жизнь.", ["3 092 действия вычислены заново из", "начального графа в 2 505 байт, заданной", "среды и внешнего расписания."],
           ["Звёздные следы построены по данным. Кольцо — узел,", "дуга — остановка, полный оборот — 3 092 такта."]),
}


def hero(lang):
    head, sub, note = HERO[lang]
    title = "Polaris" if lang == "en" else "Полярис"
    desc = " ".join([head] + sub + note)
    small = 0 if lang == "en" else 1
    fade = (f'<linearGradient id="g"><stop offset="0" stop-color="{INK}"/><stop offset=".36" stop-color="{INK}" stop-opacity=".94"/>'
            f'<stop offset=".62" stop-color="{INK}" stop-opacity="0"/></linearGradient>'
            f'<radialGradient id="n" gradientUnits="userSpaceOnUse" cx="890" cy="230" r="560"><stop offset="0" stop-color="#14274a"/><stop offset="1" stop-color="{INK}"/></radialGradient>'
            '<clipPath id="c"><rect width="1280" height="460" rx="16"/></clipPath>')
    body = ('<g clip-path="url(#c)">' + rect(0, 0, 1280, 460, "url(#n)") + trails(890, 230, 56, 27, 5)
            + rect(0, 0, 1280, 460, "url(#g)") + path(star(890, 230, 40), "none", 0, "#fff") + "</g>"
            + rect(.5, .5, 1279, 459, "none", LINE, 16)
            + wordmark(64, 92, 62, WHITE, ICE) + text(62, 228, head, 32 - 4 * small, WHITE, 600)
            + lines(62, 272, sub, 25 - 2 * small, 1.36, fill=SILVER) + lines(62, 398, note, 15, 1.5, fill=DIM))
    svg(f"hero-{lang}.svg", 1280, 460, title, desc, body, False, fade)
    # Narrow layout for phones.
    fade = (f'<linearGradient id="g" x2="0" y2="1"><stop offset=".44" stop-color="{INK}" stop-opacity="0"/><stop offset=".6" stop-color="{INK}" stop-opacity=".97"/></linearGradient>'
            f'<radialGradient id="n" gradientUnits="userSpaceOnUse" cx="240" cy="170" r="330"><stop offset="0" stop-color="#14274a"/><stop offset="1" stop-color="{INK}"/></radialGradient>'
            '<clipPath id="c"><rect width="480" height="548" rx="14"/></clipPath>')
    body = ('<g clip-path="url(#c)">' + rect(0, 0, 480, 548, "url(#n)") + trails(240, 170, 36, 14.5, 3)
            + rect(0, 0, 480, 548, "url(#g)") + path(star(240, 170, 26), "none", 0, "#fff") + "</g>"
            + rect(.5, .5, 479, 547, "none", LINE, 14) + wordmark(32, 316, 38, WHITE, ICE)
            + text(31, 400, head, 24 - 3 * small, WHITE, 600) + lines(31, 432, sub, 20 - 1.5 * small, 1.4)
            + text(31, 526, "Rings are nodes, arcs are stays, data is real." if lang == "en" else "Кольца — узлы, дуги — остановки. Данные реальные.", 14, DIM))
    svg(f"hero-{lang}-narrow.svg", 480, 548, title, desc, body, False, fade)


def identity():
    for theme, ink, accent in (("dark", WHITE, ICE), ("light", "#0b1730", "#2f78b5")):
        svg(f"mark-on-{theme}.svg", 128, 128, "Polaris mark", "A four-point star inside one open star trail.",
            mark(64, 64, 60, ink, accent), False)
        w = 120 + math.ceil(WORD_W * 52) + 12
        svg(f"logo-on-{theme}.svg", w, 96, "Polaris", "Polaris logo: star, open trail and wordmark.",
            mark(48, 48, 42, ink, accent) + wordmark(116, 22, 52, ink, accent), False)
    svg("avatar.svg", 512, 512, "Polaris mark", "A four-point star inside one open star trail.",
        rect(0, 0, 512, 512, INK) + mark(256, 256, 190, WHITE, ICE), False)
    fade = (f'<linearGradient id="g"><stop offset=".1" stop-color="{INK}" stop-opacity=".97"/><stop offset=".66" stop-color="{INK}" stop-opacity="0"/></linearGradient>'
            f'<radialGradient id="n" gradientUnits="userSpaceOnUse" cx="930" cy="320" r="640"><stop offset="0" stop-color="#14274a"/><stop offset="1" stop-color="{INK}"/></radialGradient>')
    body = (rect(0, 0, 1280, 640, "url(#n)") + trails(930, 320, 64, 32, 6) + rect(0, 0, 1280, 640, "url(#g)")
            + path(star(930, 320, 48), "none", 0, "#fff") + wordmark(80, 130, 84, WHITE, ICE)
            + text(78, 316, HERO["en"][0], 38, WHITE, 600) + lines(78, 370, HERO["en"][1], 31, 1.4, fill=SILVER)
            + lines(78, 532, ["Every arc is a real stay from the trajectory.", "Source-available Rust research code"], 21, 1.5, fill=DIM))
    svg("social-preview.svg", 1280, 640, "Polaris", "Star trails drawn from 3,092 recorded actions.", body, False, fade)


# -------------------------------------------------------------- Node 9 figure

N9 = {
    "en": dict(title="Tick 654: one memory slot, three runs",
               sub="Each run starts from the same saved state. Only slot srcs[9] is touched.",
               subn=["Each run starts from the same saved state.", "Only slot srcs[9] is touched."],
               arms=["Left alone", "Taken out, put back", "Removed"], rec="food, harvested at 326", none="empty",
               state="agent state before choice", atp="185.5 ATP after the move",
               known="food source on record", new="seen, never visited", here="agent at node 2"),
    "ru": dict(title="Такт 654: одна ячейка памяти, три прогона",
               sub="Каждый прогон начат из одного сохранённого состояния. Меняли только ячейку srcs[9].",
               subn=["Прогоны начаты из одного состояния.", "Меняли только ячейку srcs[9]."],
               arms=["Не трогали", "Вынули и вернули", "Удалили"], rec="корм, сбор на такте 326", none="пусто",
               state="состояние агента до выбора", atp="185,5 ATP после хода",
               known="корм есть в памяти", new="виден, но не посещён", here="агент в узле 2"),
}
SPOKE = {0: 250, 3: 305, 9: 52, 14: 128, 17: 180, 28: 215}
assert sorted(SPOKE) == sorted(WORLD["adj"][2])


def hub(cx, cy, r, target, removed):
    """Node 2 and its six real neighbours. Angles are chosen for legibility."""
    out = ""
    pos = {n: polar(cx, cy, r, a) for n, a in SPOKE.items()}
    for n, (x, y) in pos.items():
        out += path(f"M{f(cx)} {f(cy)}L{f(x)} {f(y)}", ICE if n == target else LINE, 4 if n == target else 1.5)
    for n, (x, y) in pos.items():
        food, fresh = n in KIND and not (removed and n == 9), n in (14, 28)
        out += circle(x, y, 14, DEEP if food else INK, ICE if n == target else DEEP if food else DIM,
                      2.5 if n == target else 1.3, ' stroke-dasharray="3 3"' if fresh and n != target else "")
        out += text(x, y + 4.5, n, 13, WHITE, 600, "middle")
    return out + circle(cx, cy, 17, WHITE) + text(cx, cy + 5, 2, 14, INK, 700, "middle")


def node9(lang):
    L = N9[lang]
    arms = [DECISION[k] for k in ("untouched", "sham", "ablation")]
    assert [a["action"] for a in arms] == ["Move(9)", "Move(9)", "Move(14)"] and {a["atp"] for a in arms} == {185.5}
    desc = f'{L["title"]}. ' + " ".join(f'{n}: 2 → {a["action"][5:-1]}.' for n, a in zip(L["arms"], arms)) + f' {L["atp"]}.'

    def slot(x, y, w, gone):
        s = rect(x, y, w, 32, "none" if gone else NIGHT, DIM if gone else DEEP, 6, ' stroke-dasharray="5 4"' if gone else "")
        return s + text(x + 11, y + 21, "srcs[9]", 13, ICE, mono=True) + text(x + 74, y + 21, L["none"] if gone else L["rec"], 13, DIM if gone else WHITE)

    def legend(x, y, gap):
        out = ""
        for i, (key, draw) in enumerate((("here", lambda a, b: circle(a, b, 6, WHITE)), ("known", lambda a, b: circle(a, b, 6, DEEP)),
                                         ("new", lambda a, b: circle(a, b, 6, INK, DIM, 1.3, ' stroke-dasharray="3 2"')))):
            dx, dy = (i * gap, 0) if gap else (0, i * 22)
            out += draw(x + 6 + dx, y - 5 + dy) + text(x + 20 + dx, y + dy, L[key], 13, SILVER)
        return out

    body = text(28, 42, L["title"], 21, WHITE, 600) + text(28, 67, L["sub"], 14.5)
    for i, a in enumerate(arms):
        x, gone, to = 28 + i * 280, i == 2, int(a["action"][5:-1])
        body += rect(x, 88, 264, 392, PANEL, ICE if gone else LINE, 10)
        body += text(x + 16, 118, L["arms"][i], 16, WHITE, 600) + slot(x + 14, 132, 236, gone)
        body += hub(x + 132, 268, 76, to, gone)
        body += text(x + 132, 396, f"2 → {to}", 30, ICE if gone else WHITE, 600, "middle")
        body += text(x + 132, 419, L["atp"], 13.5, SILVER, anchor="middle")
        body += text(x + 132, 446, L["state"], 12, DIM, anchor="middle") + text(x + 132, 464, a["choice_agent_after_sha256"][:16], 12.5, SILVER, anchor="middle", mono=True)
    svg(f"node9-{lang}.svg", 880, 520, L["title"], desc, body + legend(30, 505, 240))

    body = text(20, 38, L["title"], 19 if lang == "en" else 18, WHITE, 600) + lines(20, 62, L["subn"], 14.5)
    for i, a in enumerate(arms):
        y, gone, to = 100 + i * 232, i == 2, int(a["action"][5:-1])
        body += rect(16, y, 408, 220, PANEL, ICE if gone else LINE, 10)
        body += text(30, y + 29, L["arms"][i], 16, WHITE, 600) + slot(30, y + 42, 380, gone)
        body += hub(118, y + 148, 52, to, gone)
        body += text(310, y + 124, f"2 → {to}", 32, ICE if gone else WHITE, 600, "middle") + text(310, y + 150, L["atp"], 13.5, anchor="middle")
        body += text(310, y + 178, L["state"], 12.5, DIM, anchor="middle") + text(310, y + 197, a["choice_agent_after_sha256"][:16], 13, SILVER, anchor="middle", mono=True)
    svg(f"node9-{lang}-narrow.svg", 440, 870, L["title"], desc, body + legend(24, 812, 0))


# ---------------------------------------------------------- trajectory figure

TR = {
    "en": dict(title="The whole trajectory, 3,092 ticks", sub="Where the agent stood at every tick, and the energy it held.",
               a="food A", b="food B", c="other", tick="tick", poison="this food is poisonous now",
               bite="ate poison (10 of 660 harvests)", atp="ATP", t654="tick 654"),
    "ru": dict(title="Вся траектория, 3 092 такта", sub="Где стоял агент на каждом такте и сколько у него было энергии.",
               a="корм A", b="корм B", c="прочие", tick="такт", poison="этот корм сейчас ядовит",
               bite="съеден яд (10 из 660 сборов)", atp="ATP", t654="такт 654"),
}


def strip(x, y, w, rh, t0, t1, L, labels):
    """Draw ticks t0+1..t1. Returns markup and the y below the panel."""
    k = w / (t1 - t0)
    out, ys, cy = "", {}, y
    for name, group, color in (("a", FOOD_A, ICE), ("b", FOOD_B, WHITE), ("c", ROADS, DEEP)):
        h = rh * len(group)
        out += rect(x, cy, w, h, PANEL)
        if name != "c":
            for p, a, b in runs(POISON[t0:t1]):
                if p == name.upper():
                    out += rect(x + a * k, cy, (b - a) * k, h, "url(#h)")
        out += text(labels, cy + 12, L[name], 12, color if name != "c" else DIM, 600)
        for i, n in enumerate(group):
            ys[n] = cy + i * rh
            out += text(x - 7, cy + (i + .5) * rh + 4, n, min(12, rh + 1), SILVER, anchor="end")
            d = "".join(f"M{f(x+a*k)} {f(ys[n]+rh/2)}h{f(max((b-a)*k, .7))}" for m, a, b in runs(NODE[t0:t1]) if m == n)
            if d:
                out += path(d, color, rh * .62)
        cy += h + 5
    for t, n in TOXIC:
        if t0 < t <= t1:
            px, py = x + (t - t0 - .5) * k, ys[n] + rh / 2
            out += circle(px, py, 4.2, INK, "#fff", 1.8)
    ah, base = 54, cy + 58
    pts = "L".join(f"{f(x+(i+.5)*k)} {f(base-ATP[t0+i]/200*ah)}" for i in range(0, t1 - t0, 3))
    out += rect(x, cy + 4, w, ah, PANEL) + path("M" + pts, ICE, 1.1)
    out += text(labels, cy + 16, L["atp"], 12, SILVER, 600)
    out += text(x - 7, cy + 14, 200, 11, DIM, anchor="end") + text(x - 7, base + 1, 0, 11, DIM, anchor="end")
    for t in range(0, TICKS + 1, 500):
        if t0 < t <= t1 or t == t0 == 0:
            out += path(f"M{f(x+(t-t0)*k)} {f(base)}v5", DIM) + text(x + (t - t0) * k, base + 19, max(t, 1), 12, DIM, anchor="middle")
    if t0 < 654 <= t1:
        px = x + (653.5 - t0) * k
        out += path(f"M{f(px)} {f(y-6)}V{f(base)}", "#fff", 1, extra=' stroke-dasharray="2 3"') + text(px, y - 11, L["t654"], 12.5, WHITE, 600, "middle")
    return out, base + 24


HATCH = f'<pattern id="h" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#15233f"/><path d="M0 0V6" stroke="#33507e" stroke-width="2"/></pattern>'


def trajectory(lang):
    L = TR[lang]
    desc = f'{L["title"]}. {L["sub"]} {L["bite"]}.'

    def legend(x, y, stack):
        dx, dy = (0, 22) if stack else (300, 0)
        return (rect(x, y - 11, 24, 13, "url(#h)", LINE) + text(x + 32, y, L["poison"], 13)
                + circle(x + 12 + dx, y - 5 + dy, 4.2, INK, "#fff", 1.8) + text(x + 32 + dx, y + dy, L["bite"], 13))

    s, bottom = strip(104, 112, 748, 15, 0, TICKS, L, 22)
    svg(f"trajectory-{lang}.svg", 880, math.ceil(bottom + 38), L["title"], desc,
        text(22, 42, L["title"], 21, WHITE, 600) + text(22, 67, L["sub"], 14.5) + s + legend(104, bottom + 16, False), defs=HATCH)
    body = text(18, 38, L["title"], 19, WHITE, 600)
    words = L["sub"].split(", " if lang == "en" else " и ", 1)
    body += lines(18, 62, [words[0] + ("," if lang == "en" else ""), words[1] if lang == "en" else "и " + words[1]], 14.5)
    y = 122
    for a, b in ((0, 1031), (1031, 2062), (2062, TICKS)):
        s, y = strip(92, y, 332, 12, a, b, L, 14)
        body += s
        y += 24
    svg(f"trajectory-{lang}-narrow.svg", 440, math.ceil(y + 36), L["title"], desc, body + legend(16, y, True), defs=HATCH)


# ------------------------------------------------------- reproducibility figure

BD = {
    "en": dict(title="What repeats, and what it needs", sub="Three calculations over the same 3,092 ticks. Each adds inputs.",
               cols=["x86-64 = ARM64", "equals the archive"], of="of 3,092", need="Needs",
               pub="public launcher", priv="private inputs", n="3,092",
               rows=[("Decisions and energy", ["birth graph, world specification,", "operator schedule, fixed metadata"]),
                     ("+ body, virtual clocks", ["all of the above, initial body,", "synthetic time and a fixed tie rule"]),
                     ("+ body, historical bytes", ["all but synthetic time: recorded clocks,", "PID, map order and 2,068 tie outcomes"])]),
    "ru": dict(title="Что повторяется и что для этого нужно", sub="Три расчёта для одних и тех же 3 092 тактов. Входных данных всё больше.",
               cols=["x86-64 = ARM64", "равно архиву"], of="из 3 092", need="Нужны",
               pub="публичный скрипт", priv="закрытые входы", n="3 092",
               rows=[("Решения и энергия", ["начальный граф, параметры среды,", "внешнее расписание, метаданные"]),
                     ("+ тело, виртуальные часы", ["всё перечисленное, исходное тело,", "условное время и правило для ничьих"]),
                     ("+ тело, исторические байты", ["вместо условного времени — архивные", "часы, PID, порядок ключей, 2 068 ничьих"])]),
}
BD_OK = [(1, 1, 1), (1, 0, 0), (1, 1, 0)]


def boundary(lang):
    L = BD[lang]
    desc = L["title"] + ". " + " ".join(
        f'{r[0]}: {L["cols"][0]} {L["n"] if ok[0] else 0} {L["of"]}; {L["cols"][1]} {L["n"] if ok[1] else 0} {L["of"]}; {L["pub"] if ok[2] else L["priv"]}.'
        for r, ok in zip(L["rows"], BD_OK))

    def cell(x, y, w, ok):
        frac = path(f"M{f(x)} {f(y+18)}h{f(w)}", LINE, 5, extra=' stroke-linecap="round"')
        if ok:
            frac += path(f"M{f(x)} {f(y+18)}h{f(w)}", ICE, 5, extra=' stroke-linecap="round"')
        return text(x - 2, y, L["n"] if ok else "0", 25, WHITE if ok else SILVER, 600) + text(x + (72 if ok else 20), y, L["of"], 13, DIM) + frac

    def tag(x, y, public):
        s = L["pub"] if public else L["priv"]
        w = 24 + len(s) * 7.3
        return rect(x, y, w, 23, DEEP if public else "none", DEEP if public else DIM, 11.5) + text(x + w / 2, y + 16, s, 12.5, WHITE if public else SILVER, 500, "middle")

    body = text(28, 42, L["title"], 21, WHITE, 600) + text(28, 67, L["sub"], 14.5)
    for x, c in ((496, L["cols"][0]), (692, L["cols"][1])):
        body += text(x, 104, c, 13.5, SILVER, 600)
    for i, ((name, need), ok) in enumerate(zip(L["rows"], BD_OK)):
        y = 118 + i * 104
        body += rect(20, y, 840, 92, PANEL, LINE, 10) + text(38, y + 31, name, 17, WHITE, 600)
        body += lines(38, y + 53, need, 13.5, 1.36) + tag(300, y + 14, ok[2]) + cell(496, y + 44, 150, ok[0]) + cell(692, y + 44, 150, ok[1])
    svg(f"reproducibility-{lang}.svg", 880, 440, L["title"], desc, body)
    subs = L["sub"].split(". ")
    body = text(18, 38, L["title"], 19, WHITE, 600) + lines(18, 62, [subs[0] + ".", subs[1]], 13.5)
    for i, ((name, need), ok) in enumerate(zip(L["rows"], BD_OK)):
        y = 100 + i * 204
        body += rect(16, y, 408, 192, PANEL, LINE, 10) + text(32, y + 30, name, 17, WHITE, 600) + tag(32, y + 42, ok[2]) + lines(32, y + 87, need, 14, 1.36)
        for x, c, o in ((34, L["cols"][0], ok[0]), (230, L["cols"][1], ok[1])):
            body += text(x - 2, y + 132, c, 13, DIM) + cell(x, y + 160, 172, o)
    svg(f"reproducibility-{lang}-narrow.svg", 440, 722, L["title"], desc, body)


# ---------------------------------------------------------- architecture figure

AR = {
    "en": dict(title="One tick of Polaris", tag="schematic, simplified from the code",
               world=("World", ["32 nodes, six food sources", "one of two foods is poisonous", "the poison can swap unseen"]),
               mem=("Memory", ["roads, food, last harvests"]), bel=("Belief", ["which food is safe now"]), cho=("Choice", ["best return per tick"]),
               agent="Agent graph", exe=("Executor", ["applies the action", "every 4 uses cost a repair"]),
               body=("Body", ["the larger native state,", "about 60 MB at tick 654"]), time=("Physical time", ["clocks, CPU load"]),
               see="local view", act="proposal", back="outcome", en="energy", no="the drive ranking is not passed to the choice"),
    "ru": dict(title="Один такт Поляриса", tag="схема, упрощено по коду",
               world=("Мир", ["32 узла, шесть источников", "один из двух кормов ядовит", "яд меняется незаметно"]),
               mem=("Память", ["дороги, корм, сборы"]), bel=("Убеждение", ["какой корм безопасен"]), cho=("Выбор", ["больше пользы за такт"]),
               agent="Граф агента", exe=("Исполнитель", ["выполняет действие", "ремонт раз в 4 запроса"]),
               body=("Тело", ["большое нативное состояние,", "около 60 МБ на такте 654"]), time=("Физическое время", ["часы, загрузка CPU"]),
               see="обзор", act="намерение", back="результат", en="энергия", no="рейтинг побуждений не передаётся в выбор"),
}


def architecture(lang):
    L = AR[lang]
    head = '<marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#8fd3ff"/></marker>'
    desc = (f'{L["title"]} ({L["tag"]}). {L["world"][0]} → {L["agent"]}: {L["mem"][0]}, {L["bel"][0]}, {L["cho"][0]} → {L["exe"][0]} → {L["world"][0]}. '
            f'{L["agent"]} → {L["body"][0]}: {L["en"]}. {L["time"][0]} → {L["body"][0]}. {L["no"]}.')

    def box(x, y, w, h, item, fill=PANEL, edge=LINE):
        return rect(x, y, w, h, fill, edge, 10) + text(x + 16, y + 28, item[0], 17, WHITE, 600) + lines(x + 16, y + 50, item[1], 13.5)

    def arrow(d, dash=False):
        return path(d, DIM if dash else ICE, 1.8, extra=' stroke-dasharray="4 5"' if dash else ' marker-end="url(#a)"')

    def cross(x, y):
        return circle(x, y, 9, INK, SILVER, 1.4) + path(f"M{x-4} {y-4}l8 8m0 -8l-8 8", SILVER, 1.6)

    body = text(28, 42, L["title"], 21, WHITE, 600) + text(852, 42, L["tag"], 13, DIM, anchor="end")
    body += box(24, 118, 224, 112, L["world"]) + rect(344, 72, 224, 268, "none", DEEP, 12) + text(360, 98, L["agent"], 14, ICE, 600)
    for i, k in enumerate(("mem", "bel", "cho")):
        body += box(356, 110 + i * 76, 200, 66, L[k], NIGHT)
    body += box(662, 118, 194, 94, L["exe"])
    body += arrow("M248 150H342") + text(296, 140, L["see"], 13, anchor="middle") + arrow("M568 165H660") + text(615, 155, L["act"], 13, anchor="middle")
    body += arrow("M790 212V368H136V232") + text(700, 360, L["back"], 13, anchor="middle")
    body += box(344, 408, 224, 92, L["body"]) + box(24, 408, 224, 70, L["time"]) + arrow("M248 443H342")
    body += arrow("M400 340V406") + text(392, 396, L["en"], 13, anchor="end")
    body += arrow("M512 408V342", True) + cross(512, 389) + lines(590, 432, wrap(L["no"], 32), 13.5)
    svg(f"architecture-{lang}.svg", 880, 524, L["title"], desc, body, defs=head)

    body = text(18, 38, L["title"], 19, WHITE, 600) + text(18, 60, L["tag"], 13, DIM)
    body += box(48, 80, 300, 112, L["world"]) + arrow("M198 192V236") + text(210, 219, L["see"], 13.5)
    body += rect(48, 238, 300, 262, "none", DEEP, 12) + text(64, 263, L["agent"], 14, ICE, 600)
    for i, k in enumerate(("mem", "bel", "cho")):
        body += box(60, 274 + i * 74, 276, 66, L[k], NIGHT)
    body += arrow("M280 500V544") + text(292, 527, L["act"], 13.5) + box(142, 546, 206, 94, L["exe"])
    body += arrow("M348 592H396V136H350") + f'<g transform="translate(415 372) rotate(90)">{text(0, 0, L["back"], 13.5, anchor="middle")}</g>'
    body += arrow("M84 500V684") + text(96, 600, L["en"], 13.5) + arrow("M24 684V400H46", True) + path("M24 684V712H46", DIM, 1.8, extra=' stroke-dasharray="4 5"') + cross(24, 560)
    body += box(48, 686, 300, 92, L["body"]) + arrow("M198 826V780") + box(48, 828, 300, 70, L["time"])
    body += cross(34, 926) + lines(54, 931, wrap(L["no"], 44), 13.5)
    svg(f"architecture-{lang}-narrow.svg", 440, 968, L["title"], desc, body, defs=head)


def wrap(s, width):
    rows = [""]
    for word in s.split():
        if len(rows[-1]) + len(word) + 1 > width:
            rows.append("")
        rows[-1] = (rows[-1] + " " + word).strip()
    return rows


if __name__ == "__main__":
    identity()
    for lang in ("en", "ru"):
        for draw in (hero, node9, trajectory, boundary, architecture):
            draw(lang)
