"""Rebuild every README figure from the crate's own output.

    python3 docs/figures/make_figures.py

Runs `cargo run --release --example proving_ground -- json` (about 15 s) and draws
the SVGs next to this file. Standard library only; svgkit.py is the drawing helper.
"""

import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from svgkit import (AXIS, GRID, INK, INK2, PANEL, SERIES, Svg, nice_ticks, seq)  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
out = subprocess.run(
    ["cargo", "run", "--quiet", "--release", "--example", "proving_ground", "--", "json"],
    cwd=ROOT, check=True, capture_output=True, text=True).stdout
D = json.loads(out)
coords = D["coords"]
n = len(coords)


def save(svg, name):
    svg.save(os.path.join(HERE, name))
    print("wrote", name)


# ---------------------------------------------------------------- 1. the loop
s = Svg(760, 270, "The ant colony loop",
        "Each iteration: every ant builds a tour with the random-proportional rule, "
        "then all trails evaporate by a factor 1 - rho, then ants deposit pheromone "
        "inversely proportional to tour length on every edge of their closed tour.")
s.box(24, 40, 220, 120, "1. Build tours", ["each ant starts at a city,", "picks the next city j with", "weight τ(i,j)^α · (1/d(i,j))^β"],
      accent=SERIES[0])
s.box(270, 40, 220, 120, "2. Evaporate", ["every trail shrinks:", "τ ← (1 − ρ) · τ", "old choices fade"], accent=SERIES[1])
s.box(516, 40, 220, 120, "3. Deposit", ["each tour adds Δτ = 1 / L", "to every edge it uses,", "the way home included"], accent=SERIES[2])
s.arrow(246, 100, 268, 100)
s.arrow(492, 100, 514, 100)
s.arrow(626, 162, 134, 162, curve=-70)
s.text(380, 252, "repeat: the pheromone matrix τ is the colony's shared memory", size=13, fill=INK2, anchor="middle")
s.text(24, 26, "One iteration of Ant System (TSPSolver)", size=13, weight=600)
save(s, "loop.svg")

# ------------------------------------------- 2. one decision, from real trails
snap = next(x for x in D["snapshots"] if x["iter"] == 5)
T = snap["trails"]


def options(i):
    c = []
    for j in range(n):
        if j != i:
            d = math.dist(coords[i], coords[j])
            c.append((T[i][j] * (1 / d) ** 3, j, T[i][j], d))
    c.sort(reverse=True)
    return c


def entropy(c):
    t = sum(x[0] for x in c)
    return -sum(x[0] / t * math.log(x[0] / t) for x in c if x[0] > 0)


i = max(range(n), key=lambda k: entropy(options(k)))
cand = options(i)
tot = sum(c[0] for c in cand)
top = cand[:6]
s = Svg(760, 330, "How one ant chooses its next city",
        f"Probabilities for an ant standing on city {i} after 5 iterations of Ant System "
        "on the 30-city example, alpha 1, beta 3. Bars show the six likeliest next cities.")
s.text(24, 30, f"An ant on city {i} after 5 iterations: where does it go next?", size=14, weight=600)
s.text(24, 50, f"p(j) = τ({i},j)^α · η({i},j)^β / Σ over unvisited k, with η = 1/distance, α = 1, β = 3", size=12, fill=INK2, mono=True)
x0, y0, bw = 250, 78, 420
for k, (w, j, tau, d) in enumerate(top):
    y = y0 + k * 36
    p = w / tot
    s.text(x0 - 12, y + 17, f"city {j}:  τ = {tau:.3f}, d = {d:.1f}", size=12, fill=INK2, anchor="end", mono=True)
    s.rect(x0, y + 4, max(2, bw * p), 20, fill=SERIES[0], rx=4)
    s.text(x0 + bw * p + 8, y + 19, f"{p * 100:.1f}%", size=12, fill=INK)
rest = 1 - sum(c[0] for c in top) / tot
s.text(x0, y0 + 6 * 36 + 18, f"the other {len(cand) - 6} cities share {rest * 100:.1f}%", size=12, fill=INK2)
save(s, "choice.svg")

# ------------------------------------------ 3. pheromone map, small multiples
W, H, pad = 180, 180, 16
s = Svg(4 * (W + pad) + pad, H + 96, "Pheromone trails as the colony learns",
        "Four snapshots of the 30-city example under Ant System. Edge darkness and width "
        "follow pheromone level relative to the strongest edge.")
s.text(pad, 26, "Pheromone on every edge (darker = more), Ant System, 30 ants per iteration", size=13, weight=600)
for k, sn in enumerate(D["snapshots"]):
    ox, oy = pad + k * (W + pad), 40
    s.rect(ox, oy, W, H, fill="#fbfcfd", stroke=GRID)
    Tm = sn["trails"]
    mx = max(Tm[a][b] for a in range(n) for b in range(n) if a != b)
    edges = sorted(((Tm[a][b] / mx, a, b) for a in range(n) for b in range(a + 1, n)))

    def P(c):
        return ox + 10 + c[0] / 100 * (W - 20), oy + 10 + (1 - c[1] / 100) * (H - 20)

    for t, a, b in edges:
        if t < 0.08:
            continue
        (xa, ya), (xb, yb) = P(coords[a]), P(coords[b])
        s.line(xa, ya, xb, yb, stroke=seq(t), sw=0.6 + 2.4 * t)
    for c in coords:
        x, y = P(c)
        s.circle(x, y, r=2.6, fill=INK, stroke="#fbfcfd", sw=1)
    s.text(ox + W / 2, oy + H + 20, f"after iteration {sn['iter']}", size=12, fill=INK2, anchor="middle")
s.text(pad, H + 86, "Edges below 8% of the strongest are hidden. Early trails are spread thin; by the end they sit on one tour.",
       size=11, fill=INK2)
save(s, "pheromone.svg")

# ---------------------------------------------------- 4. convergence curves
C = D["curves"]
iters = len(C["as"])
lo = min(D["reference"], min(min(v) for v in C.values())) - 5
hi = max(max(v) for v in C.values()) + 5
s = Svg(760, 380, "Best tour length by iteration",
        "Best-so-far tour length on the 30-city example for Ant System, ACS and MMAS, "
        "with nearest neighbour, nearest neighbour plus 2-opt and a 300-restart 2-opt reference as dashed lines.")
s.text(24, 28, "Best tour so far, 30 cities, 30 ants, one seed", size=14, weight=600)
m = s.frame(84, 56, 600, 320, (1, iters), (lo, hi), [1, 25, 50, 75, 100, 125, 150], nice_ticks(lo, hi, 5),
            xlabel="iteration", ylabel="tour length", yfmt=lambda v: f"{v:.0f}")
for name, key, col in (("Ant System", "as", SERIES[0]), ("ACS", "acs", SERIES[1]), ("MMAS", "mmas", SERIES[2])):
    pts = [m(k + 1, min(v, hi)) for k, v in enumerate(C[key])]
    s.poly(pts, stroke=col, sw=2)
    s.circle(*pts[-1], r=4, fill=col)
labels = [("Ant System", C["as"][-1], SERIES[0]), ("ACS", C["acs"][-1], SERIES[1]), ("MMAS", C["mmas"][-1], SERIES[2])]
for name, v, col in labels:
    pass
for name, v in (("nearest neighbour", D["nn"]), ("NN + 2-opt", D["two_opt"]), ("reference", D["reference"])):
    _, y = m(1, v)
    s.line(84, y, 600, y, stroke=INK2, dash="3 4")
# direct labels, right of the plot, spread to avoid overlap
rows = [(f"Ant System {C['as'][-1]:.1f}", C["as"][-1], SERIES[0]), (f"MMAS {C['mmas'][-1]:.1f}", C["mmas"][-1], SERIES[2]),
        (f"ACS {C['acs'][-1]:.1f}", C["acs"][-1], SERIES[1]), (f"nearest neighbour {D['nn']:.1f}", D["nn"], None),
        (f"NN + 2-opt {D['two_opt']:.1f}", D["two_opt"], None), (f"300× 2-opt {D['reference']:.1f}", D["reference"], None)]
rows.sort(key=lambda r: -r[1])
placed = []
for lab, v, col in rows:
    y = m(1, v)[1] + 4
    while any(abs(y - p) < 15 for p in placed):
        y += 15
    placed.append(y)
    if col:
        s.rect(610, y - 9, 10, 10, fill=col, rx=2)
    else:
        s.line(608, y - 4, 622, y - 4, stroke=INK2, dash="3 3")
    s.text(628, y, lab, size=11, fill=INK)
save(s, "convergence.svg")

# ------------------------------------------------------- 5. gap strip plot
G = D["gaps"]
s = Svg(760, 350, "Gap to the exact optimum on 30 small instances",
        "Each dot is one random 12-city instance; position is the percent above the Held-Karp optimum.")
s.text(24, 28, "How far from optimal? 30 random 12-city tours, exact optimum by Held-Karp", size=14, weight=600)
gmax = max(max(g["gaps"]) for g in G)
xt = nice_ticks(0, gmax, 6)
xt = xt if xt[-1] >= gmax else xt + [xt[-1] + (xt[1] - xt[0])]
m = s.frame(290, 50, 720, 290, (0, xt[-1]), (0, len(G)), xt, [], xlabel="% above optimal", xfmt=lambda v: f"{v:g}%")
for r, g in enumerate(G):
    y = m(0, len(G) - r - 0.5)[1]
    s.line(290, y, 720, y, stroke=GRID)
    zeros = sum(1 for v in g["gaps"] if v < 1e-6)
    s.text(280, y + 4, f"{g['name']}  ({zeros}/30 optimal)", size=12, fill=INK, anchor="end")
    seen = {}
    for v in sorted(g["gaps"]):
        key = round(v, 1)
        k = seen.get(key, 0)
        seen[key] = k + 1
        x = m(v, 0)[0]
        col = SERIES[0] if r < 4 else INK2
        s.circle(x, y - 8 + (k % 5) * 4 if v < 1e-6 else y, r=4, fill=col, stroke="#ffffff", sw=1.5)
s.text(24, 338, "Blue rows are this crate's solvers (50 iterations); grey rows are plain baselines written in the example.",
       size=11, fill=INK2)
save(s, "gap.svg")
