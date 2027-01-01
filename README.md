# ant-colony

Ant colony optimization in Rust, with no dependencies: Ant System (with optional
elitist ants), Ant Colony System, and MAX-MIN Ant System, all aimed at the
travelling salesman problem.

![One iteration of Ant System: build tours, evaporate, deposit](docs/figures/loop.svg)

**What it is for.** You have places to visit (or jobs to order, or steps to sequence),
a cost for going from any one to any other, and you want a short closed route.
Trying every route is hopeless beyond a dozen or so stops. Ant colony optimization
finds good routes by letting many simple random walkers share one memory of which
steps paid off. On the small problems measured below, all three solvers land within
0.3% of the true optimum on average, and MMAS within 0.01%.

**What it is not.** It is a heuristic: it gives no proof that its answer is optimal,
and this version has no local search, so for larger tours a plain 2-opt pass is a
strong competitor. [What this version does and does not do](#what-this-version-does-and-does-not-do)
lists where each solver differs from its paper.

## Quick start

Version 0.2.0 is not published on crates.io, so depend on the repository:

```toml
[dependencies]
ant-colony = { git = "https://github.com/SuperInstance/ant-colony" }
```

```rust
use ant_colony::tsp::build_distance_matrix;
use ant_colony::{SimpleRng, TSPSolver, ACS, MMAS};

// Twelve cities on a 100 x 100 square, placed by the crate's own seeded RNG.
let mut rng = SimpleRng::new(7);
let coords: Vec<(f64, f64)> = (0..12)
    .map(|_| (rng.gen_f64() * 100.0, rng.gen_f64() * 100.0))
    .collect();
let dist = build_distance_matrix(&coords);

// Ant System: 12 ants, alpha 1, beta 3, rho 0.1, 100 iterations, 2 elitist ants.
let (tour, len) = TSPSolver::new(12, 1.0, 3.0, 0.1, 100)
    .with_elitism(2)
    .solve(&dist, &mut SimpleRng::new(42));

// The other two solvers take the iteration count in `run`.
let (_, len_acs) = ACS::new(12, 1.0, 3.0, 0.1, 0.9, 0.1).run(&dist, 100, &mut SimpleRng::new(42));
let (_, len_mmas) = MMAS::new(12, 1.0, 3.0, 0.1).run(&dist, 100, &mut SimpleRng::new(42));
```

`cargo run --release --example quick_start` runs exactly this and prints:

```text
Ant System   length  336.185  tour [9, 6, 5, 3, 2, 7, 11, 8, 1, 10, 4, 0]
ACS          length  336.185  tour [5, 3, 2, 7, 11, 8, 1, 10, 4, 0, 9, 6]
MMAS         length  336.185  tour [9, 6, 5, 3, 2, 7, 11, 8, 1, 10, 4, 0]
```

All three find the same closed route (ACS just starts it at another city). Everything
is deterministic: the same seed gives the same tour on every machine.

## The idea, from ants to equations

### The intuition

Real ants find short paths without a map. Each ant lays a chemical trail
(pheromone) as it walks and prefers to follow stronger trails. Ants on a shorter
path get back sooner, so that path collects pheromone faster, so more ants take it.
Trails also evaporate, so a path nobody uses fades away. Goss, Aron, Deneubourg and
Pasteels showed this with Argentine ants and a two-branch bridge in 1989: the colony
settles on the shorter branch. No ant compares the branches; the comparison happens
in the shared trail.

Ant colony optimization (Dorigo, Maniezzo and Colorni, 1991 and 1996) turns this into
an algorithm. The "trail" is a number τ(i, j) on every edge between cities i and j.
Each iteration has three steps.

### Step 1: each ant builds a tour

An ant at city i chooses the next city j among those it has not visited yet, with
probability

```text
             τ(i,j)^α · η(i,j)^β
p(i → j) = ───────────────────────────────────      η(i,j) = 1 / d(i,j)
            Σ over unvisited k of τ(i,k)^α · η(i,k)^β
```

Two forces pull on the choice. The **pheromone** τ is what the colony has learned:
edges that were part of short tours before. The **heuristic** η is greedy common
sense: nearby cities are attractive. The exponents set the balance. With β = 0 the
ants ignore distance; with α = 0 they ignore each other and you have a randomized
nearest-neighbour search. This is `colony::construct_solution`, and the crate draws
from the distribution by roulette-wheel selection.

![Probabilities for one ant's next step](docs/figures/choice.svg)

The figure is one real decision from the 30-city example below: the probabilities an
ant sees after five iterations. The nearest city is not always the favourite, because
pheromone from earlier tours tilts the odds.

### Step 2: evaporation

Every trail shrinks by a fixed fraction ρ (`PheromoneMatrix::evaporate`):

```text
τ(i,j) ← (1 − ρ) · τ(i,j)
```

This is exponential forgetting. A trail that stops being reinforced halves every
ln 2 / −ln(1 − ρ) iterations, which is about 6.6 iterations at ρ = 0.1. Small ρ means
a long memory and slow, careful learning; large ρ means the colony forgets quickly and
can chase noise.

### Step 3: deposit

Each ant adds pheromone to the edges of its own tour, in proportion to how good the
tour was (`PheromoneMatrix::deposit_tour`). A tour is closed, so this includes the
edge from the last city back to the first, the same edges `tour_length` counts:

```text
τ(i,j) ← τ(i,j) + Σ over ants whose tour uses (i,j) of 1 / L(tour)
```

Short tours add more. Over many iterations, edges that keep appearing in short tours
build up, and the colony's choices concentrate on them.

![Pheromone at iterations 1, 5, 25 and 150](docs/figures/pheromone.svg)

### Why it settles: the fixed point

Suppose one edge receives the same deposit D every iteration. With evaporate-then-deposit,
its trail follows τ ← (1 − ρ)τ + D, which converges geometrically to

```text
τ* = D / ρ
```

whatever it started at. So in the long run the trail on an edge is a running average of
how much good tours use it, scaled by 1/ρ. This one line explains the MAX-MIN bound below:
if the best ant deposits 1/L_best on each of its edges every iteration, no trail can
settle above 1/(ρ · L_best). The same algebra covers ACS's two updates, which have the
form τ ← (1 − c)τ + c·x and so pull a trail geometrically toward x: the global update
pulls best-tour edges toward 1/L_best, and the local update pulls each edge an ant has
just crossed toward τ₀. (Proven: subtract x from both sides; the gap shrinks by the
factor 1 − c each time.)

### Three ways to run a colony

| Solver | Who deposits | Extra rule | Source |
|---|---|---|---|
| `TSPSolver` (Ant System) | every ant, 1/L | optional elitism: the best tour so far gets e/L_best more | Dorigo, Maniezzo, Colorni 1996 |
| `ACS` (Ant Colony System) | only the best tour so far, and only its edges evaporate: τ ← (1 − ρ)τ + ρ/L_best | pseudo-random proportional choice (below); local update: each edge is pulled toward τ₀ = 1/(n · L_nn) the moment an ant crosses it, so the ants behind it are nudged elsewhere | Dorigo and Gambardella 1997 |
| `MMAS` (MAX-MIN Ant System) | only the best tour so far, 1/L_best | every trail is clamped to [τ_min, τ_max] after each update, τ_max = 1/(ρ · L_best) and τ_min = τ_max/(2n), both recomputed when the best tour improves; trails start at τ_max, so early search is wide | Stützle and Hoos 2000, with a simpler τ_min |

Here L_nn is the length of the best nearest-neighbour tour. ACS uses it for τ₀; MMAS uses
it as L_best before any ant has built a tour, to set the starting trail level.

**How ACS chooses.** At every step an ACS ant draws q uniformly from [0, 1):

```text
j = the unvisited k with the largest τ(i,k)^α · η(i,k)^β     if q < q0   (exploit)
j drawn from p(i → ·) above                                  otherwise   (explore)
```

With q0 = 0.9, nine steps in ten are greedy on average with respect to what the colony has learned.
The local update is what keeps this from collapsing onto one tour: an edge gets less
attractive each time an ant uses it. ACS ants move in lockstep (every ant takes its first
step, then every ant its second, and so on), so the local update affects the other ants
of the same iteration. This is `ACS::run`; the Ant System rule stays in
`colony::construct_solution`.

**Why the bounds matter.** In plain Ant System, an edge that falls out of favour decays
toward zero, and with it the chance of ever trying a route that uses it. The colony can
lock onto one good-but-not-best tour and stop learning; this is called stagnation. MMAS
keeps every trail at least τ_min > 0, so every possible next step keeps a chance bounded
away from zero. Stützle and Dorigo (2002) proved that for ACO algorithms with such a
lower bound, the probability of having found an optimal tour at least once tends to 1 as
the run goes on. That is a weak guarantee (it says nothing about how long it takes, or
about how good the tours are meanwhile), but plain Ant System does not have it. Here
τ_min = 1/(2n · ρ · L_best) is recomputed as the best tour improves, but L_best only ever
shrinks, so τ_min only grows and never falls below its value after the first iteration: the
lower bound the proof needs holds (read from the code).

On the 30-city example, with α 1 and β 3, none of the three is stuck within 150
iterations. MMAS makes its last improvement at iteration 65 (491.92, 0.27% above the
reference tour below), ACS at iteration 123 (493.07) and Ant System at iteration 135
(493.62). Run to 300 iterations, Ant System keeps improving, to 492.37 at iteration
271, and its 30 ants are still walking 30 different tours at the end. Stagnation shows
when pheromone outweighs distance: with α 3 and β 1, Ant System's best tour stops
improving at iteration 15 (508.11), and by iteration 300 all 30 ants walk that same tour.

![Best tour length by iteration for the three solvers](docs/figures/convergence.svg)

## How good is it? Measured, not claimed

Every number here is printed by `cargo run --release --example proving_ground`, which
uses only the crate's public API plus two plain baselines written in the example
(nearest neighbour, and nearest neighbour followed by 2-opt) and Held-Karp dynamic
programming for the exact optimum.

**Small instances against the true optimum.** 30 random 12-city instances; ACO settings
α 1, β 3, ρ 0.1, 10 ants, 50 iterations, one seed each:

| Method | Mean gap to optimum | Optimal on | Worst gap |
|---|---|---|---|
| Ant System | 0.27% | 24 of 30 | 3.85% |
| Ant System + 2 elitist | 0.04% | 27 of 30 | 0.79% |
| ACS | 0.04% | 28 of 30 | 1.13% |
| MMAS | 0.01% | 29 of 30 | 0.20% |
| nearest neighbour | 1.98% | 9 of 30 | 6.49% |
| nearest neighbour + 2-opt | 0.47% | 22 of 30 | 3.68% |

![Gap to the optimum on each of the 30 instances](docs/figures/gap.svg)

**One 30-city instance** (seed 2026), 30 ants, 150 iterations. Held-Karp cannot reach the
exact optimum at this size, so the reference is the best of 300 random-restart 2-opt runs,
which is a good tour but not a proven optimum:

| Method | Tour length | After iteration 10 |
|---|---|---|
| Ant System | 493.62 | 542.84 |
| ACS | 493.07 | 503.08 |
| MMAS | 491.92 | 571.02 |
| nearest neighbour | 515.31 | n/a |
| nearest neighbour + 2-opt | 492.46 | n/a |
| best of 300 random-restart 2-opt (reference) | 490.61 | n/a |

What to take from this: on small problems all three solvers are close to optimal and
beat the greedy baselines; MMAS missed the optimum once in 30, by 0.20%. At 30 cities a
single 2-opt pass (492.46) already beats Ant System and ACS, which is why mature ACO codes
(Dorigo and Stützle 2004, chapter 3) add local search to each ant's tour. This crate does
not, yet. These are one seed per instance, so differences of a few hundredths of a percent
between solvers are within noise.

## When to reach for it

- **Small to medium routing and ordering problems** (tens to a few hundred stops) where
  "very good, quickly, with no dependencies" beats "provably optimal, eventually".
- **Costs that change over time.** If you drive the loop yourself with `construct_solution`,
  `evaporate` and `deposit`, the pheromone matrix keeps what it learned between calls, so a
  colony can follow a slowly changing cost matrix instead of starting over. Use
  `deposit_tour` for closed tours and `deposit` for open paths.
- **Teaching and experimentation.** The library is about 1,000 lines including its unit tests, with every
  step visible, and the public `PheromoneMatrix` lets you watch the colony learn. The
  pheromone figure above was drawn that way, and the example checks that its hand-written
  loop gives exactly the result of `TSPSolver::solve`.

**Look elsewhere** if you need a proven optimum (an exact solver such as Concorde), very
large Euclidean instances (Lin-Kernighan style heuristics such as LKH), or an open path
(this crate always returns to the start).

**Cost.** Each ant step looks at every unvisited city, so one tour costs O(n²) and one
iteration with m ants costs O(m · n²). The pheromone and distance matrices take O(n²)
memory, and ACS's lockstep construction keeps O(m · n) of per-ant state. There are no
candidate lists.

## What this version does and does not do

Checked against the code of version 0.2.0 by its tests (`cargo test`) and by the
proving-ground example. Version 0.1.0 differed in five ways, all fixed here; the
[changelog](CHANGELOG.md) lists them.

1. **ACS follows Dorigo and Gambardella (1997)** in its choice rule (q0 is used: the
   example checks that q0 = 0.0 and q0 = 0.9 give different runs, and a test checks that
   with q0 = 1 a lone ant's first tour is the nearest-neighbour tour), its local update
   (applied at each step, ants in lockstep, the closing edge updated when the ants return;
   a test checks the lockstep order), and its global update
   (only the best-so-far tour's edges, τ ← (1 − ρ)τ + ρ/L_best). It differs from the paper
   in three small ways: it keeps the exponent α (set α = 1 for the paper's rule), ants move
   in a fixed order within each step rather than truly at once, and there are no candidate
   lists.
2. **Every solver reinforces whole closed tours**, including the edge from the last city
   back to the first, through `PheromoneMatrix::deposit_tour`. `deposit` is unchanged and
   is for open paths; it skips that edge by design.
3. **MMAS bounds follow the best tour:** τ_max = 1/(ρ · L_best) and τ_min = τ_max/(2n),
   recomputed whenever the best tour improves, with every trail clamped after each update.
   Stützle and Hoos derive τ_min from a target probability p_best instead; the fixed ratio
   1/(2n) is a simplification. Not implemented: re-initialising trails on stagnation,
   pheromone smoothing, and alternating iteration-best with best-so-far deposits (only the
   best-so-far tour deposits).
4. **No local search.** No solver runs 2-opt or similar on the ants' tours. Mature ACO
   codes do, and at 30 cities a single 2-opt pass already beats Ant System and ACS here.
5. **Edge cases.** An empty distance matrix gives `(vec![], 0.0)` from all three solvers.
   With zero iterations or zero ants, every solver returns the tour `0, 1, ..., n-1` with
   its real length. One- and two-city problems work; a two-city tour uses its one edge
   twice, and `tour_length` and `deposit_tour` both count it twice.
6. **Parameters are not validated,** except that `MMAS::run` panics if ρ ≤ 0 (its trail
   limits would be meaningless). Use ρ in (0, 1], q0 and φ in [0, 1], and finite,
   non-negative distances; a zero distance is given η = 10¹⁰.

## Reproduce the numbers and figures

```sh
cargo test                                        # 37 tests
cargo run --release --example quick_start         # the quick start above
cargo run --release --example proving_ground      # every number in this README (about 20 s)
python3 docs/figures/make_figures.py              # redraw every figure from the same run
```

The figure script needs only the Python standard library; `docs/figures/svgkit.py` draws the SVGs.

## References

Cited from memory, not re-checked against the papers.

- S. Goss, S. Aron, J.-L. Deneubourg, J. M. Pasteels. Self-organized shortcuts in the Argentine ant. *Naturwissenschaften* 76, 579–581, 1989.
- M. Dorigo, V. Maniezzo, A. Colorni. Ant System: optimization by a colony of cooperating agents. *IEEE Trans. Systems, Man, and Cybernetics B* 26(1), 29–41, 1996.
- M. Dorigo, L. M. Gambardella. Ant Colony System: a cooperative learning approach to the traveling salesman problem. *IEEE Trans. Evolutionary Computation* 1(1), 53–66, 1997.
- T. Stützle, H. H. Hoos. MAX–MIN Ant System. *Future Generation Computer Systems* 16(8), 889–914, 2000.
- W. J. Gutjahr. A graph-based Ant System and its convergence. *Future Generation Computer Systems* 16(8), 873–888, 2000.
- T. Stützle, M. Dorigo. A short convergence proof for a class of ant colony optimization algorithms. *IEEE Trans. Evolutionary Computation* 6(4), 358–365, 2002.
- M. Dorigo, T. Stützle. *Ant Colony Optimization*. MIT Press, 2004.
- M. Held, R. M. Karp. A dynamic programming approach to sequencing problems. *J. SIAM* 10(1), 196–210, 1962.

## License

MIT

## Proving ground

Measured in a cloud session, 2027-01-01, version 0.2.0: `cargo test`, 37 passed;
`cargo clippy --all-targets -- -D warnings` clean; both examples print what this README shows.

Earlier, for version 0.1.0, on the ProArt proving ground, 2026-12-29: cargo test
(CARGO_BUILD_JOBS=2), 20 passed, 0 failed; cargo clippy --all-targets, rc=0, 0 warning lines.
