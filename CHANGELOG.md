# Changelog

All notable changes to this crate. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, a minor bump (0.1 to 0.2) may change behaviour.

## 0.2.0 (unreleased, not published on crates.io)

The solvers now do what their papers describe. The public API is unchanged except for two
additions, but every solver returns different tours and lengths for the same seed than 0.1.0
did. See the README's "How good is it?" section for the new measurements.

### Added

- `PheromoneMatrix::deposit_tour`: deposits on every edge of a closed tour, including the
  edge from the last city back to the first (the edges `tour_length` counts).
- `MMAS::trail_limits(best_len, n)`: the `(tau_min, tau_max)` pair MMAS uses.

### Changed

- **ACS uses q0.** The pseudo-random proportional rule of Dorigo and Gambardella (1997): with
  probability q0 an ant takes the city with the largest `tau^alpha * eta^beta`, otherwise it
  samples as in Ant System. In 0.1.0, q0 was stored but never read.
- **ACS local update is applied step by step.** Ants move in lockstep and each edge is
  updated the moment an ant crosses it; the closing edge is updated when the ants return
  to their start cities. In 0.1.0 it was applied after each whole tour and skipped the
  closing edge.
- **ACS global update touches only the best tour.** `tau <- (1 - rho) * tau + rho / L_best`
  on the best-so-far tour's edges, closing edge included; no other edge evaporates. In
  0.1.0 every edge evaporated.
- **MMAS trail limits follow the best tour.** `tau_max = 1 / (rho * L_best)` and
  `tau_min = tau_max / (2n)`, recomputed whenever the best tour improves, with trails
  clamped after each update. In 0.1.0 both limits were fixed from the nearest-neighbour
  tour at the start.
- **All solvers deposit on closed tours** (Ant System, its elitist ants, ACS and MMAS), so
  the closing edge of every tour is reinforced. `PheromoneMatrix::deposit` is unchanged and
  is documented as the open-path variant.
- **Edge cases.** An empty distance matrix returns `(vec![], 0.0)` from all three solvers
  instead of panicking. ACS and MMAS with zero iterations or zero ants return the tour
  `0..n` with its real length instead of `f64::MAX`.
- `MMAS::run` panics with a clear message if `rho <= 0`. In 0.1.0 a negative `rho` panicked
  inside `f64::clamp` and `rho = 0` set every trail to infinity.
- The nearest-neighbour length used by ACS and MMAS no longer panics on NaN distances.
- `Cargo.toml`: removed the `homepage` field, which duplicated `repository`.

## 0.1.0

First version.
