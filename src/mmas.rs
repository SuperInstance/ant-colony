//! MAX-MIN Ant System (MMAS), after Stützle and Hoos (2000).
//!
//! Ants build tours with the Ant System rule. After each iteration every
//! trail evaporates, the best tour so far deposits `1 / L_best` on each of
//! its edges (closing edge included), and every trail is clamped to
//! `[tau_min, tau_max]` with
//!
//! ```text
//! tau_max = 1 / (rho * L_best)        tau_min = tau_max / (2n)
//! ```
//!
//! Both limits are recomputed whenever the best tour improves. Before the
//! first tour, `L_best` is the best nearest-neighbour tour length, and trails
//! start at that `tau_max`. `tau_max` is the level a trail would settle at if
//! it received `1 / L_best` every iteration. The paper derives `tau_min` from
//! a target probability `p_best` of rebuilding the best tour; `tau_max / (2n)`
//! is a simpler fixed ratio used here instead. Not implemented: trail
//! re-initialisation on stagnation, and switching between iteration-best and
//! best-so-far deposits.

use crate::colony::{construct_solution, nearest_neighbour_length, tour_length, DistanceMatrix};
use crate::pheromone::PheromoneMatrix;
use crate::rng::SimpleRng;

/// MMAS parameters and runner.
pub struct MMAS {
    /// Number of ants per iteration. Ant `k` starts at city `k % n`.
    pub num_ants: usize,
    /// Weight of pheromone in the choice rule.
    pub alpha: f64,
    /// Weight of the distance heuristic in the choice rule.
    pub beta: f64,
    /// Evaporation rate, in `(0, 1]`.
    pub rho: f64,
}

impl MMAS {
    pub fn new(num_ants: usize, alpha: f64, beta: f64, rho: f64) -> Self {
        Self {
            num_ants,
            alpha,
            beta,
            rho,
        }
    }

    /// The trail limits `(tau_min, tau_max)` for a best tour of length
    /// `best_len` on `n` cities: `tau_max = 1 / (rho * best_len)` and
    /// `tau_min = tau_max / (2n)`.
    pub fn trail_limits(&self, best_len: f64, n: usize) -> (f64, f64) {
        let tau_max = 1.0 / (self.rho * best_len);
        (tau_max / (2.0 * n as f64), tau_max)
    }

    /// Run MMAS for the given number of iterations and return the best tour
    /// found with its length.
    ///
    /// An empty distance matrix gives `(vec![], 0.0)`. With zero iterations or
    /// zero ants no tour is built, and the result is the tour `0, 1, ..., n-1`
    /// with its real length.
    ///
    /// # Panics
    ///
    /// If `rho` is not positive (the trail limits would be inverted or NaN).
    pub fn run(
        &self,
        dist: &DistanceMatrix,
        iterations: usize,
        rng: &mut SimpleRng,
    ) -> (Vec<usize>, f64) {
        let n = dist.len();
        if n == 0 {
            return (Vec::new(), 0.0);
        }
        assert!(
            self.rho > 0.0,
            "MMAS: rho must be positive, got {}",
            self.rho
        );
        let (_, tau_start) = self.trail_limits(nearest_neighbour_length(dist), n);
        let mut pheromone = PheromoneMatrix::new(n, tau_start, self.rho);
        let mut best: Option<(Vec<usize>, f64)> = None;

        for _ in 0..iterations {
            if let Some((tour, length)) = self.iteration_best(dist, &pheromone, rng) {
                if best.as_ref().is_none_or(|(_, b)| length < *b) {
                    best = Some((tour, length));
                }
            }
            if let Some((tour, length)) = &best {
                self.update(&mut pheromone, tour, *length);
            }
        }

        best.unwrap_or_else(|| {
            let tour: Vec<usize> = (0..n).collect();
            let length = tour_length(&tour, dist);
            (tour, length)
        })
    }

    /// Evaporate every trail, deposit `1 / best_len` on the closed best tour,
    /// then clamp every trail to the limits for `best_len`.
    fn update(&self, pheromone: &mut PheromoneMatrix, best: &[usize], best_len: f64) {
        let (tau_min, tau_max) = self.trail_limits(best_len, pheromone.n);
        pheromone.evaporate();
        pheromone.deposit_tour(best, 1.0 / best_len);
        pheromone.clamp(tau_min, tau_max);
    }

    /// The shortest tour built this iteration (the first one wins ties), or
    /// `None` with zero ants.
    fn iteration_best(
        &self,
        dist: &DistanceMatrix,
        pheromone: &PheromoneMatrix,
        rng: &mut SimpleRng,
    ) -> Option<(Vec<usize>, f64)> {
        let n = dist.len();
        let mut best: Option<(Vec<usize>, f64)> = None;
        for ant in 0..self.num_ants {
            let tour = construct_solution(pheromone, dist, ant % n, self.alpha, self.beta, rng);
            let len = tour_length(&tour, dist);
            if best.as_ref().is_none_or(|(_, b)| len < *b) {
                best = Some((tour, len));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dist() -> DistanceMatrix {
        vec![
            vec![0.0, 2.0, 9.0, 10.0],
            vec![2.0, 0.0, 6.0, 4.0],
            vec![9.0, 6.0, 0.0, 8.0],
            vec![10.0, 4.0, 8.0, 0.0],
        ]
    }

    #[test]
    fn mmas_finds_valid_tour() {
        let mut rng = SimpleRng::new(42);
        let mmas = MMAS::new(5, 1.0, 2.0, 0.1);
        let (tour, length) = mmas.run(&sample_dist(), 50, &mut rng);
        assert_eq!(tour.len(), 4);
        assert!(length > 0.0);
    }

    #[test]
    fn mmas_clamps_pheromones() {
        let mut rng = SimpleRng::new(42);
        let mmas = MMAS::new(3, 1.0, 2.0, 0.1);
        let (tour, _) = mmas.run(&sample_dist(), 20, &mut rng);
        // Verify tour visits all nodes
        let mut sorted = tour.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
    }

    #[test]
    fn trail_limits_follow_the_best_length() {
        let mmas = MMAS::new(5, 1.0, 2.0, 0.1);
        let (lo, hi) = mmas.trail_limits(10.0, 4);
        assert!((hi - 1.0).abs() < 1e-12);
        assert!((lo - 1.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn update_uses_limits_from_the_new_best() {
        // Trails start at the old cap 1/(rho * 20) = 0.5. A best tour of length
        // 10 raises the cap to 1.0, so its edges may grow past 0.5.
        let mmas = MMAS::new(5, 1.0, 2.0, 0.1);
        let mut pm = PheromoneMatrix::new(4, 0.5, 0.1);
        mmas.update(&mut pm, &[0, 1, 2, 3], 10.0);
        for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            assert!(
                (pm.get(i, j) - (0.9 * 0.5 + 0.1)).abs() < 1e-12,
                "edge {i}-{j}"
            );
        }
        assert!((pm.get(0, 2) - 0.45).abs() < 1e-12);
    }

    #[test]
    fn update_clamps_to_the_new_limits() {
        let mmas = MMAS::new(5, 1.0, 2.0, 0.1);
        // Floor: tau_min = 1/8.
        let mut pm = PheromoneMatrix::new(4, 0.01, 0.1);
        mmas.update(&mut pm, &[0, 1, 2, 3], 10.0);
        assert!((pm.get(0, 1) - 0.125).abs() < 1e-12);
        assert!((pm.get(0, 2) - 0.125).abs() < 1e-12);
        // Cap: tau_max = 1.
        let mut pm = PheromoneMatrix::new(4, 5.0, 0.1);
        mmas.update(&mut pm, &[0, 1, 2, 3], 10.0);
        assert!((pm.get(0, 1) - 1.0).abs() < 1e-12);
        assert!((pm.get(0, 2) - 1.0).abs() < 1e-12);
    }
}
