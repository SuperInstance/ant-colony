//! Ant Colony System (ACS), after Dorigo and Gambardella (1997).
//!
//! Three things set ACS apart from Ant System:
//!
//! 1. **Pseudo-random proportional rule.** At each step an ant draws `q`
//!    uniformly from `[0, 1)`. If `q < q0` it takes the city with the largest
//!    `tau^alpha * eta^beta` outright (exploitation); otherwise it samples
//!    from the Ant System distribution (biased exploration).
//! 2. **Local update.** Right after an ant crosses edge `(i, j)`, that edge is
//!    pulled back toward the initial level: `tau <- (1 - phi) * tau + phi * tau0`,
//!    with `tau0 = 1 / (n * L_nn)` and `L_nn` the best nearest-neighbour tour
//!    length. All ants move in lockstep, one step each in turn, so an ant sees
//!    the local updates of the ants that moved before it in the same step.
//!    The closing edge back to the start city is updated when the ants return.
//! 3. **Global update.** After all ants finish, only the edges of the best tour
//!    so far evaporate and receive deposit:
//!    `tau <- (1 - rho) * tau + rho / L_best`. No other edge evaporates.

use crate::colony::{argmax, candidate_weights, nearest_neighbour_length, roulette};
use crate::colony::{tour_length, DistanceMatrix};
use crate::pheromone::{tour_edges, PheromoneMatrix};
use crate::rng::SimpleRng;

/// ACS parameters and runner.
pub struct ACS {
    /// Number of ants per iteration. Ant `k` starts at city `k % n`.
    pub num_ants: usize,
    /// Weight of pheromone in the choice rule.
    pub alpha: f64,
    /// Weight of the distance heuristic in the choice rule.
    pub beta: f64,
    /// Global evaporation rate, in `(0, 1]`; applies only to best-tour edges.
    pub rho: f64,
    /// Probability of taking the best-looking step outright, in `[0, 1]`.
    /// `0` always samples (as in Ant System); `1` is always greedy.
    pub q0: f64,
    /// Local pheromone decay toward `tau0`, in `[0, 1]`.
    pub phi: f64,
}

impl ACS {
    pub fn new(num_ants: usize, alpha: f64, beta: f64, rho: f64, q0: f64, phi: f64) -> Self {
        Self {
            num_ants,
            alpha,
            beta,
            rho,
            q0,
            phi,
        }
    }

    /// Run ACS for the given number of iterations and return the best tour
    /// found with its length.
    ///
    /// An empty distance matrix gives `(vec![], 0.0)`. With zero iterations or
    /// zero ants no tour is built, and the result is the tour `0, 1, ..., n-1`
    /// with its real length.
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
        let tau0 = 1.0 / (n as f64 * nearest_neighbour_length(dist));
        let mut pheromone = PheromoneMatrix::new(n, tau0, self.rho);
        let mut best: Option<(Vec<usize>, f64)> = None;

        for _ in 0..iterations {
            for tour in self.construct_tours(&mut pheromone, dist, tau0, rng) {
                let length = tour_length(&tour, dist);
                if best.as_ref().is_none_or(|(_, b)| length < *b) {
                    best = Some((tour, length));
                }
            }
            if let Some((tour, length)) = &best {
                self.global_update(&mut pheromone, tour, *length);
            }
        }

        best.unwrap_or_else(|| {
            let tour: Vec<usize> = (0..n).collect();
            let length = tour_length(&tour, dist);
            (tour, length)
        })
    }

    /// Build one tour per ant, all ants moving in lockstep: in each of the
    /// `n - 1` steps, ant 0 moves, then ant 1, and so on, each applying the
    /// local update to the edge it just crossed. Finally every ant returns to
    /// its start city, updating its closing edge.
    fn construct_tours(
        &self,
        pheromone: &mut PheromoneMatrix,
        dist: &DistanceMatrix,
        tau0: f64,
        rng: &mut SimpleRng,
    ) -> Vec<Vec<usize>> {
        let n = pheromone.n;
        let mut tours: Vec<Vec<usize>> = (0..self.num_ants)
            .map(|ant| {
                let mut t = Vec::with_capacity(n);
                t.push(ant % n);
                t
            })
            .collect();
        let mut visited: Vec<Vec<bool>> = tours
            .iter()
            .map(|t| {
                let mut v = vec![false; n];
                v[t[0]] = true;
                v
            })
            .collect();

        for _ in 1..n {
            for (tour, seen) in tours.iter_mut().zip(visited.iter_mut()) {
                let current = *tour.last().unwrap();
                let next = self.choose_next(pheromone, dist, current, seen, rng);
                seen[next] = true;
                tour.push(next);
                self.local_update(pheromone, current, next, tau0);
            }
        }
        if n > 1 {
            for tour in &tours {
                self.local_update(pheromone, tour[n - 1], tour[0], tau0);
            }
        }
        tours
    }

    /// The pseudo-random proportional rule. Draws `q`; if `q < q0` returns the
    /// argmax of `tau^alpha * eta^beta`, otherwise draws again for a
    /// roulette-wheel choice. There is always at least one unvisited city when
    /// this is called.
    fn choose_next(
        &self,
        pheromone: &PheromoneMatrix,
        dist: &DistanceMatrix,
        current: usize,
        visited: &[bool],
        rng: &mut SimpleRng,
    ) -> usize {
        let (probs, total) =
            candidate_weights(pheromone, dist, current, visited, self.alpha, self.beta);
        if rng.gen_f64() < self.q0 {
            argmax(&probs)
        } else {
            roulette(&probs, total, rng)
        }
    }

    /// `tau(i,j) <- (1 - phi) * tau(i,j) + phi * tau0`, symmetric.
    fn local_update(&self, pheromone: &mut PheromoneMatrix, i: usize, j: usize, tau0: f64) {
        let old = pheromone.get(i, j);
        pheromone.set(i, j, (1.0 - self.phi) * old + self.phi * tau0);
    }

    /// `tau(i,j) <- (1 - rho) * tau(i,j) + rho * (1 / L_best)` on each edge of
    /// the best tour, closing edge included. Other edges are untouched.
    fn global_update(&self, pheromone: &mut PheromoneMatrix, best: &[usize], best_len: f64) {
        let delta = 1.0 / best_len;
        for (i, j) in tour_edges(best) {
            let old = pheromone.get(i, j);
            pheromone.set(i, j, (1.0 - self.rho) * old + self.rho * delta);
        }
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
    fn acs_finds_valid_tour() {
        let mut rng = SimpleRng::new(42);
        let acs = ACS::new(5, 1.0, 2.0, 0.1, 0.9, 0.1);
        let (tour, length) = acs.run(&sample_dist(), 50, &mut rng);
        assert_eq!(tour.len(), 4);
        assert!(length > 0.0);
    }

    #[test]
    fn acs_improves_over_iterations() {
        let mut rng = SimpleRng::new(42);
        let acs = ACS::new(5, 1.0, 2.0, 0.1, 0.9, 0.1);
        let (_, len1) = acs.run(&sample_dist(), 10, &mut rng);
        let mut rng2 = SimpleRng::new(42);
        let (_, len2) = acs.run(&sample_dist(), 100, &mut rng2);
        // More iterations should generally do at least as well
        assert!(len2 <= len1 * 1.5, "len2={}, len1={}", len2, len1);
    }

    fn line4() -> DistanceMatrix {
        crate::tsp::build_distance_matrix(&[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])
    }

    #[test]
    fn ants_move_in_lockstep_and_see_each_others_local_updates() {
        // Four cities on a line. q0 = 1 (always greedy) and phi = 1 (a local
        // update sets the edge to tau0), with tau0 tiny: an edge one ant has
        // just crossed is effectively closed to the ants that move after it.
        // In lockstep, ant 0's second step sees ant 1's first step (edge 1-2
        // closed), so ant 0 goes 0 -> 1 -> 3 -> 2. Had ant 0 built its whole
        // tour first it would have gone 0 -> 1 -> 2 -> 3.
        let d = line4();
        let acs = ACS::new(2, 1.0, 1.0, 0.1, 1.0, 1.0);
        let mut pm = PheromoneMatrix::new(4, 1.0, 0.1);
        let tau0 = 1e-9;
        let tours = acs.construct_tours(&mut pm, &d, tau0, &mut SimpleRng::new(1));
        assert_eq!(tours, vec![vec![0, 1, 3, 2], vec![1, 2, 3, 0]]);
        // Every edge was crossed by some ant (closing edges included).
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    assert_eq!(pm.get(i, j), tau0, "edge {i}-{j}");
                }
            }
        }
    }

    #[test]
    fn local_update_covers_the_closing_edge() {
        let d = sample_dist();
        let acs = ACS::new(1, 1.0, 2.0, 0.1, 1.0, 0.1);
        let mut pm = PheromoneMatrix::new(4, 1.0, 0.1);
        let tours = acs.construct_tours(&mut pm, &d, 0.5, &mut SimpleRng::new(1));
        let t = &tours[0];
        assert_eq!(t, &vec![0, 1, 3, 2]); // greedy from city 0
        let on_tour = |i: usize, j: usize| {
            (0..4).any(|k| {
                let (a, b) = (t[k], t[(k + 1) % 4]);
                (a, b) == (i, j) || (b, a) == (i, j)
            })
        };
        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    continue;
                }
                let want = if on_tour(i, j) {
                    0.9 * 1.0 + 0.1 * 0.5
                } else {
                    1.0
                };
                assert!((pm.get(i, j) - want).abs() < 1e-12, "edge {i}-{j}");
            }
        }
    }

    #[test]
    fn global_update_touches_only_best_tour_edges() {
        let acs = ACS::new(1, 1.0, 2.0, 0.1, 0.9, 0.1);
        let mut pm = PheromoneMatrix::new(4, 1.0, 0.1);
        acs.global_update(&mut pm, &[0, 1, 2, 3], 10.0);
        let want = 0.9 * 1.0 + 0.1 * (1.0 / 10.0);
        for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            assert!((pm.get(i, j) - want).abs() < 1e-12, "edge {i}-{j}");
            assert!((pm.get(j, i) - want).abs() < 1e-12, "edge {j}-{i}");
        }
        assert_eq!(pm.get(0, 2), 1.0);
        assert_eq!(pm.get(1, 3), 1.0);
    }
}
