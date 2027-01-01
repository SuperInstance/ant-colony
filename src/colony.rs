//! Colony management: ant construction of solutions.

use crate::pheromone::PheromoneMatrix;
use crate::rng::SimpleRng;

/// A graph represented as a distance matrix.
pub type DistanceMatrix = Vec<Vec<f64>>;

/// Build a solution (tour) for a single ant using probabilistic selection.
///
/// From each city the ant picks an unvisited city `j` with probability
/// proportional to `tau(i,j)^alpha * eta(i,j)^beta`, where `eta = 1/d(i,j)`
/// (roulette-wheel selection, one random number per step). This is the Ant
/// System rule, used by [`TSPSolver`](crate::TSPSolver) and [`MMAS`](crate::MMAS);
/// [`ACS`](crate::ACS) uses its own pseudo-random proportional rule. The
/// returned tour is closed implicitly: its last city connects back to `start`.
pub fn construct_solution(
    pheromone: &PheromoneMatrix,
    dist: &DistanceMatrix,
    start: usize,
    alpha: f64,
    beta: f64,
    rng: &mut SimpleRng,
) -> Vec<usize> {
    let n = pheromone.n;
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut current = start;
    visited[current] = true;
    tour.push(current);

    while tour.len() < n {
        let (probs, total) = candidate_weights(pheromone, dist, current, &visited, alpha, beta);
        if probs.is_empty() {
            break;
        }
        let next = roulette(&probs, total, rng);
        visited[next] = true;
        tour.push(next);
        current = next;
    }

    tour
}

/// The unvisited cities an ant at `current` may move to, each with its weight
/// `tau(current, j)^alpha * eta(current, j)^beta` (`eta = 1/d`, or `1e10` when
/// `d = 0`), and the sum of the weights.
pub(crate) fn candidate_weights(
    pheromone: &PheromoneMatrix,
    dist: &DistanceMatrix,
    current: usize,
    visited: &[bool],
    alpha: f64,
    beta: f64,
) -> (Vec<(usize, f64)>, f64) {
    let mut probs = Vec::new();
    let mut total = 0.0;
    for (j, &seen) in visited.iter().enumerate() {
        if !seen && j != current {
            let d = dist[current][j];
            let tau = pheromone.get(current, j);
            let eta = if d > 0.0 { 1.0 / d } else { 1e10 };
            let p = tau.powf(alpha) * eta.powf(beta);
            probs.push((j, p));
            total += p;
        }
    }
    (probs, total)
}

/// Roulette-wheel draw: city `j` with probability `p_j / total`. Uses one
/// random number. `probs` must not be empty.
pub(crate) fn roulette(probs: &[(usize, f64)], total: f64, rng: &mut SimpleRng) -> usize {
    let r = rng.gen_f64() * total;
    let mut cumsum = 0.0;
    for &(j, p) in probs {
        cumsum += p;
        if cumsum >= r {
            return j;
        }
    }
    probs[0].0
}

/// The candidate with the largest weight; the first one wins ties. `probs`
/// must not be empty.
pub(crate) fn argmax(probs: &[(usize, f64)]) -> usize {
    let mut best = probs[0];
    for &c in &probs[1..] {
        if c.1 > best.1 {
            best = c;
        }
    }
    best.0
}

/// Length of the best nearest-neighbour tour over all start cities (greedy:
/// always go to the closest unvisited city; the first index wins ties).
/// Returns 0.0 for an empty matrix.
pub(crate) fn nearest_neighbour_length(dist: &DistanceMatrix) -> f64 {
    let n = dist.len();
    if n == 0 {
        return 0.0;
    }
    let mut best = f64::MAX;
    for start in 0..n {
        let mut visited = vec![false; n];
        let mut tour = vec![start];
        visited[start] = true;
        while tour.len() < n {
            let curr = *tour.last().unwrap();
            let mut next = usize::MAX;
            for j in 0..n {
                if !visited[j] && (next == usize::MAX || dist[curr][j] < dist[curr][next]) {
                    next = j;
                }
            }
            visited[next] = true;
            tour.push(next);
        }
        let len = tour_length(&tour, dist);
        if len < best {
            best = len;
        }
    }
    best
}

/// Compute tour length.
pub fn tour_length(tour: &[usize], dist: &DistanceMatrix) -> f64 {
    let mut len = 0.0;
    for w in tour.windows(2) {
        len += dist[w[0]][w[1]];
    }
    // Close the tour
    if tour.len() > 1 {
        len += dist[*tour.last().unwrap()][tour[0]];
    }
    len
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
    fn construct_visits_all_nodes() {
        let dist = sample_dist();
        let pm = PheromoneMatrix::new(4, 1.0, 0.1);
        let mut rng = SimpleRng::new(42);
        let tour = construct_solution(&pm, &dist, 0, 1.0, 2.0, &mut rng);
        assert_eq!(tour.len(), 4);
        let mut sorted = tour.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
    }

    #[test]
    fn tour_length_computes_correctly() {
        let dist = sample_dist();
        let tour = vec![0, 1, 2, 3];
        let len = tour_length(&tour, &dist);
        // 0->1: 2, 1->2: 6, 2->3: 8, 3->0: 10 = 26
        assert!((len - 26.0).abs() < 1e-10);
    }

    #[test]
    fn tour_length_single_node() {
        let dist = vec![vec![0.0]];
        let tour = vec![0];
        let len = tour_length(&tour, &dist);
        assert!((len - 0.0).abs() < 1e-10);
    }
}
