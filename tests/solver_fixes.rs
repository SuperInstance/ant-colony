//! Regression tests for the 0.2.0 solver fixes (see CHANGELOG.md).
//! They use only the public API.

use ant_colony::tsp::build_distance_matrix;
use ant_colony::{
    construct_solution, tour_length, DistanceMatrix, PheromoneMatrix, SimpleRng, TSPSolver, ACS,
    MMAS,
};

fn cities(n: usize, seed: u64) -> DistanceMatrix {
    let mut rng = SimpleRng::new(seed);
    let c: Vec<(f64, f64)> = (0..n)
        .map(|_| (rng.gen_f64() * 100.0, rng.gen_f64() * 100.0))
        .collect();
    build_distance_matrix(&c)
}

fn is_permutation(t: &[usize], n: usize) -> bool {
    let mut s = t.to_vec();
    s.sort_unstable();
    s == (0..n).collect::<Vec<_>>()
}

/// Nearest-neighbour tour from city 0, first index wins ties.
fn nn_from_zero(d: &DistanceMatrix) -> Vec<usize> {
    let n = d.len();
    let mut seen = vec![false; n];
    let mut t = vec![0];
    seen[0] = true;
    while t.len() < n {
        let c = *t.last().unwrap();
        let mut best = usize::MAX;
        for j in 0..n {
            if !seen[j] && (best == usize::MAX || d[c][j] < d[c][best]) {
                best = j;
            }
        }
        seen[best] = true;
        t.push(best);
    }
    t
}

// ---------- 1. ACS pseudo-random proportional rule ----------

#[test]
fn acs_q0_changes_the_run() {
    let d = cities(30, 2026);
    let lo = ACS::new(30, 1.0, 3.0, 0.1, 0.0, 0.1).run(&d, 30, &mut SimpleRng::new(3));
    let hi = ACS::new(30, 1.0, 3.0, 0.1, 0.9, 0.1).run(&d, 30, &mut SimpleRng::new(3));
    assert_ne!(lo, hi, "q0 = 0.0 and q0 = 0.9 must not give identical runs");
}

#[test]
fn acs_q0_one_is_greedy() {
    // With q0 = 1 every step is the argmax of tau^alpha * eta^beta. Trails start
    // uniform, so one ant's first tour is the nearest-neighbour tour from its start.
    for seed in [1, 2, 3, 4, 5] {
        let d = cities(12, seed);
        let (tour, len) =
            ACS::new(1, 1.0, 2.0, 0.1, 1.0, 0.1).run(&d, 1, &mut SimpleRng::new(seed));
        let nn = nn_from_zero(&d);
        assert_eq!(tour, nn, "seed {seed}");
        assert_eq!(len, tour_length(&nn, &d));
    }
}

// ---------- 2. Closing edge ----------

#[test]
fn deposit_tour_includes_closing_edge() {
    let mut pm = PheromoneMatrix::new(4, 0.0, 0.1);
    pm.deposit_tour(&[0, 1, 2, 3], 1.0);
    for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
        assert_eq!(pm.get(i, j), 1.0, "edge {i}-{j}");
        assert_eq!(pm.get(j, i), 1.0, "edge {j}-{i}");
    }
    assert_eq!(pm.get(0, 2), 0.0);
    assert_eq!(pm.get(1, 3), 0.0);
}

#[test]
fn deposit_on_open_path_is_unchanged() {
    let mut pm = PheromoneMatrix::new(4, 0.0, 0.1);
    pm.deposit(&[0, 1, 2, 3], 1.0);
    assert_eq!(pm.get(2, 3), 1.0);
    assert_eq!(pm.get(3, 0), 0.0);
}

#[test]
fn deposit_tour_short_inputs() {
    let mut pm = PheromoneMatrix::new(3, 0.0, 0.1);
    pm.deposit_tour(&[], 1.0);
    pm.deposit_tour(&[2], 1.0);
    assert!(pm.trails.iter().flatten().all(|&v| v == 0.0));
    // A two-city tour goes 0 -> 1 -> 0 and uses the edge twice, as tour_length counts it.
    pm.deposit_tour(&[0, 1], 1.0);
    assert_eq!(pm.get(0, 1), 2.0);
}

#[test]
fn ant_system_deposits_on_closed_tours() {
    // TSPSolver::solve must equal this loop written with deposit_tour.
    let d = cities(12, 11);
    let (ants, alpha, beta, rho, iters, elite) = (12, 1.0, 3.0, 0.1, 40, 2);
    let mut rng = SimpleRng::new(5);
    let n = d.len();
    let mut pm = PheromoneMatrix::new(n, 1.0 / n as f64, rho);
    let mut best: Vec<usize> = (0..n).collect();
    let mut best_len = tour_length(&best, &d);
    for _ in 0..iters {
        pm.evaporate();
        for ant in 0..ants {
            let t = construct_solution(&pm, &d, ant % n, alpha, beta, &mut rng);
            let l = tour_length(&t, &d);
            if l < best_len {
                best_len = l;
                best = t.clone();
            }
            pm.deposit_tour(&t, 1.0 / l);
        }
        pm.deposit_tour(&best, elite as f64 / best_len);
    }
    let got = TSPSolver::new(ants, alpha, beta, rho, iters)
        .with_elitism(elite)
        .solve(&d, &mut SimpleRng::new(5));
    assert_eq!(got, (best, best_len));
}

// ---------- 5. Edge cases ----------

#[test]
fn empty_problem_returns_empty_tour() {
    let d: DistanceMatrix = vec![];
    let mut rng = SimpleRng::new(1);
    assert_eq!(
        TSPSolver::new(5, 1.0, 2.0, 0.1, 10).solve(&d, &mut rng),
        (vec![], 0.0)
    );
    assert_eq!(
        ACS::new(5, 1.0, 2.0, 0.1, 0.9, 0.1).run(&d, 10, &mut rng),
        (vec![], 0.0)
    );
    assert_eq!(
        MMAS::new(5, 1.0, 2.0, 0.1).run(&d, 10, &mut rng),
        (vec![], 0.0)
    );
}

#[test]
fn zero_iterations_report_the_real_length() {
    let d = cities(8, 4);
    let ident: Vec<usize> = (0..8).collect();
    let want = (ident.clone(), tour_length(&ident, &d));
    let mut rng = SimpleRng::new(1);
    assert_eq!(
        ACS::new(5, 1.0, 2.0, 0.1, 0.9, 0.1).run(&d, 0, &mut rng),
        want
    );
    assert_eq!(MMAS::new(5, 1.0, 2.0, 0.1).run(&d, 0, &mut rng), want);
    assert_eq!(
        TSPSolver::new(5, 1.0, 2.0, 0.1, 0).solve(&d, &mut rng),
        want
    );
}

#[test]
fn zero_ants_report_the_real_length() {
    let d = cities(8, 4);
    let ident: Vec<usize> = (0..8).collect();
    let want = (ident.clone(), tour_length(&ident, &d));
    let mut rng = SimpleRng::new(1);
    assert_eq!(
        ACS::new(0, 1.0, 2.0, 0.1, 0.9, 0.1).run(&d, 5, &mut rng),
        want
    );
    assert_eq!(MMAS::new(0, 1.0, 2.0, 0.1).run(&d, 5, &mut rng), want);
    assert_eq!(
        TSPSolver::new(0, 1.0, 2.0, 0.1, 5).solve(&d, &mut rng),
        want
    );
}

#[test]
fn tiny_problems_do_not_panic() {
    for n in 1..=3 {
        let d = cities(n, 9);
        let mut rng = SimpleRng::new(1);
        let a = TSPSolver::new(4, 1.0, 2.0, 0.1, 5).solve(&d, &mut rng);
        let c = ACS::new(4, 1.0, 2.0, 0.1, 0.9, 0.1).run(&d, 5, &mut rng);
        let m = MMAS::new(4, 1.0, 2.0, 0.1).run(&d, 5, &mut rng);
        for (t, l) in [a, c, m] {
            assert!(is_permutation(&t, n), "n = {n}: {t:?}");
            assert_eq!(l, tour_length(&t, &d), "n = {n}");
        }
    }
}

#[test]
fn returned_length_matches_returned_tour() {
    for seed in 0..5 {
        let d = cities(15, 100 + seed);
        let mut rng = SimpleRng::new(seed);
        let a = TSPSolver::new(10, 1.0, 3.0, 0.1, 20).solve(&d, &mut rng);
        let c = ACS::new(10, 1.0, 3.0, 0.1, 0.9, 0.1).run(&d, 20, &mut rng);
        let m = MMAS::new(10, 1.0, 3.0, 0.1).run(&d, 20, &mut rng);
        for (t, l) in [a, c, m] {
            assert!(is_permutation(&t, 15));
            assert_eq!(l, tour_length(&t, &d));
        }
    }
}
