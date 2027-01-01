//! Proving ground: every number and figure in the README comes from this file.
//!
//! `cargo run --release --example proving_ground`         prints the README tables
//! `cargo run --release --example proving_ground -- json` prints the figure data as JSON
//!
//! It uses only the crate's public API, plus two plain baselines written here
//! (nearest neighbour + 2-opt, and Held-Karp for the exact optimum on small
//! instances) so the ACO numbers have something honest to stand next to.

use ant_colony::tsp::build_distance_matrix;
use ant_colony::{construct_solution, tour_length, DistanceMatrix, PheromoneMatrix};
use ant_colony::{SimpleRng, TSPSolver, ACS, MMAS};

fn cities(n: usize, seed: u64) -> Vec<(f64, f64)> {
    let mut rng = SimpleRng::new(seed);
    (0..n)
        .map(|_| (rng.gen_f64() * 100.0, rng.gen_f64() * 100.0))
        .collect()
}

/// Exact optimum by Held-Karp dynamic programming, O(2^n n^2). Fine up to about n = 16.
fn held_karp(d: &DistanceMatrix) -> f64 {
    let n = d.len();
    let full = 1usize << (n - 1);
    let mut dp = vec![f64::INFINITY; full * (n - 1)];
    for j in 0..n - 1 {
        dp[(1 << j) * (n - 1) + j] = d[n - 1][j];
    }
    for mask in 1..full {
        for j in 0..n - 1 {
            let cur = dp[mask * (n - 1) + j];
            if mask & (1 << j) == 0 || !cur.is_finite() {
                continue;
            }
            for k in 0..n - 1 {
                if mask & (1 << k) != 0 {
                    continue;
                }
                let m2 = mask | (1 << k);
                let v = cur + d[j][k];
                if v < dp[m2 * (n - 1) + k] {
                    dp[m2 * (n - 1) + k] = v;
                }
            }
        }
    }
    (0..n - 1)
        .map(|j| dp[(full - 1) * (n - 1) + j] + d[j][n - 1])
        .fold(f64::INFINITY, f64::min)
}

/// Best nearest-neighbour tour over all starts.
fn nearest_neighbour(d: &DistanceMatrix) -> Vec<usize> {
    let n = d.len();
    let mut best = (f64::INFINITY, vec![]);
    for s in 0..n {
        let mut seen = vec![false; n];
        let mut t = vec![s];
        seen[s] = true;
        while t.len() < n {
            let c = *t.last().unwrap();
            let nx = (0..n)
                .filter(|&j| !seen[j])
                .min_by(|&a, &b| d[c][a].partial_cmp(&d[c][b]).unwrap())
                .unwrap();
            seen[nx] = true;
            t.push(nx);
        }
        let l = tour_length(&t, d);
        if l < best.0 {
            best = (l, t);
        }
    }
    best.1
}

/// Plain 2-opt: reverse segments while any reversal shortens the tour.
fn two_opt(mut t: Vec<usize>, d: &DistanceMatrix) -> Vec<usize> {
    let n = t.len();
    let mut improved = true;
    while improved {
        improved = false;
        for i in 0..n - 1 {
            for k in i + 2..n {
                let (a, b, c, e) = (t[i], t[i + 1], t[k], t[(k + 1) % n]);
                if a == e {
                    continue;
                }
                if d[a][c] + d[b][e] < d[a][b] + d[c][e] - 1e-12 {
                    t[i + 1..=k].reverse();
                    improved = true;
                }
            }
        }
    }
    t
}

/// (iteration, pheromone matrix, best tour so far)
type Snapshot = (usize, Vec<Vec<f64>>, Vec<usize>);

/// The Ant System loop written out with the public API, step for step the same
/// as `TSPSolver::solve`, so we can look at the pheromone matrix as it learns.
#[allow(clippy::too_many_arguments)]
fn as_with_snapshots(
    d: &DistanceMatrix,
    ants: usize,
    alpha: f64,
    beta: f64,
    rho: f64,
    iters: usize,
    seed: u64,
    snaps: &[usize],
) -> (f64, Vec<Snapshot>, Vec<f64>, usize) {
    let n = d.len();
    let mut rng = SimpleRng::new(seed);
    let mut pm = PheromoneMatrix::new(n, 1.0 / n as f64, rho);
    let mut best: Vec<usize> = (0..n).collect();
    let mut best_len = tour_length(&best, d);
    let mut out = vec![];
    let mut history = vec![];
    let mut distinct = 0;
    for it in 1..=iters {
        pm.evaporate();
        let mut seen: Vec<Vec<usize>> = vec![];
        for ant in 0..ants {
            let t = construct_solution(&pm, d, ant % n, alpha, beta, &mut rng);
            let l = tour_length(&t, d);
            let key = canonical(&t);
            if !seen.contains(&key) {
                seen.push(key);
            }
            if l < best_len {
                best_len = l;
                best = t.clone();
            }
            pm.deposit_tour(&t, 1.0 / l);
        }
        if snaps.contains(&it) {
            out.push((it, pm.trails.clone(), best.clone()));
        }
        history.push(best_len);
        distinct = seen.len();
    }
    (best_len, out, history, distinct)
}

/// A tour written from city 0, in the direction with the smaller second city,
/// so the same cycle always gives the same key.
fn canonical(t: &[usize]) -> Vec<usize> {
    let k = t.iter().position(|&c| c == 0).unwrap_or(0);
    let mut r: Vec<usize> = t[k..].iter().chain(t[..k].iter()).cloned().collect();
    if r.len() > 2 && r[1] > r[r.len() - 1] {
        r[1..].reverse();
    }
    r
}

fn last_improvement(h: &[f64]) -> usize {
    (1..h.len())
        .filter(|&i| h[i] < h[i - 1])
        .map(|i| i + 1)
        .max()
        .unwrap_or(1)
}

/// Best-so-far length after k iterations, for k = 1..=iters. A run of k
/// iterations with a fresh RNG on the same seed is a prefix of a longer run,
/// so this traces one trajectory exactly.
fn curve(iters: usize, mut run_k: impl FnMut(usize) -> f64) -> Vec<f64> {
    (1..=iters).map(&mut run_k).collect()
}

fn json_vec(v: &[f64]) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
    format!("[{}]", s.join(","))
}

fn main() {
    let json = std::env::args().any(|a| a == "json");
    let (alpha, beta, rho) = (1.0, 3.0, 0.1);

    // ---------- 1. Small instances against the exact optimum ----------
    let n_small = 12;
    let instances = 30;
    let mut rows = vec![]; // (name, mean gap %, hits optimum)
    let mut gaps: Vec<(String, Vec<f64>)> = vec![
        ("Ant System".into(), vec![]),
        ("Ant System + 2 elitist".into(), vec![]),
        ("ACS".into(), vec![]),
        ("MMAS".into(), vec![]),
        ("nearest neighbour".into(), vec![]),
        ("nearest neighbour + 2-opt".into(), vec![]),
    ];
    for s in 0..instances {
        let d = build_distance_matrix(&cities(n_small, 1000 + s));
        let opt = held_karp(&d);
        let mut r = SimpleRng::new(s + 1);
        let a = TSPSolver::new(10, alpha, beta, rho, 50).solve(&d, &mut r).1;
        let mut r = SimpleRng::new(s + 1);
        let ae = TSPSolver::new(10, alpha, beta, rho, 50)
            .with_elitism(2)
            .solve(&d, &mut r)
            .1;
        let mut r = SimpleRng::new(s + 1);
        let c = ACS::new(10, alpha, beta, rho, 0.9, 0.1)
            .run(&d, 50, &mut r)
            .1;
        let mut r = SimpleRng::new(s + 1);
        let m = MMAS::new(10, alpha, beta, rho).run(&d, 50, &mut r).1;
        let nn = nearest_neighbour(&d);
        let nnl = tour_length(&nn, &d);
        let n2 = tour_length(&two_opt(nn, &d), &d);
        for (i, v) in [a, ae, c, m, nnl, n2].iter().enumerate() {
            gaps[i].1.push((100.0 * (v / opt - 1.0)).max(0.0));
        }
    }
    for (name, g) in &gaps {
        let mean = g.iter().sum::<f64>() / g.len() as f64;
        let hits = g.iter().filter(|x| **x < 1e-6).count();
        let worst = g.iter().cloned().fold(0.0, f64::max);
        rows.push((name.clone(), mean, hits, worst));
    }

    // ---------- 2. One 30-city instance: convergence curves ----------
    let n_big = 30;
    let iters = 150;
    let coords = cities(n_big, 2026);
    let d = build_distance_matrix(&coords);
    let as_curve = curve(iters, |k| {
        TSPSolver::new(n_big, alpha, beta, rho, k)
            .solve(&d, &mut SimpleRng::new(9))
            .1
    });
    let acs_curve = curve(iters, |k| {
        ACS::new(n_big, alpha, beta, rho, 0.9, 0.1)
            .run(&d, k, &mut SimpleRng::new(9))
            .1
    });
    let mmas_curve = curve(iters, |k| {
        MMAS::new(n_big, alpha, beta, rho)
            .run(&d, k, &mut SimpleRng::new(9))
            .1
    });
    let nn = nearest_neighbour(&d);
    let nn_len = tour_length(&nn, &d);
    let two = two_opt(nn, &d);
    let two_len = tour_length(&two, &d);
    // Reference: best of 300 random-restart 2-opt runs (not a proven optimum).
    let mut rr = SimpleRng::new(77);
    let mut ref_len = f64::INFINITY;
    for _ in 0..300 {
        let mut t: Vec<usize> = (0..n_big).collect();
        for i in (1..n_big).rev() {
            let j = rr.gen_range_usize(0..i + 1);
            t.swap(i, j);
        }
        ref_len = ref_len.min(tour_length(&two_opt(t, &d), &d));
    }

    // ---------- 3. Pheromone snapshots, checked against TSPSolver ----------
    let snaps = [1, 5, 25, 150];
    let (manual_best, snapshots, _, _) =
        as_with_snapshots(&d, n_big, alpha, beta, rho, iters, 9, &snaps);
    // Longer run, and a pheromone-heavy setting where Ant System stagnates.
    let (long_best, _, long_hist, long_distinct) =
        as_with_snapshots(&d, n_big, alpha, beta, rho, 300, 9, &[]);
    let (stag_best, _, stag_hist, stag_distinct) =
        as_with_snapshots(&d, n_big, 3.0, 1.0, rho, 300, 9, &[]);
    let solver_best = *as_curve.last().unwrap();
    assert!(
        (manual_best - solver_best).abs() < 1e-9,
        "manual loop must equal TSPSolver::solve"
    );

    // ---------- 4. Claims checks ----------
    // (a) ACS q0: same seed, q0 = 0.0 versus 0.9.
    let q_lo = ACS::new(n_big, alpha, beta, rho, 0.0, 0.1).run(&d, 60, &mut SimpleRng::new(3));
    let q_hi = ACS::new(n_big, alpha, beta, rho, 0.9, 0.1).run(&d, 60, &mut SimpleRng::new(3));
    let q0_matters = q_lo != q_hi;
    // (b) deposit_tour reaches the closing edge of a tour.
    let mut pm = PheromoneMatrix::new(4, 0.0, 0.1);
    pm.deposit_tour(&[0, 1, 2, 3], 1.0);
    let closing = pm.get(3, 0);
    let inner = pm.get(2, 3);

    if json {
        let c: Vec<String> = coords
            .iter()
            .map(|(x, y)| format!("[{x:.3},{y:.3}]"))
            .collect();
        let snap_json: Vec<String> = snapshots
            .iter()
            .map(|(it, m, best)| {
                let rows: Vec<String> = m.iter().map(|r| json_vec(r)).collect();
                let b: Vec<String> = best.iter().map(|x| x.to_string()).collect();
                format!(
                    "{{\"iter\":{it},\"trails\":[{}],\"best\":[{}]}}",
                    rows.join(","),
                    b.join(",")
                )
            })
            .collect();
        let gap_json: Vec<String> = gaps
            .iter()
            .map(|(n, g)| format!("{{\"name\":\"{n}\",\"gaps\":{}}}", json_vec(g)))
            .collect();
        let tw: Vec<String> = two.iter().map(|x| x.to_string()).collect();
        println!(
            "{{\"coords\":[{}],\"curves\":{{\"as\":{},\"acs\":{},\"mmas\":{}}},\"nn\":{nn_len:.4},\"two_opt\":{two_len:.4},\"reference\":{ref_len:.4},\"two_opt_tour\":[{}],\"snapshots\":[{}],\"gaps\":[{}],\"q0_matters\":{q0_matters},\"closing_edge\":{closing},\"inner_edge\":{inner}}}",
            c.join(","),
            json_vec(&as_curve),
            json_vec(&acs_curve),
            json_vec(&mmas_curve),
            tw.join(","),
            snap_json.join(","),
            gap_json.join(",")
        );
        return;
    }

    println!("Table 1. {instances} random {n_small}-city instances, exact optimum by Held-Karp.");
    println!("ACO runs: alpha 1, beta 3, rho 0.1, 10 ants, 50 iterations, one seed each.\n");
    println!("| Method | Mean gap to optimum | Optimal on | Worst gap |");
    println!("|---|---|---|---|");
    for (name, mean, hits, worst) in &rows {
        println!("| {name} | {mean:.2}% | {hits} of {instances} | {worst:.2}% |");
    }
    println!(
        "\nTable 2. One {n_big}-city instance (seed 2026), {iters} iterations, {n_big} ants.\n"
    );
    println!("| Method | Tour length | After iteration 10 |");
    println!("|---|---|---|");
    println!(
        "| Ant System | {:.2} | {:.2} |",
        as_curve[iters - 1],
        as_curve[9]
    );
    println!(
        "| ACS | {:.2} | {:.2} |",
        acs_curve[iters - 1],
        acs_curve[9]
    );
    println!(
        "| MMAS | {:.2} | {:.2} |",
        mmas_curve[iters - 1],
        mmas_curve[9]
    );
    println!("| nearest neighbour | {nn_len:.2} | n/a |");
    println!("| nearest neighbour + 2-opt | {two_len:.2} | n/a |");
    println!("| best of 300 random-restart 2-opt (reference) | {ref_len:.2} | n/a |");
    println!("\nChecks:");
    println!(
        "- manual Ant System loop equals TSPSolver::solve: {manual_best:.4} = {solver_best:.4}"
    );
    println!(
        "- ACS with q0 = 0.0 and q0 = 0.9 give different results: {q0_matters} (q0 0.0: {:.2}, q0 0.9: {:.2})",
        q_lo.1, q_hi.1
    );
    println!(
        "- deposit_tour(&[0,1,2,3], 1.0): inner edge 2-3 = {inner}, closing edge 3-0 = {closing}"
    );
    println!("\nConvergence ({n_big} cities, {n_big} ants, {iters} iterations): last improvement");
    for (name, c) in [
        ("Ant System", &as_curve),
        ("ACS", &acs_curve),
        ("MMAS", &mmas_curve),
    ] {
        println!(
            "- {name}: iteration {} ({:.2})",
            last_improvement(c),
            c[iters - 1]
        );
    }
    println!("\nStagnation (Ant System, 30 cities, 30 ants, 300 iterations):");
    println!(
        "- alpha 1, beta 3: best {long_best:.2}, last improvement at iteration {}, distinct tours in the last iteration: {long_distinct}",
        last_improvement(&long_hist)
    );
    println!(
        "- alpha 3, beta 1: best {stag_best:.2}, last improvement at iteration {}, distinct tours in the last iteration: {stag_distinct}",
        last_improvement(&stag_hist)
    );
}
