//! Quick start: solve one 12-city tour with all three solvers.
//!
//! Run with: `cargo run --release --example quick_start`

use ant_colony::tsp::build_distance_matrix;
use ant_colony::{SimpleRng, TSPSolver, ACS, MMAS};

fn main() {
    // Twelve cities on a 100 x 100 square, placed by the crate's own seeded RNG.
    let mut rng = SimpleRng::new(7);
    let coords: Vec<(f64, f64)> = (0..12)
        .map(|_| (rng.gen_f64() * 100.0, rng.gen_f64() * 100.0))
        .collect();
    let dist = build_distance_matrix(&coords);

    // Ant System: 12 ants, alpha = 1, beta = 3, rho = 0.1, 100 iterations, 2 elitist ants.
    let mut rng = SimpleRng::new(42);
    let (tour, len) = TSPSolver::new(12, 1.0, 3.0, 0.1, 100)
        .with_elitism(2)
        .solve(&dist, &mut rng);
    println!("Ant System   length {len:8.3}  tour {tour:?}");

    // Ant Colony System: q0 = 0.9 takes the best-looking step outright 90% of the time, phi = 0.1.
    let mut rng = SimpleRng::new(42);
    let (tour, len) = ACS::new(12, 1.0, 3.0, 0.1, 0.9, 0.1).run(&dist, 100, &mut rng);
    println!("ACS          length {len:8.3}  tour {tour:?}");

    // MAX-MIN Ant System.
    let mut rng = SimpleRng::new(42);
    let (tour, len) = MMAS::new(12, 1.0, 3.0, 0.1).run(&dist, 100, &mut rng);
    println!("MMAS         length {len:8.3}  tour {tour:?}");
}
