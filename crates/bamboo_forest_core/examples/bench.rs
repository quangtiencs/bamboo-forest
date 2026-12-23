//! Quick timing of the main training paths: `cargo run --release --example bench`.

use bamboo_forest_core::data::Dataset;
use bamboo_forest_core::models::boosting::{BoostConfig, Booster};
use bamboo_forest_core::models::forest::{ForestConfig, ForestTask, RandomForest};
use bamboo_forest_core::objective::Loss;
use bamboo_forest_core::rng::Rng;
use bamboo_forest_core::tree::GrowthPolicy;
use std::time::Instant;

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let n = args.first().copied().unwrap_or(500);
    let p = args.get(1).copied().unwrap_or(30);
    let mut rng = Rng::new(0);
    let x: Vec<f64> = (0..n * p).map(|_| rng.normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if x[i * p] + x[i * p + 1] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
    let only = std::env::var("BENCH_ONLY").unwrap_or_default();
    for growth in [GrowthPolicy::Oblivious, GrowthPolicy::DepthWise] {
        if !only.is_empty() && !format!("{growth:?}").eq_ignore_ascii_case(&only) {
            continue;
        }
        let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
        cfg.tree.growth = growth;
        let t = Instant::now();
        Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        println!(
            "boost {growth:?} n={n} p={p}: {:.3}s",
            t.elapsed().as_secs_f64()
        );
    }
    let task = ForestTask::Classification { n_classes: 2 };
    let cfg = ForestConfig::default_for(task);
    let t = Instant::now();
    RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
    println!("forest n={n} p={p}: {:.3}s", t.elapsed().as_secs_f64());
}
