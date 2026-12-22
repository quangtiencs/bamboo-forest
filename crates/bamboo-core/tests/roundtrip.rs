//! Every model family survives a save / load round trip bit-for-bit.

use bamboo_core::data::{CategoricalView, ColumnData, Dataset, NumericView};
use bamboo_core::distribution::Distribution;
use bamboo_core::io::Model;
use bamboo_core::models::boosting::{BoostConfig, Booster};
use bamboo_core::models::density::{DensityConfig, DensityModel};
use bamboo_core::models::embedding::{EmbeddingConfig, RandomTreesEmbedding};
use bamboo_core::models::forest::{ForestConfig, ForestTask, RandomForest};
use bamboo_core::models::isolation::{IsolationConfig, IsolationForest};
use bamboo_core::models::probreg::{ProbRegConfig, ProbabilisticRegressor};
use bamboo_core::objective::Loss;
use bamboo_core::rng::Rng;

fn data() -> (Vec<f64>, Vec<i32>, Vec<f64>) {
    let mut rng = Rng::new(0);
    let n = 300;
    let x: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let c: Vec<i32> = (0..n).map(|_| rng.below(5) as i32).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if x[i] + 0.2 * (c[i] as f64) > 0.8 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    (x, c, y)
}

fn roundtrip(m: Model) {
    let bytes = m.to_bytes();
    let back = Model::from_bytes(&bytes).expect("decodes");
    assert_eq!(m, back);
    // Corruption is detected.
    let mut bad = bytes.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0xFF;
    assert!(Model::from_bytes(&bad).is_err());
    assert!(Model::from_bytes(&bytes[..bytes.len() - 1]).is_err());
}

#[test]
fn all_models_roundtrip() {
    let (x, c, y) = data();
    let mut ds = Dataset::new();
    ds.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
        .unwrap();
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&c, 5)),
    )
    .unwrap();
    let mut num = Dataset::new();
    num.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
        .unwrap();

    let task = ForestTask::Classification { n_classes: 2 };
    let mut fc = ForestConfig::default_for(task);
    fc.n_trees = 5;
    roundtrip(Model::Forest(
        RandomForest::fit(&ds, &y, None, task, &fc).unwrap(),
    ));

    let mut bc = BoostConfig::default_for(Loss::BinaryLogLoss);
    bc.n_iter = 5;
    roundtrip(Model::Boost(
        Booster::fit(&ds, &y, None, None, &bc).unwrap(),
    ));

    let ic = IsolationConfig {
        n_trees: 5,
        ..Default::default()
    };
    roundtrip(Model::Isolation(IsolationForest::fit(&ds, &ic).unwrap()));

    let ec = EmbeddingConfig {
        n_trees: 5,
        ..Default::default()
    };
    roundtrip(Model::Embedding(
        RandomTreesEmbedding::fit(&ds, &ec).unwrap(),
    ));

    roundtrip(Model::Density(
        DensityModel::fit(&num, &DensityConfig::default()).unwrap(),
    ));

    let mut pc = ProbRegConfig::default_for(Distribution::Normal);
    pc.n_iter = 5;
    roundtrip(Model::ProbReg(
        ProbabilisticRegressor::fit(&ds, &x, None, None, &pc).unwrap(),
    ));
}
