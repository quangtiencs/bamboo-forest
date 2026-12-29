//! Every model family survives a save / load round trip bit-for-bit.

use bamboo_forest_core::api;
use bamboo_forest_core::data::{CategoricalView, ColumnData, Dataset, NumericView};
use bamboo_forest_core::distribution::Distribution;
use bamboo_forest_core::io::Model;
use bamboo_forest_core::metrics::{Metric, TrainingLog};
use bamboo_forest_core::models::boosting::{BoostConfig, Booster, EvalSet};
use bamboo_forest_core::models::cat_encoding::CatCombinations;
use bamboo_forest_core::models::density::{DensityConfig, DensityModel};
use bamboo_forest_core::models::embedding::{EmbeddingConfig, RandomTreesEmbedding};
use bamboo_forest_core::models::forest::{ForestConfig, ForestTask, RandomForest};
use bamboo_forest_core::models::isolation::{IsolationConfig, IsolationForest, IsolationMethod};
use bamboo_forest_core::models::probreg::{ProbRegConfig, ProbabilisticRegressor};
use bamboo_forest_core::objective::Loss;
use bamboo_forest_core::rng::Rng;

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
    let booster = Model::Boost(Booster::fit(&ds, &y, None, None, &bc).unwrap());
    roundtrip(booster.clone());
    // Spectral embeddings carry their source model.
    let forest = Model::Forest(RandomForest::fit(&ds, &y, None, task, &fc).unwrap());
    for source in [&forest, &booster] {
        let spectral = api::spectral(source, &ds, r#"{"n_components": 2}"#).unwrap();
        let back = Model::from_bytes(&spectral.to_bytes()).unwrap();
        let view = |m: &Model| api::predict(m, &ds, "transform", None, 1).unwrap();
        assert_eq!(view(&spectral), view(&back));
        roundtrip(spectral);
    }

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

    // Adversarial random forests: mixed data; the density, leaves and samples
    // survive, and the model is a spectral embedding source.
    let arf = api::fit(
        "arf",
        &ds,
        None,
        None,
        None,
        None,
        None,
        r#"{"n_trees": 5}"#,
        None,
    )
    .unwrap();
    let back = Model::from_bytes(&arf.to_bytes()).unwrap();
    for view in ["log_density", "leaves"] {
        let v = |m: &Model| api::predict(m, &ds, view, None, 1).unwrap();
        assert_eq!(v(&arf), v(&back));
    }
    assert_eq!(
        api::sample(&arf, 50, 3, 1).unwrap(),
        api::sample(&back, 50, 3, 1).unwrap()
    );
    let spectral = api::spectral(&arf, &ds, r#"{"n_components": 2}"#).unwrap();
    roundtrip(spectral);
    roundtrip(arf);

    // Oblique embeddings (mixed with a categorical feature) and rotated density
    // forests.
    let mut x2 = Dataset::new();
    let z: Vec<f64> = x.iter().map(|v| (v * 7.0).sin()).collect();
    for (name, col) in [("x", &x), ("z", &z)] {
        x2.push(name, ColumnData::Numerical(NumericView::from_f64(col)))
            .unwrap();
        num.push(
            format!("{name}2"),
            ColumnData::Numerical(NumericView::from_f64(col)),
        )
        .unwrap();
    }
    x2.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&c, 5)),
    )
    .unwrap();
    let ec = EmbeddingConfig {
        n_trees: 5,
        oblique_features: Some(2.0),
        ..Default::default()
    };
    roundtrip(Model::Embedding(
        RandomTreesEmbedding::fit(&x2, &ec).unwrap(),
    ));
    let dc = DensityConfig {
        n_trees: 3,
        rotation: true,
        ..Default::default()
    };
    roundtrip(Model::Density(DensityModel::fit(&num, &dc).unwrap()));

    // Causal forests (outcome and treatment) and survival forests (censored
    // durations): their views survive.
    let mut coin = Rng::new(9);
    let treated: Vec<f64> = (0..x.len())
        .map(|_| f64::from(u8::from(coin.next_f64() < 0.5)))
        .collect();
    let yw: Vec<f64> = (0..x.len())
        .flat_map(|i| [x[i] + treated[i] * y[i], treated[i]])
        .collect();
    let causal = api::fit(
        "causal",
        &ds,
        Some(&yw),
        None,
        None,
        None,
        None,
        r#"{"n_trees": 20, "min_samples_leaf": 2}"#,
        None,
    )
    .unwrap();
    let back = Model::from_bytes(&causal.to_bytes()).unwrap();
    for view in ["predict", "variance", "leaves"] {
        let v = |m: &Model| api::predict(m, &ds, view, None, 1).unwrap();
        assert!(v(&causal).0.iter().all(|t| t.is_finite()));
        assert_eq!(v(&causal), v(&back));
    }
    assert_eq!(
        api::average_effect(&causal, "all").unwrap(),
        api::average_effect(&back, "all").unwrap()
    );
    roundtrip(causal);
    let duration: Vec<f64> = x.iter().map(|v| 1.0 + 3.0 * v).collect();
    let upper: Vec<f64> = (0..x.len())
        .map(|i| {
            if c[i] == 0 {
                f64::INFINITY
            } else {
                duration[i]
            }
        })
        .collect();
    let survival = api::fit(
        "survival",
        &ds,
        Some(&duration),
        None,
        None,
        Some(&upper),
        None,
        r#"{"n_trees": 5, "prediction_type": "nelson-aalen"}"#,
        None,
    )
    .unwrap();
    let back = Model::from_bytes(&survival.to_bytes()).unwrap();
    for view in ["predict", "survival", "cumulative_hazard", "leaves"] {
        let v = |m: &Model| api::predict(m, &ds, view, Some(&[0.5, 2.0, 9.0]), 1).unwrap();
        assert_eq!(v(&survival), v(&back));
    }
    roundtrip(survival);

    let mut pc = ProbRegConfig::default_for(Distribution::Normal);
    pc.n_iter = 5;
    roundtrip(Model::ProbReg(
        ProbabilisticRegressor::fit(&ds, &x, None, None, None, &pc).unwrap(),
    ));
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn extended_isolation_roundtrip_and_version_1_files() {
    let x: Vec<f64> = (0..300).map(|i| ((i * 37) % 101) as f64 / 7.0).collect();
    let ds = Dataset::from_row_major_f64(&x, 100, 3).unwrap();
    let cfg = IsolationConfig {
        method: IsolationMethod::Extended {
            extension_level: Some(1),
        },
        n_trees: 5,
        ..Default::default()
    };
    roundtrip(Model::Isolation(IsolationForest::fit(&ds, &cfg).unwrap()));

    // A version-1 file (no hyperplane and range sections) still loads.
    let standard = IsolationForest::fit(&ds, &IsolationConfig::default()).unwrap();
    let v6 = Model::Isolation(standard.clone()).to_bytes();
    let n = v6.len();
    // ... | hyperplane count u64 | range count u64 | metadata length u64 | checksum u64
    let mut v1 = [&v6[..n - 32], &v6[n - 16..n - 8]].concat();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    let sum = fnv1a(&v1);
    v1.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(Model::from_bytes(&v1).unwrap(), Model::Isolation(standard));
}

#[test]
fn sciforest_roundtrips_and_version_5_extended_forests_load() {
    let x: Vec<f64> = (0..300).map(|i| ((i * 37) % 101) as f64 / 7.0).collect();
    let ds = Dataset::from_row_major_f64(&x, 100, 3).unwrap();
    let sci = IsolationForest::fit(
        &ds,
        &IsolationConfig {
            method: IsolationMethod::SciForest {
                extension_level: None,
                n_hyperplanes: 5,
            },
            n_trees: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(sci.hyperplane_trees.iter().all(|t| !t.ranges.is_empty()));
    roundtrip(Model::Isolation(sci));

    // A version-5 extended forest (no range section) still loads.
    let cfg = IsolationConfig {
        method: IsolationMethod::Extended {
            extension_level: None,
        },
        n_trees: 5,
        ..Default::default()
    };
    let ext = IsolationForest::fit(&ds, &cfg).unwrap();
    let v6 = Model::Isolation(ext.clone()).to_bytes();
    let n = v6.len();
    // ... | range count u64 (0) | metadata length u64 (empty) | checksum u64
    let mut v5 = [&v6[..n - 24], &v6[n - 16..n - 8]].concat();
    v5[8..12].copy_from_slice(&5u32.to_le_bytes());
    let sum = fnv1a(&v5);
    v5.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(Model::from_bytes(&v5).unwrap(), Model::Isolation(ext));
}

#[test]
fn booster_with_target_statistics_roundtrips() {
    let n: usize = 300;
    let codes: Vec<i32> = (0..n).map(|i| ((i * 7) % 40) as i32).collect();
    let x: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 7) % 40 % 3) as f64).collect();
    let mut ds = Dataset::new();
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&codes, 40)),
    )
    .unwrap();
    ds.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
        .unwrap();
    let mut cfg = BoostConfig::default_for(Loss::MultiLogLoss { n_classes: 3 });
    cfg.n_iter = 5;
    let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
    assert_eq!(m.cat_encoding.features.len(), 1);
    assert_eq!(m.feature_importances.len(), 2);
    let back = Model::from_bytes(&Model::Boost(m.clone()).to_bytes()).unwrap();
    let Model::Boost(b) = &back else {
        panic!("kind")
    };
    assert_eq!(
        b.predict(&ds, None, 1).unwrap(),
        m.predict(&ds, None, 1).unwrap()
    );
    roundtrip(back);
}

#[test]
fn booster_with_combinations_roundtrips_and_version_7_boosters_load() {
    let n: usize = 400;
    let a: Vec<i32> = (0..n).map(|i| (i % 6) as i32).collect();
    let b: Vec<i32> = (0..n).map(|i| (i / 6 % 7) as i32).collect();
    let y: Vec<f64> = (0..n).map(|i| ((a[i] * b[i]) % 5) as f64).collect();
    let mut ds = Dataset::new();
    ds.push(
        "a",
        ColumnData::Categorical(CategoricalView::from_i32(&a, 6)),
    )
    .unwrap();
    ds.push(
        "b",
        ColumnData::Categorical(CategoricalView::from_i32(&b, 7)),
    )
    .unwrap();
    let mut cfg = BoostConfig::default_for(Loss::SquaredError);
    cfg.n_iter = 10;
    cfg.cat_combinations = CatCombinations::UpTo(2);
    let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
    assert_eq!(m.cat_encoding.combinations.len(), 1);
    let back = Model::from_bytes(&Model::Boost(m.clone()).to_bytes()).unwrap();
    assert_eq!(back, Model::Boost(m.clone()));
    roundtrip(back);
    // Version 7 boosters end before the (empty) combination count.
    cfg.cat_combinations = CatCombinations::UpTo(1);
    let plain = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
    let (v8, plain) = as_version_10(Model::Boost(plain));
    let n = v8.len();
    // ... | combination count u64 (0) | metadata length u64 (empty) | checksum u64
    let mut v7 = [&v8[..n - 24], &v8[n - 16..n - 8]].concat();
    v7[8..12].copy_from_slice(&7u32.to_le_bytes());
    let sum = fnv1a(&v7);
    v7.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(Model::from_bytes(&v7).unwrap(), plain);
}

#[test]
fn booster_with_counters_roundtrips_and_version_8_boosters_load() {
    let n: usize = 300;
    let codes: Vec<i32> = (0..n).map(|i| ((i * 7) % 40) as i32).collect();
    let y: Vec<f64> = (0..n).map(|i| f64::from((i * 7) % 40 < 15)).collect();
    let mut ds = Dataset::new();
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&codes, 40)),
    )
    .unwrap();
    let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
    cfg.n_iter = 5;
    cfg.cat_priors = vec![0.0, 1.0];
    cfg.cat_counter = true;
    let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
    assert_eq!(m.cat_encoding.features[0].n_columns(), 3);
    let back = Model::from_bytes(&Model::Boost(m.clone()).to_bytes()).unwrap();
    assert_eq!(back, Model::Boost(m));
    roundtrip(back);
    // Version 8 boosters end before the frequency flags (one per encoded feature).
    cfg.cat_counter = false;
    let plain = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
    let (v9, plain) = as_version_10(Model::Boost(plain));
    let n = v9.len();
    // ... | flag u8 (0) | metadata length u64 (empty) | checksum u64
    assert_eq!(v9[n - 17], 0);
    let mut v8 = [&v9[..n - 17], &v9[n - 16..n - 8]].concat();
    v8[8..12].copy_from_slice(&8u32.to_le_bytes());
    let sum = fnv1a(&v8);
    v8.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(Model::from_bytes(&v8).unwrap(), plain);
}

#[test]
fn target_encoder_roundtrips() {
    use bamboo_forest_core::models::encoder::{TargetEncoderConfig, TargetEncoderModel};
    let codes: Vec<i32> = (0..200).map(|i| (i * 7) % 30).collect();
    let y: Vec<f64> = codes.iter().map(|&c| f64::from(c % 4)).collect();
    let mut ds = Dataset::new();
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&codes, 30)),
    )
    .unwrap();
    let m = TargetEncoderModel::fit(&ds, &y, &TargetEncoderConfig::default()).unwrap();
    let back = Model::from_bytes(&Model::TargetEncoder(m.clone()).to_bytes()).unwrap();
    let Model::TargetEncoder(b) = &back else {
        panic!("kind")
    };
    assert_eq!(b, &m);
    assert_eq!(b.ordered(&ds, &y).unwrap(), m.ordered(&ds, &y).unwrap());
    roundtrip(back);
}

#[test]
fn frequency_encoder_counts_and_roundtrips() {
    use bamboo_forest_core::models::encoder::{FrequencyEncoderConfig, FrequencyEncoderModel};
    let codes: Vec<i32> = vec![0, 0, 0, 1, -1, 2, 2, 0];
    let mut ds = Dataset::new();
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&codes, 3)),
    )
    .unwrap();
    let m = FrequencyEncoderModel::fit(&ds, &FrequencyEncoderConfig::default()).unwrap();
    let out = m.transform(&ds, 1).unwrap();
    assert_eq!(out, vec![0.5, 0.5, 0.5, 0.125, 0.125, 0.25, 0.25, 0.5]);
    let counts = FrequencyEncoderModel::fit(&ds, &FrequencyEncoderConfig { normalize: false })
        .unwrap()
        .transform(&ds, 1)
        .unwrap();
    assert_eq!(counts[0], 4.0);
    let back = Model::from_bytes(&Model::FrequencyEncoder(m.clone()).to_bytes()).unwrap();
    assert_eq!(back, Model::FrequencyEncoder(m));
    roundtrip(back);
}

#[test]
fn quantile_forest_roundtrips_and_version_4_forests_load() {
    let x: Vec<f64> = (0..400).map(|i| ((i * 37) % 101) as f64 / 7.0).collect();
    let y: Vec<f64> = (0..400).map(|i| x[i] + ((i * 13) % 7) as f64).collect();
    let ds = Dataset::from_row_major_f64(&x, 400, 1).unwrap();
    let mut cfg = ForestConfig::default_for(ForestTask::Regression { n_targets: 1 });
    cfg.n_trees = 5;
    cfg.store_leaf_targets = true;
    let qrf =
        RandomForest::fit(&ds, &y, None, ForestTask::Regression { n_targets: 1 }, &cfg).unwrap();
    assert_eq!(qrf.leaf_targets.len(), 5);
    roundtrip(Model::Forest(qrf));

    // A version-4 file (no leaf-target section) still loads.
    cfg.store_leaf_targets = false;
    let mut plain =
        RandomForest::fit(&ds, &y, None, ForestTask::Regression { n_targets: 1 }, &cfg).unwrap();
    let with_bags = plain.clone();
    plain.bags = None;
    let v7 = Model::Forest(plain.clone()).to_bytes();
    let n = v7.len();
    // ... | leaf-target count u64 (0) | bags flag u8 (0) | metadata length u64 | checksum u64
    let mut v4 = [&v7[..n - 25], &v7[n - 16..n - 8]].concat();
    v4[8..12].copy_from_slice(&4u32.to_le_bytes());
    let sum = fnv1a(&v4);
    v4.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(
        Model::from_bytes(&v4).unwrap(),
        Model::Forest(plain.clone())
    );

    // A version-6 file (no bags section) loads without bags.
    let bags = with_bags
        .bags
        .as_ref()
        .expect("bootstrap forests store their bags");
    assert_eq!(bags.seeds.len(), 5);
    roundtrip(Model::Forest(with_bags.clone()));
    let v7 = Model::Forest(with_bags).to_bytes();
    let n = v7.len();
    // bags: flag u8 | rows u64 | bootstrap u8 | fraction f64 | count u64 | seeds
    let section = 1 + 8 + 1 + 8 + 8 + 8 * 5;
    let mut v6 = [&v7[..n - 16 - section], &v7[n - 16..n - 8]].concat();
    v6[8..12].copy_from_slice(&6u32.to_le_bytes());
    let sum = fnv1a(&v6);
    v6.extend_from_slice(&sum.to_le_bytes());
    assert_eq!(Model::from_bytes(&v6).unwrap(), Model::Forest(plain));
}

#[test]
fn geographic_pipeline_models_roundtrip_and_predict_from_raw_columns() {
    use bamboo_forest_core::api;
    // Points in two districts; the label is the district, which no axis-aligned
    // split of lat / lng separates as cleanly as the region feature.
    let mut rng = Rng::new(7);
    let n = 400;
    let lat: Vec<f64> = (0..n).map(|_| 10.0 + rng.next_f64()).collect();
    let lng: Vec<f64> = (0..n).map(|_| 106.0 + rng.next_f64()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| f64::from(lat[i] - 10.0 > lng[i] - 106.0))
        .collect();
    let mut ds = Dataset::new();
    ds.push("lat", ColumnData::Numerical(NumericView::from_f64(&lat)))
        .unwrap();
    ds.push("lng", ColumnData::Numerical(NumericView::from_f64(&lng)))
        .unwrap();
    let pipeline = r#"{"geo": {"points": [{"name": "home", "lat": 0, "lng": 1}], "layers": [
        {"name": "district", "calcer": "region", "ids": ["upper", "lower"], "geometries": [
            "POLYGON ((106 10, 107 11, 106 11, 106 10))",
            "POLYGON ((106 10, 107 10, 107 11, 106 10))"]},
        {"name": "river", "calcer": "distance", "geometries": ["LINESTRING (106 10, 107 11)"]},
        {"name": "bank", "calcer": ["nearest", "distance"], "max_distance": 30000, "ids": ["west", "east"],
         "geometries": ["LINESTRING (106 10, 106 11)", "LINESTRING (107 10, 107 11)"]}]}}"#;
    let params = r#"{"loss": "log_loss", "n_classes": 2, "n_iter": 20, "seed": 1}"#;
    let pipeline = api::fit_pipeline(pipeline, &ds).unwrap();
    let model = api::fit(
        "boost",
        &ds,
        Some(&y),
        None,
        None,
        None,
        None,
        params,
        Some(&pipeline),
    )
    .unwrap();
    assert_eq!(api::kind(&model), "boost");
    let summary = api::summary_json(&model);
    assert!(
        summary
            .contains(r#""feature_names":["lat","lng","home:district","home:river","home:bank","home:bank:distance"]"#)
    );
    assert!(summary.ends_with(r#","n_input_features":2}"#), "{summary}");

    let (p, k) = api::predict(&model, &ds, "predict", None, 1).unwrap();
    assert_eq!(k, 1);
    let acc = p
        .iter()
        .zip(&y)
        .filter(|(p, y)| (**p > 0.5) == (**y > 0.5))
        .count();
    assert!(acc as f64 / n as f64 > 0.98, "accuracy {acc}/{n}");

    roundtrip(model.clone());
    let back = Model::from_bytes(&model.to_bytes()).unwrap();
    assert_eq!(api::predict(&back, &ds, "predict", None, 1).unwrap().0, p);
    // SHAP has one column per raw and derived feature (+ expected value).
    assert_eq!(api::predict(&model, &ds, "shap", None, 1).unwrap().1, 7);
    assert!(bamboo_forest_core::io::onnx::to_onnx(&model).is_err());

    // The derived columns are not passed by the caller.
    let mut wrong = ds.clone();
    wrong
        .push(
            "home:district",
            ColumnData::Numerical(NumericView::from_f64(&lat)),
        )
        .unwrap();
    assert!(api::predict(&model, &wrong, "predict", None, 1).is_err());
}

#[test]
fn text_pipeline_models_roundtrip() {
    use bamboo_forest_core::api;
    use bamboo_forest_core::data::TextBuffer;
    let words = [
        "cheap pills",
        "team meeting",
        "cheap watches",
        "meeting notes",
    ];
    let texts: Vec<&str> = (0..200).map(|i| words[i % 4]).collect();
    let y: Vec<f64> = (0..200).map(|i| f64::from(i % 2 == 0)).collect();
    let x: Vec<f64> = (0..200).map(|i| i as f64).collect();
    let buf = TextBuffer::from_values(texts.iter().map(|t| Some(*t)));
    let mut ds = Dataset::new();
    ds.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
        .unwrap();
    ds.push_text("title", buf.view()).unwrap();
    let params = r#"{"task": "classification", "n_outputs": 2, "n_trees": 10}"#;
    // Text columns without a pipeline are an error.
    assert!(
        api::fit(
            "forest",
            &ds,
            Some(&y),
            None,
            None,
            None,
            None,
            params,
            None
        )
        .is_err()
    );
    let spec = r#"{"text": {"columns": [{"name": "title", "column": 0}]}}"#;
    let p = bamboo_forest_core::features::FeaturePipeline::from_json(spec).unwrap();
    let model = api::fit(
        "forest",
        &ds,
        Some(&y),
        None,
        None,
        None,
        None,
        params,
        Some(&p),
    )
    .unwrap();
    assert!(api::summary_json(&model).contains(
        r#""feature_names":["x","title:cheap","title:meeting","title:notes","title:pills","title:team","title:watches"]"#
    ));
    roundtrip(model.clone());
    let (pred, _) = api::predict(&model, &ds, "predict", None, 1).unwrap();
    let back = Model::from_bytes(&model.to_bytes()).unwrap();
    assert_eq!(
        api::predict(&back, &ds, "predict", None, 1).unwrap().0,
        pred
    );
    // Predicting without the text column is an error.
    let mut no_text = Dataset::new();
    no_text
        .push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
        .unwrap();
    assert!(api::predict(&model, &no_text, "predict", None, 1).is_err());
}

#[test]
fn oblique_models_roundtrip_and_store_the_bin_edges_once() {
    use bamboo_forest_core::tree::{ObliqueConfig, ObliqueSpace, SplitCondition, TreeModel};
    let mut rng = Rng::new(5);
    let n = 400;
    let cols: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..n).map(|_| rng.next_f64()).collect())
        .collect();
    let c: Vec<i32> = (0..n).map(|_| rng.below(4) as i32).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(cols[0][i] - cols[1][i] + 0.1 * c[i] as f64 > 0.0)))
        .collect();
    let mut ds = Dataset::new();
    for (j, x) in cols.iter().enumerate() {
        ds.push(
            format!("x{j}"),
            ColumnData::Numerical(NumericView::from_f64(x)),
        )
        .unwrap();
    }
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&c, 4)),
    )
    .unwrap();
    let oblique = |space| {
        Some(ObliqueConfig {
            space,
            features: Some(2.0),
            projections: None,
        })
    };
    let count_oblique = |trees: &[TreeModel]| {
        trees
            .iter()
            .map(|t| match t {
                TreeModel::Standard(t) => t
                    .nodes
                    .iter()
                    .filter(|n| {
                        n.split
                            .as_ref()
                            .is_some_and(|s| matches!(s.condition, SplitCondition::Oblique(_)))
                    })
                    .count(),
                TreeModel::Oblivious(t) => t
                    .splits
                    .iter()
                    .filter(|s| matches!(s.condition, SplitCondition::Oblique(_)))
                    .count(),
            })
            .sum::<usize>()
    };

    let task = ForestTask::Classification { n_classes: 2 };
    let mut fc = ForestConfig::default_for(task);
    fc.n_trees = 10;
    fc.tree.oblique = oblique(ObliqueSpace::Bin);
    let forest = RandomForest::fit(&ds, &y, None, task, &fc).unwrap();
    assert!(count_oblique(&forest.trees) > 10);
    let bytes = Model::Forest(forest.clone()).to_bytes();
    let back = Model::from_bytes(&bytes).unwrap();
    let Model::Forest(f) = &back else {
        panic!("kind")
    };
    assert_eq!(f.predict(&ds, 1).unwrap(), forest.predict(&ds, 1).unwrap());
    // The bin edges of feature 0 appear once in the file, however many splits read them.
    let edges = match &forest.trees.iter().find_map(|t| match t {
        TreeModel::Standard(t) => t.nodes.iter().find_map(|n| match &n.split {
            Some(s) => match &s.condition {
                SplitCondition::Oblique(p) => Some(p.clone()),
                _ => None,
            },
            None => None,
        }),
        TreeModel::Oblivious(_) => None,
    }) {
        Some(p) => match &p.values {
            bamboo_forest_core::tree::ProjectionValues::Bin { edges, .. } => edges.0[0].clone(),
            _ => panic!("bin space"),
        },
        None => panic!("an oblique split"),
    };
    let needle: Vec<u8> = edges[..8].iter().flat_map(|e| e.to_le_bytes()).collect();
    let hits = bytes.windows(needle.len()).filter(|w| *w == needle).count();
    assert_eq!(hits, 1);
    roundtrip(back);

    let mut bc = BoostConfig::default_for(Loss::BinaryLogLoss);
    bc.n_iter = 10;
    bc.tree.oblique = oblique(ObliqueSpace::Raw);
    let m = Booster::fit(&ds, &y, None, None, &bc).unwrap();
    assert!(count_oblique(&m.trees) > 0);
    let back = Model::from_bytes(&Model::Boost(m.clone()).to_bytes()).unwrap();
    let Model::Boost(b) = &back else {
        panic!("kind")
    };
    assert_eq!(
        b.predict(&ds, None, 1).unwrap(),
        m.predict(&ds, None, 1).unwrap()
    );
    roundtrip(back);

    let mut pc = ProbRegConfig::default_for(Distribution::Normal);
    pc.n_iter = 5;
    pc.tree.oblique = oblique(ObliqueSpace::Standardized);
    let pr = ProbabilisticRegressor::fit(&ds, &cols[2], None, None, None, &pc).unwrap();
    roundtrip(Model::ProbReg(pr));
}

/// A booster's or probabilistic regressor's bytes in format 10 (no training
/// log), and the model that file loads as.
fn as_version_10(m: Model) -> (Vec<u8>, Model) {
    let m = match m {
        Model::Boost(mut b) => {
            b.log = TrainingLog::default();
            Model::Boost(b)
        }
        Model::ProbReg(mut p) => {
            p.log = TrainingLog::default();
            Model::ProbReg(p)
        }
        other => panic!("no training log in {other:?}"),
    };
    let v11 = m.to_bytes();
    let n = v11.len();
    // ... | empty log: empty loss name, flag, two empty lists, no metric
    // (33 bytes) | metadata length u64 (empty) | checksum u64
    const LOG: usize = 8 + 1 + 2 * 8 + 8;
    let mut v10 = [&v11[..n - 16 - LOG], &v11[n - 16..n - 8]].concat();
    v10[8..12].copy_from_slice(&10u32.to_le_bytes());
    let sum = fnv1a(&v10);
    v10.extend_from_slice(&sum.to_le_bytes());
    (v10, m)
}

#[test]
fn training_logs_roundtrip_and_version_10_files_load() {
    let (x, _, y) = data();
    let ds = Dataset::from_row_major_f64(&x, x.len(), 1).unwrap();
    let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
    cfg.n_iter = 5;
    cfg.eval_metrics = vec![Metric::Auc, Metric::LogLoss];
    let eval = EvalSet {
        data: &ds,
        y: &y,
        sample_weight: None,
        group: None,
    };
    let b = Booster::fit(&ds, &y, None, Some(eval), &cfg).unwrap();
    assert_eq!(b.log.train_loss.len(), 5);
    assert_eq!(b.log.metrics.len(), 2);
    assert_eq!(b.log.metrics[1].values.len(), 5);
    let mut pcfg = ProbRegConfig::default_for(Distribution::Normal);
    pcfg.n_iter = 5;
    let p = ProbabilisticRegressor::fit(&ds, &x, None, None, None, &pcfg).unwrap();
    assert!(!p.log.train_loss.is_empty());
    for m in [Model::Boost(b), Model::ProbReg(p)] {
        roundtrip(m.clone());
        let (v10, old) = as_version_10(m);
        assert_eq!(Model::from_bytes(&v10).unwrap(), old);
    }
}
