//! Distributed fits grow the model a single machine grows from all the rows.

use super::*;
use crate::api;
use crate::collective::{InProc, Listener, Single, Tcp, TcpOptions};
use crate::data::{CategoricalView, ColumnData, NumericView};
use crate::rng::Rng;

/// Rows of a regression / classification problem: three numerical features
/// (one with missing values) and a 5-category feature.
struct Data {
    x: Vec<Vec<f64>>,
    c: Vec<i32>,
    y_reg: Vec<f64>,
    y_cls: Vec<f64>,
    y_multi: Vec<f64>,
    w: Vec<f64>,
}

fn data(n: usize, seed: u64) -> Data {
    let mut rng = Rng::new(seed);
    let x: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            (0..n)
                .map(|_| {
                    let v = rng.normal();
                    if j == 2 && rng.next_f64() < 0.1 {
                        f64::NAN
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect();
    let c: Vec<i32> = (0..n).map(|_| rng.below(5) as i32).collect();
    let y_reg: Vec<f64> = (0..n)
        .map(|i| {
            let x2 = if x[2][i].is_nan() { 0.5 } else { x[2][i] };
            x[0][i] * 2.0
                + (x[1][i] * 3.0).sin()
                + 0.5 * x2
                + 0.3 * f64::from(c[i])
                + 0.1 * rng.normal()
        })
        .collect();
    let y_cls = y_reg
        .iter()
        .map(|&v| f64::from(u8::from(v > 0.5)))
        .collect();
    let y_multi = y_reg
        .iter()
        .map(|&v| {
            if v < -0.5 {
                0.0
            } else if v < 1.0 {
                1.0
            } else {
                2.0
            }
        })
        .collect();
    let w = (0..n).map(|_| 0.5 + rng.next_f64()).collect();
    Data {
        x,
        c,
        y_reg,
        y_cls,
        y_multi,
        w,
    }
}

fn dataset(d: &Data, rows: std::ops::Range<usize>) -> Dataset<'_> {
    let mut ds = Dataset::new();
    for (j, col) in d.x.iter().enumerate() {
        ds.push(
            format!("x{j}"),
            ColumnData::Numerical(NumericView::from_f64(&col[rows.clone()])),
        )
        .unwrap();
    }
    ds.push(
        "c",
        ColumnData::Categorical(CategoricalView::from_i32(&d.c[rows], 5)),
    )
    .unwrap();
    ds
}

/// Contiguous shards of `0..n` for `world` workers (sizes deliberately uneven,
/// one may be empty).
fn shards(n: usize, world: usize) -> Vec<std::ops::Range<usize>> {
    let mut cuts = vec![0];
    for r in 1..world {
        cuts.push((n * r * r / (world * world)).min(n));
    }
    cuts.push(n);
    cuts.windows(2).map(|w| w[0]..w[1]).collect()
}

/// Fit `kind` on `world` in-process workers, each pushing its rows in chunks.
#[allow(clippy::too_many_arguments)]
fn fit_workers(
    d: &Data,
    y: &[f64],
    y_width: usize,
    weighted: bool,
    kind: &str,
    params: &str,
    world: usize,
    eval: Option<(&Dataset<'_>, &[f64])>,
) -> Result<Vec<Model>> {
    let opts = |_: usize| FitOptions {
        force_distributed: true,
        ..FitOptions::default()
    };
    fit_workers_with(d, y, y_width, weighted, kind, params, world, eval, &opts)
}

/// [`fit_workers`] with options chosen per worker (by rank).
#[allow(clippy::too_many_arguments)]
fn fit_workers_with(
    d: &Data,
    y: &[f64],
    y_width: usize,
    weighted: bool,
    kind: &str,
    params: &str,
    world: usize,
    eval: Option<(&Dataset<'_>, &[f64])>,
    opts: &(dyn Fn(usize) -> FitOptions + Sync),
) -> Result<Vec<Model>> {
    let n = d.c.len();
    let plan = Plan::fit(kind, &dataset(d, 0..n), params)?;
    let plan = Plan::from_bytes(&plan.to_bytes())?;
    let comms = InProc::group(world, 4);
    std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .iter()
            .zip(shards(n, world))
            .enumerate()
            .map(|(rank, (comm, rows))| {
                let plan = &plan;
                let opts = opts(rank);
                s.spawn(move || {
                    let mut shard = Shard::new(plan)?;
                    // Chunks of 97 rows, as a framework streams batches.
                    let mut at = rows.start;
                    while at < rows.end {
                        let end = (at + 97).min(rows.end);
                        let w = weighted.then(|| &d.w[at..end]);
                        shard.push(
                            plan,
                            &dataset(d, at..end),
                            &y[at * y_width..end * y_width],
                            w,
                        )?;
                        at = end;
                    }
                    let ev = eval.map(|(data, y)| api::Eval {
                        data,
                        y,
                        sample_weight: None,
                        group: None,
                        y_upper: None,
                    });
                    fit(plan, &shard, ev, comm, &opts)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn predict(m: &Model, ds: &Dataset<'_>) -> Vec<f64> {
    api::predict(m, ds, "predict", None, 1).unwrap().0
}

fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
        .fold(0.0, f64::max);
    assert!(worst <= tol, "{what}: max relative difference {worst}");
}

/// Every worker holds the same model; it predicts like `reference`.
fn check(models: &[Model], reference: &Model, ds: &Dataset<'_>, tol: f64, what: &str) {
    let first = &models[0];
    for m in models {
        assert_eq!(m, first, "{what}: workers disagree");
    }
    assert_close(&predict(first, ds), &predict(reference, ds), tol, what);
}

fn standalone(d: &Data, y: &[f64], weighted: bool, kind: &str, params: &str) -> Model {
    let n = d.c.len();
    let w = weighted.then_some(&d.w[..]);
    api::fit(
        kind,
        &dataset(d, 0..n),
        Some(y),
        None,
        w,
        None,
        None,
        params,
        None,
    )
    .unwrap()
}

#[test]
fn forests_without_row_sampling_match_the_standalone_fit() {
    let d = data(1500, 1);
    let all = dataset(&d, 0..1500);
    for (task, y, extra) in [
        ("regression", &d.y_reg, ""),
        ("classification", &d.y_multi, r#","n_outputs":3"#),
    ] {
        // max_features < all: features are drawn at every node, so the draws
        // (and the "does this feature vary" checks) must agree across workers.
        // Leaves of at least 25 rows: in tiny nodes several splits often tie
        // exactly, and summation order (different with workers) picks among them.
        // Distributed fits grow adaptive leaves when `honest` is not given; the
        // standalone classifier would be honest by default.
        let params = format!(
            r#"{{"task":"{task}","n_trees":12,"bootstrap":false,"max_features":"sqrt",
                "min_samples_leaf":25,"max_depth":8,"seed":5{extra}}}"#
        );
        let adaptive = params.replacen('{', r#"{"honest":false,"#, 1);
        let reference = standalone(&d, y, true, "forest", &adaptive);
        for world in [1, 3, 4] {
            let models = fit_workers(&d, y, 1, true, "forest", &params, world, None).unwrap();
            check(
                &models,
                &reference,
                &all,
                1e-9,
                &format!("{task}, {world} workers"),
            );
        }
    }
}

#[test]
fn bootstrap_forests_do_not_depend_on_the_number_of_workers() {
    let d = data(1200, 2);
    let all = dataset(&d, 0..1200);
    let params = r#"{"task":"classification","n_outputs":2,"n_trees":16,"oob_score":true,
                     "max_samples":0.7,"min_samples_leaf":10,"seed":3}"#;
    let one = fit_workers(&d, &d.y_cls, 1, false, "forest", params, 1, None).unwrap();
    for world in [2, 5] {
        let many = fit_workers(&d, &d.y_cls, 1, false, "forest", params, world, None).unwrap();
        check(&many, &one[0], &all, 1e-9, &format!("{world} workers"));
        let (Model::Forest(a), Model::Forest(b)) = (&many[0], &one[0]) else {
            panic!("forests expected");
        };
        assert!((a.oob_score.unwrap() - b.oob_score.unwrap()).abs() < 1e-12);
        assert!(a.oob_score.unwrap() > 0.8, "oob {:?}", a.oob_score);
    }
    // Statistically the Poisson bootstrap matches the standalone one.
    let reference = standalone(&d, &d.y_cls, false, "forest", params);
    let (Model::Forest(a), Model::Forest(b)) = (&one[0], &reference) else {
        panic!("forests expected");
    };
    assert!((a.oob_score.unwrap() - b.oob_score.unwrap()).abs() < 0.03);
}

#[test]
fn regression_forest_oob_score_is_reduced_exactly() {
    let d = data(900, 3);
    let params =
        r#"{"task":"regression","n_trees":10,"oob_score":true,"min_samples_leaf":20,"seed":1}"#;
    let one = fit_workers(&d, &d.y_reg, 1, true, "forest", params, 1, None).unwrap();
    let many = fit_workers(&d, &d.y_reg, 1, true, "forest", params, 3, None).unwrap();
    let (Model::Forest(a), Model::Forest(b)) = (&one[0], &many[0]) else {
        panic!("forests expected");
    };
    assert!((a.oob_score.unwrap() - b.oob_score.unwrap()).abs() < 1e-9);
    assert!(a.oob_score.unwrap() > 0.5);
}

#[test]
fn boosting_without_row_sampling_matches_the_standalone_fit() {
    let d = data(1500, 4);
    let all = dataset(&d, 0..1500);
    // `random_strength` with monotone constraints: split_noise_does_not_depend_on_rounding.
    let cases: [(&str, &[f64], &str); 8] = [
        ("noise", &d.y_reg, r#""random_strength":0.5"#),
        ("oblivious", &d.y_reg, r#""growth":"oblivious""#),
        (
            "depthwise",
            &d.y_reg,
            r#""growth":"depthwise","max_depth":5"#,
        ),
        (
            "leafwise",
            &d.y_reg,
            r#""growth":"leafwise","max_leaves":20,"max_depth":null"#,
        ),
        ("binary", &d.y_cls, r#""loss":"log_loss""#),
        (
            "multiclass",
            &d.y_multi,
            r#""loss":"log_loss","n_classes":3"#,
        ),
        // Quantile losses: exact reduced quantiles for the initial score and
        // the refitted leaves.
        (
            "quantile",
            &d.y_reg,
            r#""loss":"quantile","loss_param":0.7"#,
        ),
        ("monotone", &d.y_reg, r#""monotone_constraints":"1,0,0,0""#),
    ];
    for (what, y, extra) in cases {
        let params =
            format!(r#"{{"n_iter":25,"subsample":1.0,"cat_encoding":"native","seed":2,{extra}}}"#);
        let reference = standalone(&d, y, true, "boost", &params);
        for world in [2, 3] {
            let models = fit_workers(&d, y, 1, true, "boost", &params, world, None).unwrap();
            check(
                &models,
                &reference,
                &all,
                1e-7,
                &format!("{what}, {world} workers"),
            );
        }
    }
}

#[test]
fn sampled_boosting_does_not_depend_on_the_number_of_workers() {
    let d = data(1500, 5);
    let all = dataset(&d, 0..1500);
    for sampling in ["uniform", "mvs"] {
        let params = format!(
            r#"{{"n_iter":30,"subsample":0.6,"sampling":"{sampling}","cat_encoding":"native",
                "seed":9}}"#
        );
        let one = fit_workers(&d, &d.y_reg, 1, false, "boost", &params, 1, None).unwrap();
        for world in [2, 4] {
            let many = fit_workers(&d, &d.y_reg, 1, false, "boost", &params, world, None).unwrap();
            check(
                &many,
                &one[0],
                &all,
                1e-7,
                &format!("{sampling}, {world} workers"),
            );
        }
    }
}

#[test]
fn early_stopping_stops_where_the_standalone_fit_stops() {
    let d = data(1600, 6);
    let train = dataset(&d, 0..1200);
    let valid = dataset(&d, 1200..1600);
    let params = r#"{"n_iter":400,"learning_rate":0.3,"early_stopping_rounds":10,
                     "subsample":1.0,"cat_encoding":"native","seed":1}"#;
    let y_valid = &d.y_reg[1200..1600];
    let reference = api::fit(
        "boost",
        &train,
        Some(&d.y_reg[..1200]),
        None,
        None,
        None,
        Some(api::Eval {
            data: &valid,
            y: y_valid,
            sample_weight: None,
            group: None,
            y_upper: None,
        }),
        params,
        None,
    )
    .unwrap();
    let head = Data {
        x: d.x.iter().map(|c| c[..1200].to_vec()).collect(),
        c: d.c[..1200].to_vec(),
        y_reg: d.y_reg[..1200].to_vec(),
        y_cls: Vec::new(),
        y_multi: Vec::new(),
        w: Vec::new(),
    };
    let models = fit_workers(
        &head,
        &head.y_reg,
        1,
        false,
        "boost",
        params,
        3,
        Some((&valid, y_valid)),
    )
    .unwrap();
    let (Model::Boost(a), Model::Boost(b)) = (&models[0], &reference) else {
        panic!("boosters expected");
    };
    assert!(b.trees.len() < 400, "the reference stops early");
    assert_eq!(a.best_iteration, b.best_iteration);
    assert_close(&a.eval_history, &b.eval_history, 1e-7, "eval history");
    // The training loss sums every worker's rows.
    assert_eq!(a.log.train_loss.len(), b.log.train_loss.len());
    assert_close(&a.log.train_loss, &b.log.train_loss, 1e-7, "training loss");
    assert_close(&a.log.eval_loss, &b.log.eval_loss, 1e-7, "eval loss");
}

#[test]
fn a_stop_hook_runs_on_the_first_worker_and_every_worker_follows_it() {
    use crate::metrics::{Progress, StopHook};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let d = data(900, 12);
    let valid = dataset(&d, 600..900);
    let head = Data {
        x: d.x.iter().map(|c| c[..600].to_vec()).collect(),
        c: d.c[..600].to_vec(),
        y_reg: d.y_reg[..600].to_vec(),
        y_cls: Vec::new(),
        y_multi: Vec::new(),
        w: Vec::new(),
    };
    let params = r#"{"n_iter":60,"subsample":1.0,"cat_encoding":"native",
                     "eval_metric":"rmse,mae","seed":2}"#;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    // A rule with state: only one worker may run it, or the workers would
    // disagree.
    let hook = StopHook(Arc::new(move |p: &Progress<'_>| {
        assert_eq!(p.eval_metrics.len(), 2);
        let n = counter.fetch_add(1, Ordering::SeqCst);
        Ok((n == 9).then(|| p.iteration - 2))
    }));
    let opts = |_: usize| FitOptions {
        force_distributed: true,
        stop: Some(hook.clone()),
        ..FitOptions::default()
    };
    let y_valid = &d.y_reg[600..900];
    let models = fit_workers_with(
        &head,
        &head.y_reg,
        1,
        false,
        "boost",
        params,
        3,
        Some((&valid, y_valid)),
        &opts,
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 10, "called by one worker");
    for m in &models {
        let Model::Boost(b) = m else {
            panic!("boosters expected")
        };
        assert_eq!((b.trees.len(), b.best_iteration), (8, Some(7)));
        assert_eq!(b.log.metrics.len(), 2);
    }
    assert!(models.windows(2).all(|w| w[0] == w[1]));
    // A failing rule fails every worker.
    let fail = StopHook(Arc::new(|_: &Progress<'_>| {
        Err(crate::error::BambooForestError::InvalidParameter(
            "user rule".into(),
        ))
    }));
    let opts = |_: usize| FitOptions {
        force_distributed: true,
        stop: Some(fail.clone()),
        ..FitOptions::default()
    };
    let out = fit_workers_with(
        &head,
        &head.y_reg,
        1,
        false,
        "boost",
        params,
        3,
        Some((&valid, y_valid)),
        &opts,
    );
    assert!(out.is_err());
}

#[test]
fn unsupported_parameters_are_named_before_any_work() {
    let d = data(200, 7);
    let ds = dataset(&d, 0..200);
    let err = |kind: &str, params: &str| Plan::fit(kind, &ds, params).unwrap_err().to_string();
    assert!(
        err(
            "boost",
            r#"{"boosting_type":"ordered","cat_encoding":"native"}"#
        )
        .contains("ordered")
    );
    assert!(err("boost", r#"{"cat_encoding":"target"}"#).contains("cat_encoding='native'"));
    assert!(err("forest", r#"{"store_leaf_targets":true}"#).contains("store_leaf_targets"));
    assert!(err("forest", r#"{"honest":true}"#).contains("honest"));
    // Honest leaves by default (classification) fall back to adaptive leaves.
    assert!(Plan::fit("forest", &ds, r#"{"task":"classification"}"#).is_ok());
    assert!(err("forest", r#"{"oblique":true}"#).contains("oblique"));
    assert!(err("boost", r#"{"oblique":true}"#).contains("oblique"));
    assert!(err("forest", r#"{"binning":"exact"}"#).contains("exact"));
    assert!(err("isolation", "{}").contains("forest"));
    // Five categories stay native splits under "auto".
    assert!(Plan::fit("boost", &ds, "{}").is_ok());
}

#[test]
fn every_worker_reports_the_same_first_problem() {
    let d = data(600, 8);
    let mut y = d.y_cls.clone();
    y[500] = 2.0; // not a binary label, on the last worker only
    let results = fit_workers(
        &d,
        &y,
        1,
        false,
        "boost",
        r#"{"loss":"log_loss","cat_encoding":"native"}"#,
        3,
        None,
    );
    let err = results.unwrap_err().to_string();
    assert!(err.contains("worker 2") && err.contains("binary"), "{err}");
}

#[test]
fn a_memory_limit_too_small_for_one_tree_fails_on_every_worker() {
    let d = data(600, 9);
    let n = 600;
    let plan = Plan::fit("forest", &dataset(&d, 0..n), r#"{"n_trees":4}"#).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    shard
        .push(&plan, &dataset(&d, 0..n), &d.y_reg, None)
        .unwrap();
    assert!(shard.memory_bytes() >= n * (4 + 8));
    let opts = FitOptions {
        memory_limit: Some(1000),
        ..FitOptions::default()
    };
    let err = fit(&plan, &shard, None, &Single, &opts)
        .unwrap_err()
        .to_string();
    assert!(err.contains("memory_limit"), "{err}");
    // A generous limit fits.
    let opts = FitOptions {
        memory_limit: Some(1 << 30),
        ..FitOptions::default()
    };
    assert!(fit(&plan, &shard, None, &Single, &opts).is_ok());
}

#[test]
fn workers_with_different_memory_limits_grow_trees_alike() {
    // Trees are assigned to lanes by their number: a worker that can afford
    // fewer concurrent trees must lower the count everywhere, or the workers
    // would reduce different trees together.
    let d = data(900, 12);
    let all = dataset(&d, 0..900);
    let params = r#"{"task":"classification","n_outputs":2,"n_trees":12,"max_samples":0.8,
                     "min_samples_leaf":10,"seed":5,"n_jobs":4}"#;
    let one = fit_workers(&d, &d.y_cls, 1, false, "forest", params, 1, None).unwrap();
    let plan = Plan::fit("forest", &all, params).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    shard
        .push(&plan, &dataset(&d, 0..300), &d.y_cls[..300], None)
        .unwrap();
    let cfg = Config::parse("forest", params).unwrap();
    let (fixed, per_tree) = memory_estimate(&cfg, &shard);
    // Rank 1 can grow a single tree at a time, the others four.
    let tight = |rank: usize| FitOptions {
        force_distributed: true,
        memory_limit: (rank == 1).then_some(fixed + per_tree + per_tree / 2),
        ..FitOptions::default()
    };
    let many = fit_workers_with(&d, &d.y_cls, 1, false, "forest", params, 3, None, &tight).unwrap();
    check(&many, &one[0], &all, 1e-9, "uneven memory limits");
}

#[test]
fn workers_connected_by_tcp_grow_the_same_model() {
    let d = data(800, 10);
    let n = 800;
    let params = r#"{"n_iter":15,"cat_encoding":"native","seed":4}"#;
    let plan = Plan::fit("boost", &dataset(&d, 0..n), params).unwrap();
    let world = 3;
    let listeners: Vec<Listener> = (0..world)
        .map(|_| Listener::bind("127.0.0.1:0", "127.0.0.1").unwrap())
        .collect();
    let peers: Vec<String> = listeners.iter().map(|l| l.address().to_string()).collect();
    let topts = TcpOptions {
        lanes: 2,
        timeout: std::time::Duration::from_secs(30),
        session: 1,
    };
    let models: Vec<Model> = std::thread::scope(|s| {
        let handles: Vec<_> = listeners
            .into_iter()
            .zip(shards(n, world))
            .enumerate()
            .map(|(rank, (l, rows))| {
                let (plan, peers, d) = (&plan, &peers, &d);
                s.spawn(move || {
                    let comm = Tcp::connect(l, rank, peers, &topts).unwrap();
                    let mut shard = Shard::new(plan).unwrap();
                    shard
                        .push(plan, &dataset(d, rows.clone()), &d.y_reg[rows], None)
                        .unwrap();
                    fit(plan, &shard, None, &comm, &FitOptions::default()).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let inproc = fit_workers(&d, &d.y_reg, 1, false, "boost", params, world, None).unwrap();
    check(
        &models,
        &inproc[0],
        &dataset(&d, 0..n),
        1e-12,
        "tcp vs in-process",
    );
}

/// Fit with chunks of 97 rows dealt to workers round-robin (chunk `j` to worker
/// `j % world`), each worker's rows reversed, rows numbered by their position
/// in the data set.
fn fit_dealt(d: &Data, y: &[f64], kind: &str, params: &str, world: usize) -> Result<Vec<Model>> {
    let n = d.c.len();
    let plan = Plan::fit(kind, &dataset(d, 0..n), params)?;
    let comms = InProc::group(world, 4);
    let opts = FitOptions {
        force_distributed: true,
        ..FitOptions::default()
    };
    let chunks: Vec<std::ops::Range<usize>> =
        (0..n).step_by(97).map(|a| a..(a + 97).min(n)).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .iter()
            .enumerate()
            .map(|(rank, comm)| {
                let (plan, chunks, opts) = (&plan, &chunks, &opts);
                s.spawn(move || {
                    let mut shard = Shard::new(plan)?;
                    for r in chunks.iter().skip(rank).step_by(world).rev() {
                        // Rows of the chunk in reverse order, with their numbers.
                        let rows: Vec<usize> = r.clone().rev().collect();
                        let ids: Vec<u64> = rows.iter().map(|&i| i as u64).collect();
                        let ys: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
                        let sub = Data {
                            x: d.x
                                .iter()
                                .map(|col| rows.iter().map(|&i| col[i]).collect())
                                .collect(),
                            c: rows.iter().map(|&i| d.c[i]).collect(),
                            y_reg: Vec::new(),
                            y_cls: Vec::new(),
                            y_multi: Vec::new(),
                            w: Vec::new(),
                        };
                        shard.push_keyed(
                            plan,
                            &dataset(&sub, 0..rows.len()),
                            &ys,
                            None,
                            ChunkKeys::Ids(&ids),
                            None,
                        )?;
                    }
                    fit(plan, &shard, None, comm, opts)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

#[test]
fn numbered_rows_sample_alike_whatever_worker_holds_them() {
    let d = data(1000, 21);
    let all = dataset(&d, 0..1000);
    let forest = r#"{"task":"classification","n_outputs":2,"n_trees":8,"oob_score":true,
                     "min_samples_leaf":10,"seed":7}"#;
    let mvs = r#"{"loss":"squared_error","n_iter":15,"subsample":0.6,"sampling":"mvs","seed":7}"#;
    let uniform = r#"{"loss":"squared_error","n_iter":15,"subsample":0.6,"seed":7}"#;
    for (kind, params, y) in [
        ("forest", forest, &d.y_cls),
        ("boost", mvs, &d.y_reg),
        ("boost", uniform, &d.y_reg),
    ] {
        // One worker in data order, rows numbered by position (the default).
        let one = fit_workers(&d, y, 1, false, kind, params, 1, None).unwrap();
        let dealt = fit_dealt(&d, y, kind, params, 3).unwrap();
        check(&dealt, &one[0], &all, 1e-9, &format!("{kind} {params}"));
    }
}

#[test]
fn row_numbers_are_given_everywhere_or_nowhere() {
    let d = data(300, 22);
    let plan = Plan::fit("forest", &dataset(&d, 0..300), r#"{"n_trees":2}"#).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    shard
        .push_keyed(
            &plan,
            &dataset(&d, 0..100),
            &d.y_reg[..100],
            None,
            ChunkKeys::Start(0),
            None,
        )
        .unwrap();
    let err = shard
        .push(&plan, &dataset(&d, 100..200), &d.y_reg[100..200], None)
        .unwrap_err();
    assert!(err.to_string().contains("row numbers"), "{err}");
}

#[test]
fn repeated_or_overflowing_row_numbers_are_refused() {
    let d = data(300, 23);
    let plan = Plan::fit("forest", &dataset(&d, 0..300), r#"{"n_trees":2}"#).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    // Two chunks both numbered from 0: a common mistake (chunk-local numbers).
    for r in [0..150, 150..300] {
        let y = &d.y_reg[r.clone()];
        shard
            .push_keyed(&plan, &dataset(&d, r), y, None, ChunkKeys::Start(0), None)
            .unwrap();
    }
    let err = fit(&plan, &shard, None, &Single, &FitOptions::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("row numbers repeat"), "{err}");
    let err = Shard::new(&plan)
        .unwrap()
        .push_keyed(
            &plan,
            &dataset(&d, 0..10),
            &d.y_reg[..10],
            None,
            ChunkKeys::Start(u64::MAX - 3),
            None,
        )
        .unwrap_err();
    assert!(err.to_string().contains("overflow"), "{err}");
}

#[test]
fn split_noise_does_not_depend_on_rounding() {
    // Thresholds whose gain is zero in exact arithmetic come out of the sums as
    // tiny residues of either sign, which depend on the order of the sums
    // (and on the platform's math library through the data): they must not
    // enter the noisy competition, or the noise stream shifts.
    for seed in 0..12 {
        let d = data(1200, 100 + seed);
        let all = dataset(&d, 0..1200);
        for extra in [
            r#""random_strength":0.5"#,
            r#""random_strength":0.5,"monotone_constraints":"1,0,0,0""#,
        ] {
            let params = format!(
                r#"{{"n_iter":20,"subsample":1.0,"cat_encoding":"native","seed":{seed},{extra}}}"#
            );
            let reference = standalone(&d, &d.y_reg, true, "boost", &params);
            for world in [2, 3] {
                let models =
                    fit_workers(&d, &d.y_reg, 1, true, "boost", &params, world, None).unwrap();
                check(
                    &models,
                    &reference,
                    &all,
                    1e-7,
                    &format!("seed {seed}, {extra}, {world} workers"),
                );
            }
        }
    }
}

/// Relevance labels (0 to 4) and groups of 10 consecutive rows.
fn ranking_targets(d: &Data) -> (Vec<f64>, Vec<u64>) {
    let y = d
        .y_reg
        .iter()
        .map(|v| (v + 2.0).clamp(0.0, 4.0).floor())
        .collect();
    let g = (0..d.y_reg.len()).map(|i| 7 + (i / 10) as u64).collect();
    (y, g)
}

/// Fit `rank` on workers holding the rows between consecutive `cuts`, pushed
/// in chunks of 23 rows numbered by position.
fn fit_ranking(d: &Data, y: &[f64], g: &[u64], params: &str, cuts: &[usize]) -> Vec<Result<Model>> {
    let n = y.len();
    let plan = Plan::fit("rank", &dataset(d, 0..n), params).unwrap();
    let world = cuts.len() - 1;
    let comms = InProc::group(world, 4);
    let opts = FitOptions {
        force_distributed: true,
        ..FitOptions::default()
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .iter()
            .enumerate()
            .map(|(rank, comm)| {
                let (plan, opts) = (&plan, &opts);
                let rows = cuts[rank]..cuts[rank + 1];
                s.spawn(move || {
                    let mut shard = Shard::new(plan)?;
                    let mut at = rows.start;
                    while at < rows.end {
                        let end = (at + 23).min(rows.end);
                        shard.push_keyed(
                            plan,
                            &dataset(d, at..end),
                            &y[at..end],
                            None,
                            ChunkKeys::Start(at as u64),
                            Some(&g[at..end]),
                        )?;
                        at = end;
                    }
                    fit(plan, &shard, None, comm, opts)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

#[test]
fn ranking_matches_the_standalone_fit_when_groups_stay_on_one_worker() {
    let d = data(1500, 6);
    let all = dataset(&d, 0..1500);
    let (y, g) = ranking_targets(&d);
    for loss in ["yetirank", "lambdarank", "xendcg", "query_rmse"] {
        let params = format!(
            r#"{{"loss":"{loss}","n_iter":20,"subsample":1.0,"cat_encoding":"native","seed":3}}"#
        );
        let reference = api::fit(
            "rank",
            &all,
            Some(&y),
            Some(&g),
            None,
            None,
            None,
            &params,
            None,
        )
        .unwrap();
        for cuts in [&[0, 600, 1500][..], &[0, 100, 870, 1500]] {
            let models: Vec<Model> = fit_ranking(&d, &y, &g, &params, cuts)
                .into_iter()
                .collect::<Result<_>>()
                .unwrap();
            check(
                &models,
                &reference,
                &all,
                1e-7,
                &format!("{loss}, cuts {cuts:?}"),
            );
        }
    }
    // Sampled rows draw from their numbers: the same model on 2 or 3 workers.
    let params = r#"{"loss":"lambdarank","n_iter":20,"subsample":0.7,"cat_encoding":"native"}"#;
    let fitted = |cuts: &[usize]| -> Vec<Model> {
        fit_ranking(&d, &y, &g, params, cuts)
            .into_iter()
            .collect::<Result<_>>()
            .unwrap()
    };
    let (two, three) = (fitted(&[0, 700, 1500]), fitted(&[0, 300, 1000, 1500]));
    check(&three, &two[0], &all, 1e-7, "sampled ranking");
}

#[test]
fn a_group_split_across_workers_is_refused_by_every_worker() {
    let d = data(400, 7);
    let (y, g) = ranking_targets(&d);
    let params = r#"{"n_iter":5,"cat_encoding":"native"}"#;
    let out = fit_ranking(&d, &y, &g, params, &[0, 205, 400]);
    let errs: Vec<String> = out
        .into_iter()
        .map(|r| r.unwrap_err().to_string())
        .collect();
    assert!(errs[0].contains("query group 27"), "{errs:?}");
    assert_eq!(errs[0], errs[1]);
    // Groups are required by ranking losses and refused by the others.
    let plan = Plan::fit("rank", &dataset(&d, 0..10), params).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    assert!(
        shard
            .push(&plan, &dataset(&d, 0..10), &y[..10], None)
            .is_err()
    );
    let plan = Plan::fit("boost", &dataset(&d, 0..10), params).unwrap();
    let mut shard = Shard::new(&plan).unwrap();
    let keys = ChunkKeys::Position;
    assert!(
        shard
            .push_keyed(
                &plan,
                &dataset(&d, 0..10),
                &y[..10],
                None,
                keys,
                Some(&g[..10])
            )
            .is_err()
    );
}
