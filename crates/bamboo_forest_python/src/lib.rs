//! Python extension module `bamboo_forest._core`.
//!
//! The binding is deliberately thin: it turns numpy arrays into zero-copy core
//! column views, forwards JSON parameters to `bamboo_forest_core::api` and returns numpy
//! arrays. All estimator logic lives in the Python package (`python/bamboo_forest`) and
//! all algorithmic logic in `bamboo_forest_core`.

mod arrow;
mod distributed;

use bamboo_forest_core::BambooForestError;
use bamboo_forest_core::api;
use bamboo_forest_core::data::{
    CategoricalView, ColumnData, Dataset, NumericBuffer, NumericView, TextBuffer,
};
use bamboo_forest_core::features::FeaturePipeline;
use bamboo_forest_core::importance;
use bamboo_forest_core::inspection;
use bamboo_forest_core::io::Model;
use bamboo_forest_core::metrics::{Progress, StopHook};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyConnectionError, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use std::sync::{Arc, Mutex};

/// Where a stop hook keeps the exception its Python callable raised.
pub(crate) type HookError = Arc<Mutex<Option<PyErr>>>;

/// A Python early stopping callable as a core stop hook. The callable gets
/// `(iteration, loss, train_loss, eval_loss, metric_names, eval_metrics,
/// best_iteration)` and returns `None` or the iteration to keep; an exception
/// it raises (or a wrong return type) is kept in the slot, for `fit` to
/// raise unchanged.
pub(crate) fn stop_hook(f: Option<Py<PyAny>>) -> (Option<StopHook>, HookError) {
    let slot: HookError = Arc::new(Mutex::new(None));
    let hook = f.map(|f| {
        let slot = slot.clone();
        let call = move |p: &Progress<'_>| -> bamboo_forest_core::Result<Option<usize>> {
            Python::attach(|py| {
                let names: Vec<&str> = p.log.metrics.iter().map(|m| m.name.as_str()).collect();
                let args = (
                    p.iteration,
                    p.log.loss.as_str(),
                    p.train_loss,
                    p.eval_loss,
                    names,
                    p.eval_metrics.to_vec(),
                    p.best_iteration,
                );
                f.call1(py, args)
                    .and_then(|v| v.bind(py).extract::<Option<usize>>())
                    .map_err(|e| {
                        *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                        BambooForestError::InvalidParameter(
                            "the early_stopping function raised an exception".into(),
                        )
                    })
            })
        };
        StopHook(Arc::new(call))
    });
    (hook, slot)
}

/// The hook's exception if it raised one, else the core's error.
pub(crate) fn fit_error(e: BambooForestError, slot: &HookError) -> PyErr {
    match slot.lock().unwrap_or_else(|p| p.into_inner()).take() {
        Some(raised) => raised,
        None => to_py_err(e),
    }
}

pub(crate) fn to_py_err(e: BambooForestError) -> PyErr {
    match e {
        BambooForestError::InvalidData(_) | BambooForestError::InvalidParameter(_) => {
            PyValueError::new_err(e.to_string())
        }
        BambooForestError::Unsupported(_) => PyNotImplementedError::new_err(e.to_string()),
        BambooForestError::NotFitted(_) | BambooForestError::Format(_) => {
            PyRuntimeError::new_err(e.to_string())
        }
        BambooForestError::Communication(_) => PyConnectionError::new_err(e.to_string()),
    }
}

/// A borrowed numpy array of one supported dtype.
enum Held<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
    U8(PyReadonlyArray1<'py, u8>),
    /// A text column, copied into an Arrow-layout buffer.
    Text(TextBuffer),
}

pub(crate) struct ColumnSpec<'py> {
    name: String,
    categorical: bool,
    cardinality: u32,
    array: Held<'py>,
}

pub(crate) fn extract_columns<'py>(columns: &Bound<'py, PyList>) -> PyResult<Vec<ColumnSpec<'py>>> {
    let mut out = Vec::with_capacity(columns.len());
    for item in columns.iter() {
        let t = item.cast::<PyTuple>()?;
        let name: String = t.get_item(0)?.extract()?;
        let kind: String = t.get_item(1)?.extract()?;
        let arr = aligned(t.get_item(2)?)?;
        let cardinality: u32 = t.get_item(3)?.extract()?;
        if kind == "text" {
            let list = arr.cast::<PyList>().map_err(|_| {
                PyValueError::new_err(format!("text column '{name}': expected a list"))
            })?;
            let values = list
                .iter()
                .map(|v| {
                    if v.is_none() {
                        Ok(None)
                    } else {
                        v.extract::<String>().map(Some).map_err(|_| {
                            PyValueError::new_err(format!(
                                "text column '{name}': values must be str or None"
                            ))
                        })
                    }
                })
                .collect::<PyResult<Vec<Option<String>>>>()?;
            out.push(ColumnSpec {
                name,
                categorical: false,
                cardinality: 0,
                array: Held::Text(TextBuffer::from_values(values.iter().map(|v| v.as_deref()))),
            });
            continue;
        }
        let array = if let Ok(a) = arr.extract::<PyReadonlyArray1<f64>>() {
            Held::F64(a)
        } else if let Ok(a) = arr.extract::<PyReadonlyArray1<f32>>() {
            Held::F32(a)
        } else if let Ok(a) = arr.extract::<PyReadonlyArray1<i32>>() {
            Held::I32(a)
        } else if let Ok(a) = arr.extract::<PyReadonlyArray1<i64>>() {
            Held::I64(a)
        } else if let Ok(a) = arr.extract::<PyReadonlyArray1<u8>>() {
            Held::U8(a)
        } else {
            return Err(PyValueError::new_err(format!(
                "column '{name}': expected a 1-D float32/float64/int32/int64/uint8 array"
            )));
        };
        let categorical = match kind.as_str() {
            "numerical" => false,
            "categorical" => true,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown column kind '{kind}'"
                )));
            }
        };
        out.push(ColumnSpec {
            name,
            categorical,
            cardinality,
            array,
        });
    }
    Ok(out)
}

/// `obj` itself, or an aligned copy when it is a numpy array whose data is not
/// aligned for its type (as unpickled buffers may be): slices need alignment.
pub(crate) fn aligned(obj: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    match obj.cast::<PyUntypedArray>() {
        Ok(a) if !a.is_aligned() => obj.call_method0("copy"),
        _ => Ok(obj),
    }
}

/// Strided slice over a numpy array without copying.
///
/// Returns `(buffer, stride, len)` where element `i` is `buffer[i * stride]`.
fn strided<'a, T: numpy::Element>(
    a: &'a PyReadonlyArray1<'_, T>,
) -> PyResult<(&'a [T], usize, usize)> {
    let len = a.len();
    if len == 0 {
        return Ok((&[], 1, 0));
    }
    let stride_bytes = a.strides()[0];
    let size = std::mem::size_of::<T>() as isize;
    if stride_bytes <= 0 || stride_bytes % size != 0 || !a.is_aligned() {
        return Err(PyValueError::new_err(
            "arrays must be aligned, with positive, element-aligned strides",
        ));
    }
    let stride = (stride_bytes / size) as usize;
    let span = (len - 1) * stride + 1;
    // SAFETY: `a` is a live read-only borrow of a numpy array whose `len` elements
    // are located at `data + i * stride` (data aligned, stride positive and a
    // multiple of the element size: checked above); the
    // span covers exactly the addressed elements and lives as long as the borrow.
    // Concurrent mutation from Python while the GIL is released is the caller's
    // responsibility, as for any numpy-consuming extension.
    let buf = unsafe { std::slice::from_raw_parts(a.data() as *const T, span) };
    Ok((buf, stride, len))
}

/// `feature_effects` result: sampled rows, rows of the kept ICE curves,
/// predictions, target outputs, quantile levels and one dict per column.
type Effects<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    usize,
    Vec<f64>,
    Bound<'py, PyList>,
);

/// Index of every column of `cols` in the core dataset: the feature columns,
/// then the text columns.
fn core_indices(cols: &[ColumnSpec<'_>]) -> Vec<usize> {
    let n_features = cols
        .iter()
        .filter(|c| !matches!(c.array, Held::Text(_)))
        .count();
    let (mut f, mut t) = (0, n_features);
    cols.iter()
        .map(|c| {
            let slot = if matches!(c.array, Held::Text(_)) {
                &mut t
            } else {
                &mut f
            };
            *slot += 1;
            *slot - 1
        })
        .collect()
}

pub(crate) fn build_dataset<'a>(cols: &'a [ColumnSpec<'_>]) -> PyResult<Dataset<'a>> {
    let mut ds = Dataset::new();
    for c in cols {
        let (buf, stride, len) = match &c.array {
            Held::F32(a) => strided(a).map(|(b, s, l)| (NumericBuffer::F32(b), s, l))?,
            Held::F64(a) => strided(a).map(|(b, s, l)| (NumericBuffer::F64(b), s, l))?,
            Held::I32(a) => strided(a).map(|(b, s, l)| (NumericBuffer::I32(b), s, l))?,
            Held::I64(a) => strided(a).map(|(b, s, l)| (NumericBuffer::I64(b), s, l))?,
            Held::U8(a) => strided(a).map(|(b, s, l)| (NumericBuffer::U8(b), s, l))?,
            Held::Text(t) => {
                ds.push_text(c.name.clone(), t.view()).map_err(to_py_err)?;
                continue;
            }
        };
        let column = if c.categorical {
            ColumnData::Categorical(
                CategoricalView::new(buf, 0, stride, len, c.cardinality).map_err(to_py_err)?,
            )
        } else {
            ColumnData::Numerical(NumericView::new(buf, 0, stride, len).map_err(to_py_err)?)
        };
        ds.push(c.name.clone(), column).map_err(to_py_err)?;
    }
    Ok(ds)
}

pub(crate) fn opt_vec(a: &Option<PyReadonlyArray1<'_, f64>>) -> PyResult<Option<Vec<f64>>> {
    a.as_ref().map(|a| to_vec(a)).transpose()
}

/// The values of a 1-D array (copied once more first when not aligned).
pub(crate) fn to_vec(a: &PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    if a.is_aligned() {
        return Ok(a.as_array().iter().copied().collect());
    }
    let copy: PyReadonlyArray1<'_, f64> = a.as_any().call_method0("copy")?.extract()?;
    Ok(copy.as_array().iter().copied().collect())
}

impl CoreModel {
    fn scoring(&self, name: Option<&str>) -> PyResult<importance::Scoring> {
        let name = match name {
            Some(n) => n,
            None => importance::default_scoring(&self.inner).map_err(to_py_err)?,
        };
        importance::Scoring::parse(name).map_err(to_py_err)
    }
}

/// A fitted core model (any family).
#[pyclass(module = "bamboo_forest._core", name = "CoreModel", frozen)]
pub(crate) struct CoreModel {
    pub(crate) inner: Model,
}

#[pymethods]
impl CoreModel {
    /// Fit a model of `kind` with JSON parameters. Releases the GIL while training.
    #[staticmethod]
    #[pyo3(signature = (kind, columns, params_json, y=None, sample_weight=None, eval_columns=None, eval_y=None, eval_sample_weight=None, y_upper=None, eval_y_upper=None, pipeline=None, group=None, eval_group=None, early_stopping=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        py: Python<'_>,
        kind: &str,
        columns: &Bound<'_, PyList>,
        params_json: &str,
        y: Option<PyReadonlyArray1<'_, f64>>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        eval_columns: Option<&Bound<'_, PyList>>,
        eval_y: Option<PyReadonlyArray1<'_, f64>>,
        eval_sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        y_upper: Option<PyReadonlyArray1<'_, f64>>,
        eval_y_upper: Option<PyReadonlyArray1<'_, f64>>,
        pipeline: Option<PyRef<'_, CorePipeline>>,
        group: Option<&Bound<'_, PyAny>>,
        eval_group: Option<&Bound<'_, PyAny>>,
        early_stopping: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let (stop, raised) = stop_hook(early_stopping);
        let hooks = api::Hooks { stop };
        let (g, eg) = (group_ids(group)?, group_ids(eval_group)?);
        let pipeline = pipeline.map(|p| p.inner.clone());
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let ecols = eval_columns.map(extract_columns).transpose()?;
        let eds = ecols.as_ref().map(|c| build_dataset(c)).transpose()?;
        let (y, w) = (opt_vec(&y)?, opt_vec(&sample_weight)?);
        let (ey, ew) = (opt_vec(&eval_y)?, opt_vec(&eval_sample_weight)?);
        let (c, ec) = (opt_vec(&y_upper)?, opt_vec(&eval_y_upper)?);
        let kind = kind.to_string();
        let params = params_json.to_string();
        let model = py.detach(|| {
            let eval = match (&eds, &ey) {
                (Some(d), Some(y)) => Some(api::Eval {
                    data: d,
                    y,
                    sample_weight: ew.as_deref(),
                    group: eg.as_deref(),
                    y_upper: ec.as_deref(),
                }),
                _ => None,
            };
            api::fit_with(
                &kind,
                &ds,
                y.as_deref(),
                g.as_deref(),
                w.as_deref(),
                c.as_deref(),
                eval,
                &params,
                pipeline.as_ref(),
                &hooks,
            )
        });
        Ok(Self {
            inner: model.map_err(|e| fit_error(e, &raised))?,
        })
    }

    /// Compute a prediction view; returns a 2-D float64 array.
    #[pyo3(signature = (columns, view, n_jobs=-1, y=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'py, PyList>,
        view: &str,
        n_jobs: i32,
        y: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let y = opt_vec(&y)?;
        let n = ds.n_rows();
        let view = view.to_string();
        let (values, k) = py
            .detach(|| api::predict(&self.inner, &ds, &view, y.as_deref(), n_jobs))
            .map_err(to_py_err)?;
        let arr = PyArray1::from_vec(py, values);
        Ok(arr.reshape([n, k])?.into_any())
    }

    /// Interventional SHAP values of `columns` against the rows of `background`.
    fn shap_interventional<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'py, PyList>,
        background: &Bound<'py, PyList>,
        n_jobs: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let bg_cols = extract_columns(background)?;
        let bg = build_dataset(&bg_cols)?;
        let n = ds.n_rows();
        let (values, k) = py
            .detach(|| api::shap_interventional(&self.inner, &ds, &bg, n_jobs))
            .map_err(to_py_err)?;
        let arr = PyArray1::from_vec(py, values);
        Ok(arr.reshape([n, k])?.into_any())
    }

    /// Proximities between the rows of `columns` and those of `other` (the same
    /// rows when `None`); `oob` counts only trees where training rows are out of bag.
    #[pyo3(signature = (columns, other, n_jobs, oob=false))]
    fn proximity<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'py, PyList>,
        other: Option<&Bound<'py, PyList>>,
        n_jobs: i32,
        oob: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let other_cols = other.map(extract_columns).transpose()?;
        let other_ds = other_cols.as_deref().map(build_dataset).transpose()?;
        let n = ds.n_rows();
        let (values, k) = py
            .detach(|| api::proximity_with(&self.inner, &ds, other_ds.as_ref(), oob, n_jobs))
            .map_err(to_py_err)?;
        let arr = PyArray1::from_vec(py, values);
        Ok(arr.reshape([n, k])?.into_any())
    }

    /// Spectral embedding (diffusion map of this tree model's kernel) of the
    /// rows of `columns` (normally the training rows); releases the GIL.
    fn spectral(
        &self,
        py: Python<'_>,
        columns: &Bound<'_, PyList>,
        params_json: &str,
    ) -> PyResult<Self> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let params = params_json.to_string();
        let inner = py
            .detach(|| api::spectral(&self.inner, &ds, &params))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// `n_samples` rows drawn from a generative model, `n_samples x n_features`
    /// (category codes, NaN when missing); releases the GIL.
    #[pyo3(signature = (n_samples, seed, n_jobs=-1))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        n_samples: usize,
        seed: u64,
        n_jobs: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let values = py
            .detach(|| api::sample(&self.inner, n_samples, seed, n_jobs))
            .map_err(to_py_err)?;
        let d = self.inner.specs().len();
        let arr = PyArray1::from_vec(py, values);
        Ok(arr.reshape([n_samples, d])?.into_any())
    }

    /// Doubly robust average treatment effect of a causal forest over `target`:
    /// `(estimate, standard error)`.
    fn average_effect(&self, target: &str) -> PyResult<(f64, f64)> {
        api::average_effect(&self.inner, target).map_err(to_py_err)
    }

    /// Training values stored by a causal forest (`outcome_hat`,
    /// `treatment_hat`, `oob_effect`, ...).
    fn fitted<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let v = api::fitted_values(&self.inner, name).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, v).into_any())
    }

    /// Score of the model on `columns` against `y` (`scoring` names a metric,
    /// `log_likelihood` or `crps`; the estimator's default when `None`).
    #[pyo3(signature = (columns, y, scoring, n_jobs, sample_weight=None, group=None))]
    #[allow(clippy::too_many_arguments)]
    fn score(
        &self,
        py: Python<'_>,
        columns: &Bound<'_, PyList>,
        y: PyReadonlyArray1<'_, f64>,
        scoring: Option<&str>,
        n_jobs: i32,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        group: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let (y, w, g) = (to_vec(&y)?, opt_vec(&sample_weight)?, group_ids(group)?);
        let scoring = self.scoring(scoring)?;
        py.detach(|| {
            let target = importance::Target {
                y: &y,
                sample_weight: w.as_deref(),
                group: g.as_deref(),
            };
            importance::score(&self.inner, &ds, &target, &scoring, n_jobs)
        })
        .map_err(to_py_err)
    }

    /// The scoring used when none is given (that of the estimators' `score`).
    fn default_scoring(&self) -> PyResult<&'static str> {
        importance::default_scoring(&self.inner).map_err(to_py_err)
    }

    /// Permutation importance of `groups` of columns (positions in `columns`).
    /// Returns `(baseline score, permuted scores (n_groups x n_repeats),
    /// higher_is_better)`.
    #[pyo3(signature = (columns, y, scoring, groups, n_repeats, seed, n_jobs, sample_weight=None, group=None))]
    #[allow(clippy::too_many_arguments)]
    fn permutation_importance<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'py, PyList>,
        y: PyReadonlyArray1<'py, f64>,
        scoring: Option<&str>,
        groups: Vec<Vec<usize>>,
        n_repeats: usize,
        seed: u64,
        n_jobs: i32,
        sample_weight: Option<PyReadonlyArray1<'py, f64>>,
        group: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(f64, Bound<'py, PyAny>, bool)> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let index = core_indices(&cols);
        let groups = groups
            .iter()
            .map(|g| {
                g.iter()
                    .map(|&p| {
                        index.get(p).copied().ok_or_else(|| {
                            PyValueError::new_err(format!("column position {p} out of range"))
                        })
                    })
                    .collect::<PyResult<Vec<usize>>>()
            })
            .collect::<PyResult<Vec<Vec<usize>>>>()?;
        let (y, w, g) = (to_vec(&y)?, opt_vec(&sample_weight)?, group_ids(group)?);
        let scoring = self.scoring(scoring)?;
        let result = py
            .detach(|| {
                let target = importance::Target {
                    y: &y,
                    sample_weight: w.as_deref(),
                    group: g.as_deref(),
                };
                importance::permutation(
                    &self.inner,
                    &ds,
                    &target,
                    &scoring,
                    &groups,
                    n_repeats,
                    seed,
                    n_jobs,
                )
            })
            .map_err(to_py_err)?;
        let scores = PyArray1::from_vec(py, result.scores).reshape([groups.len(), n_repeats])?;
        Ok((result.baseline, scores.into_any(), result.higher_is_better))
    }

    /// Feature effects (`bamboo_forest_core::inspection`) of the columns at
    /// `positions` in `columns`. Returns `(sampled rows, rows of the kept ICE
    /// curves, predictions (n x k), target outputs, quantile levels, [one dict
    /// per column])`; the dicts hold the fields of `inspection::Effect` as
    /// numpy arrays (ICE as `m x G x k`).
    #[pyo3(signature = (columns, positions, view, target, grid_size, lower, upper, n_samples, n_ice, seed, n_jobs))]
    #[allow(clippy::too_many_arguments)]
    fn feature_effects<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'py, PyList>,
        positions: Vec<usize>,
        view: &str,
        target: Option<PyReadonlyArray1<'py, f64>>,
        grid_size: usize,
        lower: f64,
        upper: f64,
        n_samples: usize,
        n_ice: usize,
        seed: u64,
        n_jobs: i32,
    ) -> PyResult<Effects<'py>> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let index = core_indices(&cols);
        let features = positions
            .iter()
            .map(|&p| match cols.get(p) {
                None => Err(PyValueError::new_err(format!(
                    "column position {p} out of range"
                ))),
                Some(c) if matches!(c.array, Held::Text(_)) => Err(PyValueError::new_err(format!(
                    "column {:?} is text: effects need numerical or categorical columns",
                    c.name
                ))),
                Some(_) => Ok(index[p]),
            })
            .collect::<PyResult<Vec<usize>>>()?;
        let target = opt_vec(&target)?;
        let opts = inspection::Options {
            grid_size,
            lower,
            upper,
            n_samples,
            n_ice,
            seed,
        };
        let r = py
            .detach(|| {
                inspection::effects(
                    &self.inner,
                    &ds,
                    &features,
                    view,
                    target.as_deref(),
                    &opts,
                    n_jobs,
                )
            })
            .map_err(to_py_err)?;
        let (m, k, kt) = (r.ice_rows.len(), r.k, r.kt);
        let n = r.rows.len();
        let q = inspection::QUANTILE_LEVELS.len();
        let out = PyList::empty(py);
        for e in r.effects {
            let g = e.grid.len();
            let d = PyDict::new(py);
            d.set_item("categorical", e.categorical)?;
            d.set_item("grid", PyArray1::from_vec(py, e.grid))?;
            let matrix = |v: Vec<f64>, shape: &[usize]| PyArray1::from_vec(py, v).reshape(shape);
            d.set_item("average", matrix(e.average, &[g, k])?)?;
            d.set_item("quantiles", matrix(e.quantiles, &[q, g, k])?)?;
            d.set_item(
                "centered_quantiles",
                matrix(e.centered_quantiles, &[q, g, k])?,
            )?;
            d.set_item("spread", PyArray1::from_vec(py, e.spread))?;
            d.set_item("ice", matrix(e.ice, &[m, g, k])?)?;
            d.set_item("missing", matrix(e.missing, &[m, k])?)?;
            d.set_item("missing_average", PyArray1::from_vec(py, e.missing_average))?;
            d.set_item("missing_quantiles", matrix(e.missing_quantiles, &[q, k])?)?;
            d.set_item(
                "centered_missing_quantiles",
                matrix(e.centered_missing_quantiles, &[q, k])?,
            )?;
            let ale = if e.ale.is_empty() {
                py.None().into_bound(py)
            } else {
                PyArray1::from_vec(py, e.ale).reshape([g, k])?.into_any()
            };
            d.set_item("ale", ale)?;
            let counts: Vec<u64> = e.counts.iter().map(|&c| c as u64).collect();
            d.set_item("counts", PyArray1::from_vec(py, counts))?;
            d.set_item(
                "mean_prediction",
                PyArray1::from_vec(py, e.mean_prediction).reshape([g, k])?,
            )?;
            d.set_item(
                "mean_target",
                PyArray1::from_vec(py, e.mean_target).reshape([g, kt])?,
            )?;
            d.set_item("missing_count", e.missing_count)?;
            d.set_item(
                "missing_prediction",
                PyArray1::from_vec(py, e.missing_prediction),
            )?;
            d.set_item("missing_target", PyArray1::from_vec(py, e.missing_target))?;
            d.set_item("values", PyArray1::from_vec(py, e.values))?;
            out.append(d)?;
        }
        let rows: Vec<u64> = r.rows.iter().map(|&i| i as u64).collect();
        let ice_rows: Vec<u64> = r.ice_rows.iter().map(|&i| i as u64).collect();
        Ok((
            PyArray1::from_vec(py, rows).into_any(),
            PyArray1::from_vec(py, ice_rows).into_any(),
            PyArray1::from_vec(py, r.predictions)
                .reshape([n, k])?
                .into_any(),
            kt,
            inspection::QUANTILE_LEVELS.to_vec(),
            out,
        ))
    }

    /// Gain importances of every tree (`n_trees x n_features`), each normalised
    /// to sum to one.
    fn tree_importances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (values, k) = importance::tree_importances(&self.inner).map_err(to_py_err)?;
        let n = values.len() / k.max(1);
        Ok(PyArray1::from_vec(py, values).reshape([n, k])?.into_any())
    }

    /// Fitted attributes as a JSON string.
    fn summary_json(&self) -> String {
        api::summary_json(&self.inner)
    }

    /// Model kind ("forest", "boost", ...).
    #[getter]
    fn kind(&self) -> &'static str {
        api::kind(&self.inner)
    }

    /// Serialise with a metadata string.
    #[pyo3(signature = (metadata=""))]
    fn to_bytes<'py>(&self, py: Python<'py>, metadata: &str) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes_with_metadata(metadata))
    }

    /// Export as an ONNX model (`ai.onnx.ml.TreeEnsemble`), when representable exactly.
    fn to_onnx<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = bamboo_forest_core::io::onnx::to_onnx(&self.inner).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Deserialise; returns `(model, metadata)`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<(Self, String)> {
        let (inner, meta) = Model::from_bytes_with_metadata(data).map_err(to_py_err)?;
        Ok((Self { inner }, meta))
    }
}

/// A fitted feature pipeline (derived features: text tokens, geographic).
#[pyclass(module = "bamboo_forest._core", name = "FeaturePipeline", frozen)]
struct CorePipeline {
    inner: FeaturePipeline,
}

#[pymethods]
impl CorePipeline {
    /// Parse a JSON specification and fit it on `columns` (learns text
    /// vocabularies). Releases the GIL.
    #[staticmethod]
    fn fit(py: Python<'_>, spec_json: &str, columns: &Bound<'_, PyList>) -> PyResult<Self> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let spec = spec_json.to_string();
        let inner = py
            .detach(|| api::fit_pipeline(&spec, &ds))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Derived features as `(name, kind, cardinality)`, in order.
    fn output_specs(&self) -> Vec<(String, &'static str, u32)> {
        self.inner
            .output_specs()
            .into_iter()
            .map(|(name, kind)| match kind {
                bamboo_forest_core::data::FeatureKind::Numerical => (name, "numerical", 0),
                bamboo_forest_core::data::FeatureKind::Categorical { cardinality } => {
                    (name, "categorical", cardinality)
                }
            })
            .collect()
    }
}

/// Coordinates `(x, y)` of point geometries given as WKB bytes or WKT / hex WKB /
/// GeoJSON text; `None` and empty points give NaN. Returns an `(n, 2)` array.
#[pyfunction]
fn point_coordinates<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut out = Vec::with_capacity(2 * items.len());
    for (i, item) in items.iter().enumerate() {
        let geometry = if item.is_none() {
            None
        } else if let Ok(b) = item.extract::<&[u8]>() {
            Some(bamboo_forest_core::geo::Geometry::parse_bytes(b))
        } else if let Ok(t) = item.extract::<&str>() {
            Some(bamboo_forest_core::geo::Geometry::parse_text(t))
        } else {
            return Err(PyValueError::new_err(format!(
                "point {i}: expected bytes or str, got {}",
                item.get_type().name()?
            )));
        };
        let c = match geometry.transpose().map_err(to_py_err)? {
            None => [f64::NAN, f64::NAN],
            Some(g) if g.is_empty() => [f64::NAN, f64::NAN],
            Some(g) if g.lines.is_empty() && g.polygons.is_empty() && g.points.len() == 1 => {
                g.points[0]
            }
            Some(_) => {
                return Err(PyValueError::new_err(format!(
                    "point {i}: geographic features need point geometries"
                )));
            }
        };
        out.extend(c);
    }
    let n = items.len();
    Ok(PyArray1::from_vec(py, out).reshape([n, 2])?.into_any())
}

/// Query group ids from a 1-D uint64 array.
pub(crate) fn group_ids(a: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u64>>> {
    a.map(|a| {
        let a: PyReadonlyArray1<'_, u64> = aligned(a.clone())?.extract()?;
        Ok(a.as_array().iter().copied().collect())
    })
    .transpose()
}

/// Value of a ranking metric (`"ndcg@10"`, `"map"`, ...) on predictions `pred`,
/// averaged over the query groups `group` (weights per group).
#[pyfunction]
#[pyo3(signature = (metric, y, pred, group, sample_weight=None))]
fn ranking_metric(
    metric: &str,
    y: PyReadonlyArray1<'_, f64>,
    pred: PyReadonlyArray1<'_, f64>,
    group: &Bound<'_, PyAny>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    use bamboo_forest_core::metrics::Metric;
    use bamboo_forest_core::objective::rank::Groups;
    let m = Metric::parse(metric).map_err(to_py_err)?;
    if !m.is_ranking() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "'{metric}' is not a ranking metric"
        )));
    }
    let (y, pred, w) = (to_vec(&y)?, to_vec(&pred)?, opt_vec(&sample_weight)?);
    let g = group_ids(Some(group))?.unwrap_or_default();
    if y.len() != pred.len() || y.len() != g.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "y, pred and group must have one value per row",
        ));
    }
    let groups = Groups::new(&g, None, w.as_deref()).map_err(to_py_err)?;
    Ok(m.evaluate_ranking(&y, &pred, &groups))
}

/// Harrell's concordance index of right-censored durations against risk
/// scores (`event` holds 1 for an observed event, 0 for a censored row).
#[pyfunction]
fn concordance_index(
    duration: PyReadonlyArray1<'_, f64>,
    event: PyReadonlyArray1<'_, f64>,
    risk: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let event: Vec<bool> = to_vec(&event)?.iter().map(|&e| e != 0.0).collect();
    bamboo_forest_core::metrics::concordance_index(&to_vec(&duration)?, &event, &to_vec(&risk)?)
        .map_err(to_py_err)
}

/// Parameter names accepted by a model kind (single source of truth: the core).
#[pyfunction]
fn param_names(kind: &str) -> PyResult<Vec<&'static str>> {
    bamboo_forest_core::params::param_names(kind).map_err(to_py_err)
}

/// Version of the native core.
#[pyfunction]
fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreModel>()?;
    m.add_class::<CorePipeline>()?;
    m.add_class::<arrow::ArrowOwner>()?;
    m.add_class::<distributed::PyPlan>()?;
    m.add_class::<distributed::PyShard>()?;
    m.add_class::<distributed::PyListener>()?;
    m.add_function(wrap_pyfunction!(distributed::distributed_fit, m)?)?;
    m.add_function(wrap_pyfunction!(arrow::arrow_columns, m)?)?;
    m.add_function(wrap_pyfunction!(param_names, m)?)?;
    m.add_function(wrap_pyfunction!(ranking_metric, m)?)?;
    m.add_function(wrap_pyfunction!(concordance_index, m)?)?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(point_coordinates, m)?)?;
    Ok(())
}
