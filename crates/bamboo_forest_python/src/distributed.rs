//! Distributed fits (ADR-25): plans, shards, listeners and the fit itself.
//!
//! Framework front ends (`bamboo_forest.spark`, ...) go through the
//! framework-neutral `bamboo_forest.distributed` module, which calls these.

use std::sync::Mutex;
use std::time::Duration;

use bamboo_forest_core::collective::{Listener, Tcp, TcpOptions};
use bamboo_forest_core::distributed::{self, ChunkKeys, FitOptions, Plan, Shard};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};

use crate::{CoreModel, build_dataset, extract_columns, opt_vec, to_py_err, to_vec};

/// The plan of a distributed fit: model kind, parameters, features and bins.
#[pyclass(module = "bamboo_forest._core", name = "DistributedPlan", frozen)]
pub(crate) struct PyPlan {
    inner: Plan,
}

#[pymethods]
impl PyPlan {
    /// Check `kind` with JSON parameters for a distributed fit and learn the
    /// bins from a sample of the rows (`columns`). Releases the GIL.
    #[staticmethod]
    fn fit(
        py: Python<'_>,
        kind: &str,
        columns: &Bound<'_, PyList>,
        params_json: &str,
    ) -> PyResult<Self> {
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        let (kind, params) = (kind.to_string(), params_json.to_string());
        let inner = py
            .detach(|| Plan::fit(&kind, &ds, &params))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: Plan::from_bytes(data).map_err(to_py_err)?,
        })
    }
}

/// A worker's rows, binned chunk by chunk.
#[pyclass(module = "bamboo_forest._core", name = "DistributedShard", frozen)]
pub(crate) struct PyShard {
    inner: Mutex<Shard>,
}

#[pymethods]
impl PyShard {
    #[new]
    fn new(plan: &PyPlan) -> PyResult<Self> {
        Ok(Self {
            inner: Mutex::new(Shard::new(&plan.inner).map_err(to_py_err)?),
        })
    }

    /// Bin and append a chunk of rows, optionally with the rows' numbers
    /// (`row_start`: consecutive from it; `row_ids`: one per row) and query
    /// groups (`group`, uint64, ranking only). Releases the GIL.
    #[pyo3(signature = (plan, columns, y, sample_weight=None, row_start=None, row_ids=None, group=None))]
    #[allow(clippy::too_many_arguments)]
    fn push(
        &self,
        py: Python<'_>,
        plan: &PyPlan,
        columns: &Bound<'_, PyList>,
        y: PyReadonlyArray1<'_, f64>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        row_start: Option<u64>,
        row_ids: Option<&Bound<'_, PyAny>>,
        group: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let group = crate::group_ids(group)?;
        let ids: Option<Vec<u64>> = match row_ids {
            None => None,
            Some(a) => {
                let a: PyReadonlyArray1<'_, u64> = crate::aligned(a.clone())?.extract()?;
                Some(a.as_array().iter().copied().collect())
            }
        };
        let keys = match (row_start, &ids) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("give row_start or row_ids, not both"));
            }
            (Some(s), None) => ChunkKeys::Start(s),
            (None, Some(v)) => ChunkKeys::Ids(v),
            (None, None) => ChunkKeys::Position,
        };
        let cols = extract_columns(columns)?;
        let ds = build_dataset(&cols)?;
        // Small next to the binned chunk, and safe whatever the layout of the arrays.
        let y = to_vec(&y)?;
        let w = opt_vec(&sample_weight)?;
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let shard: &mut Shard = &mut guard;
        py.detach(|| shard.push_keyed(&plan.inner, &ds, &y, w.as_deref(), keys, group.as_deref()))
            .map_err(to_py_err)
    }

    /// Rows held.
    #[getter]
    fn n_rows(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .n_rows()
    }

    /// Bytes held by the binned rows, targets and weights.
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .memory_bytes()
    }
}

/// A bound socket that the other workers will connect to.
#[pyclass(module = "bamboo_forest._core", name = "Listener", frozen)]
pub(crate) struct PyListener {
    inner: Mutex<Option<Listener>>,
    address: String,
}

#[pymethods]
impl PyListener {
    /// Bind `bind` (`"host:port"`, port 0 = any) and advertise
    /// `advertise_host` with the bound port.
    #[new]
    fn new(bind: &str, advertise_host: &str) -> PyResult<Self> {
        let l = Listener::bind(bind, advertise_host).map_err(to_py_err)?;
        Ok(Self {
            address: l.address().to_string(),
            inner: Mutex::new(Some(l)),
        })
    }

    /// The `"host:port"` the other workers connect to.
    #[getter]
    fn address(&self) -> &str {
        &self.address
    }
}

/// Fit on this worker's shard together with the other workers: connect to
/// `peers` (every worker's listener address, in rank order), then fit. Every
/// worker returns the same model. Consumes `listener`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (plan, shard, listener, rank, peers, lanes, timeout, session, memory_limit=None, eval_columns=None, eval_y=None, eval_sample_weight=None, eval_group=None, early_stopping=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn distributed_fit(
    py: Python<'_>,
    plan: &PyPlan,
    shard: &PyShard,
    listener: &PyListener,
    rank: usize,
    peers: Vec<String>,
    lanes: usize,
    timeout: f64,
    session: u64,
    memory_limit: Option<usize>,
    eval_columns: Option<&Bound<'_, PyList>>,
    eval_y: Option<PyReadonlyArray1<'_, f64>>,
    eval_sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    eval_group: Option<&Bound<'_, PyAny>>,
    early_stopping: Option<Py<PyAny>>,
) -> PyResult<CoreModel> {
    // Only the first worker calls it; the others follow its decision.
    let (stop, raised) = crate::stop_hook(early_stopping);
    let eg = crate::group_ids(eval_group)?;
    let listener = listener
        .inner
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .ok_or_else(|| PyValueError::new_err("this listener was already used by a fit"))?;
    if !(timeout.is_finite() && timeout > 0.0) {
        return Err(PyValueError::new_err(
            "timeout must be a positive number of seconds",
        ));
    }
    let ecols = eval_columns.map(extract_columns).transpose()?;
    let eds = ecols.as_ref().map(|c| build_dataset(c)).transpose()?;
    let (ey, ew) = (opt_vec(&eval_y)?, opt_vec(&eval_sample_weight)?);
    let guard = shard.inner.lock().unwrap_or_else(|p| p.into_inner());
    let shard: &Shard = &guard;
    let opts = TcpOptions {
        lanes: lanes.max(1),
        timeout: Duration::from_secs_f64(timeout),
        session,
    };
    let model = py.detach(|| {
        let comm = Tcp::connect(listener, rank, &peers, &opts)?;
        let eval = match (&eds, &ey) {
            (Some(d), Some(y)) => Some(bamboo_forest_core::api::Eval {
                data: d,
                y,
                sample_weight: ew.as_deref(),
                group: eg.as_deref(),
                y_upper: None,
            }),
            _ => None,
        };
        let fit_opts = FitOptions {
            memory_limit,
            stop,
            ..FitOptions::default()
        };
        distributed::fit(&plan.inner, shard, eval, &comm, &fit_opts)
    });
    Ok(CoreModel {
        inner: model.map_err(|e| crate::fit_error(e, &raised))?,
    })
}
