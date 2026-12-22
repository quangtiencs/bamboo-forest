Architecture
============

.. code-block:: text

            Python (bamboo)                 TypeScript (@bamboo-ml/bamboo)
   estimators, data adapters, docs        estimators, wasm loader
            │  numpy views + JSON params           │  f64 matrix + JSON params
            ▼                                      ▼
     crates/bamboo-python (PyO3)          crates/bamboo-wasm (raw C ABI)
            └──────────────┬───────────────────────┘
                           ▼
                 bamboo_core::api  (fit / predict views / summary)
                 bamboo_core::params (names, defaults, validation)
                           ▼
   models: forest · boosting · probreg · isolation · embedding · density
                           ▼
   tree (learner, histograms, splits, policies) · objective · distribution · metrics
                           ▼
          binning · encoding · data (strided views) · rng · parallel · io

Rules
-----

* The core has **no dependencies** and forbids ``unsafe``. ``unsafe`` exists only
  at the FFI boundaries (numpy buffers, wasm memory) with documented invariants.
* Bindings contain no algorithm. They adapt data, forward a flat JSON parameter
  object, and shape results.
* ``bamboo_core::params`` is the single source of truth for parameter names and
  defaults; ``bamboo.param_names`` exposes it, and tests fail if a Python
  parameter is unknown to the core or undocumented.
* Determinism: one seed drives everything; per-tree generators are derived before
  parallel work starts, so results do not depend on ``n_jobs``.

Repository layout
-----------------

See ``AGENTS.md`` at the repository root.
