Probabilistic regression
========================

Probabilistic regression follows NGBoost (Duan et al., ICML 2020): the conditional
distribution :math:`y \mid x \sim D(\theta(x))` has unconstrained parameters
:math:`\theta` (e.g. :math:`(\mu, \log\sigma)`) learned by boosting with the
**natural gradient** :math:`\mathcal I(\theta)^{-1}\nabla_\theta(-\log p)`, which
makes the update invariant to the parameterisation.

Each iteration fits one multi-output tree (shared structure, one leaf value per
parameter) to the natural gradients by least squares, then a line search halves
the step until the training negative log-likelihood does not increase, and the
step is shrunk by ``learning_rate``. A tree for which even 1/2048 of the step
raises the training NLL (a tree grown on a row subsample can point uphill for
the full data) is dropped; training ends there if the next tree would be the
same (no row or feature sampling, no random splits). Early stopping monitors
the validation NLL (weighted when the eval set has sample weights).
``training_history_`` holds the training and validation NLL after each kept
tree (trees the line search drops are not recorded); an ``early_stopping``
function, as for boosting (:doc:`boosting`), is called after each kept tree.

The fit does not depend on the units of :math:`y`: multiplying :math:`y` by a
constant multiplies the predicted location and scale by it, nothing else. Two
choices keep it so:

* the Fisher information is inverted with a ridge relative to its diagonal
  (:math:`S(S\mathcal I S + \varepsilon I)^{-1}S` with
  :math:`S = \operatorname{diag}(\mathcal I)^{-1/2}`, :math:`\varepsilon =
  10^{-6}`); an absolute ridge exceeds :math:`\mathcal I_{\mu\mu} = 1/\sigma^2`
  of a normal location once :math:`\sigma` is in the thousands and all but
  freezes it;
* the split search divides each parameter's gradient column by its root mean
  square, and the leaf values are scaled back. Otherwise the location, whose
  gradient is in the units of :math:`y`, would choose every split for large
  :math:`y`, and the log-scale, whose gradient has no units, for small
  :math:`y`. On the 13 regression datasets of TabArena-Lite (target in its
  units, defaults otherwise), the held-out NLL of :math:`y / \operatorname{sd}(y)`
  fell from 0.472 to 0.467 on average and the RMSE rose by 4% against
  location-led splits.

The scale parameters of a distribution overfit quickly (the training NLL keeps
falling as predicted variances shrink), so early stopping is **on by default**:
10% of the rows are held out when there are at least 500 (``validation_fraction=
"auto"``) and training stops after 50 iterations without improvement.

Held-out NLL against NGBoost 0.5 (500 iterations, its defaults) on 5 000-row
synthetic problems, Bamboo Forest with its defaults:

=====================  ==============  ==============
Problem                NGBoost         Bamboo Forest
=====================  ==============  ==============
Friedman #1, normal    1.823 (8.0 s)   1.646 (0.3 s)
Poisson counts         2.226 (3.1 s)   2.225 (0.1 s)
Lognormal severity     1.410 (6.1 s)   1.381 (0.1 s)
Exponential durations  1.638 (3.7 s)   1.640 (0.0 s)
=====================  ==============  ==============

Distributions
-------------

.. list-table::
   :header-rows: 1

   * - Distribution
     - Parameters :math:`\theta`
     - Typical use
   * - normal
     - :math:`\mu, \log\sigma`
     - generic real-valued targets
   * - lognormal
     - :math:`\mu, \log\sigma` of :math:`\log y`
     - claim severity, prices, incomes
   * - laplace
     - :math:`\mu, \log b`
     - robust, median-centred
   * - student_t (df)
     - :math:`\mu, \log\sigma`
     - heavy tails, outliers
   * - poisson
     - :math:`\log\lambda`
     - claim frequency, arrivals
   * - negative_binomial
     - :math:`\log\mu, \log\alpha`
     - over-dispersed counts (NB2)
   * - exponential
     - :math:`\log` scale
     - waiting times
   * - gamma
     - :math:`\log` shape, :math:`\log` rate
     - severities, durations
   * - weibull
     - :math:`\log k, \log\lambda`
     - survival, reliability
   * - beta
     - :math:`\log\alpha, \log\beta`
     - rates and proportions
   * - zero_inflated_poisson
     - :math:`\mathrm{logit}\,\pi, \log\lambda`
     - counts with excess zeros (claim frequency, defects, visits)
   * - zero_inflated_negative_binomial (zinb)
     - :math:`\mathrm{logit}\,\pi, \log\mu, \log\alpha`
     - counts with excess zeros *and* over-dispersion (claim frequency)
   * - logistic
     - :math:`\mu, \log s`
     - real-valued, heavier tails than normal
   * - loglogistic
     - :math:`\mu, \log s` of :math:`\log y`
     - survival with non-monotone hazard, incomes
   * - inverse_gaussian
     - :math:`\log\mu, \log\lambda`
     - severities with variance :math:`\mu^3/\lambda` (insurance GLMs), repair times
   * - lomax
     - :math:`\log\alpha, \log\sigma` (Pareto II)
     - heavy power-law tails: large losses, operational risk
   * - gumbel
     - :math:`\mu, \log\beta`
     - extremes: annual maxima, demand peaks
   * - tweedie (``tweedie_power`` :math:`p \in (1, 2)`)
     - :math:`\log\mu, \log\phi`
     - pure premium, rainfall, intermittent demand: a point mass at 0 plus a
       continuous part, :math:`\mathrm{Var} = \phi\mu^p`
   * - hurdle_gamma
     - :math:`\mathrm{logit}\,\pi`, :math:`\log` shape, :math:`\log` rate
     - semicontinuous amounts whose zeros and sizes have separate drivers:
       claim costs, healthcare spending, rainfall
   * - hurdle_lognormal
     - :math:`\mathrm{logit}\,\pi, \mu, \log\sigma` of :math:`\log y`
     - the same with log-normal positive amounts

Fisher information is analytic for all of them except the dispersion of the
negative binomial (empirical Fisher). For the zero-inflated Poisson it is the exact
expectation: the zero term plus closed-form sums over :math:`y > 0`. The
zero-inflated negative binomial (three parameters) sums
:math:`p(y)\, s(y) s(y)^\top` over the support until the remaining mass is below
:math:`10^{-12}`; the NB probabilities and digamma differences are updated
incrementally, so each term costs a few flops, and the 3 × 3 natural-gradient
system is solved by Gaussian elimination. On zero-inflated NB claim counts
(6 000 rows, 23–47 % structural zeros, :math:`\alpha = 0.7`), the held-out NLL
was 1.967 for ``zinb``, 2.014 for ``negative_binomial`` and 2.291 for
``zero_inflated_poisson`` (0.6 s for 300 iterations).

The Tweedie distribution with :math:`1 < p < 2` is a Poisson number of gamma
claims: :math:`\lambda = \mu^{2-p} / (\phi (2-p))` claims of shape
:math:`(2-p)/(p-1)` and scale :math:`\phi (p-1) \mu^{p-1}`. Its density has no
closed form:

* the log density sums the series of Dunn & Smyth (2005) outwards from its
  largest term, and the same weights give :math:`\partial \log W / \partial
  \log\phi = -(1 + a)\, E_w[j]`;
* the CDF and survival function sum regularised incomplete gamma functions over
  the Poisson claim count, so :math:`P(Y = 0) = e^{-\lambda}` is exact and
  quantiles below it are 0;
* CRPS integrates :math:`(F(x) - 1\{x \ge y\})^2` by Simpson's rule in
  :math:`x^{1/4}` instead of 400 root searches;
* :math:`\mu` and :math:`\phi` are orthogonal, :math:`I(\log\mu) =
  \mu^{2-p}/\phi` is exact, and :math:`I(\log\phi)` takes the exact zero term
  plus the saddlepoint value 1/2 for the continuous part (within a factor of 2
  of Monte-Carlo estimates; the line search absorbs the rest).

On 6 000 simulated policies (:math:`p = 1.3`, :math:`\phi = 1.2`, 31 % zeros)
the held-out NLL was 1.534, against 1.527 for the same model trained on
100 000 rows. Tests check every gradient against finite
differences and Fisher matrices against Monte-Carlo estimates of
:math:`E[\nabla \nabla^\top]`.

Hurdle (two-part) models put a point mass :math:`\pi = P(Y = 0)` next to a
positive continuous distribution :math:`G`, each with its own parameters: unlike
the Tweedie, whose zero probability is tied to the mean and dispersion, the
probability of a claim and its size can depend on different features. The
likelihood factorises into a Bernoulli term and :math:`G`'s likelihood on the
positive rows, so the Fisher information is block diagonal, :math:`\pi(1-\pi)`
for :math:`\mathrm{logit}\,\pi` and :math:`(1-\pi) I_G` for the positive part,
and exact. The CRPS has a closed form,
:math:`(1-\pi)^2 \mathrm{CRPS}_G(y) + 2\pi(1-\pi) \int_0^y G + \pi^2 y`,
with :math:`\int_0^y G = y G(y) - E[Y_G; Y_G \le y]` (an incomplete gamma or
normal CDF). On 8 000 simulated costs (50 % zeros driven by one feature, gamma
amounts driven by another), the held-out NLL was 1.890 for ``hurdle_gamma``,
1.912 for ``hurdle_lognormal`` and 1.936 for the Tweedie (:math:`p = 1.5`),
which also took six times longer to fit.

Multivariate normal and Student-t
---------------------------------

``multivariate_normal`` and ``multivariate_student_t`` (fixed ``df``) model a
``d``-dimensional outcome jointly: prices of related products, positions,
channels of a sensor, the outputs of a simulation. A 2-D ``y`` selects
``n_outputs = d``. As in NGBoost's ``MultivariateNormal``, the parameters are the
location :math:`\mu` and the lower-triangular Cholesky factor :math:`L` of the
precision matrix, :math:`\Sigma^{-1} = L L^\top`, with the logarithm of its
diagonal: :math:`d + d(d+1)/2` unconstrained values, each a valid distribution.
With the whitened residual :math:`z = L^\top (y - \mu)`,

.. math::

   -\log p = \tfrac d2 \log 2\pi - \textstyle\sum_i \log L_{ii} + \tfrac12 |z|^2
   \quad\text{or}\quad
   c_{\nu,d} - \textstyle\sum_i \log L_{ii} + \tfrac{\nu+d}2 \log(1 + |z|^2/\nu).

The Fisher information is block diagonal. With :math:`M = L^{-\top}`,
:math:`\Sigma = M M^\top` and :math:`c = (\nu+d)/(\nu+d+2)` (:math:`c = 1` for the
normal), it is :math:`c\,\Sigma^{-1}` for :math:`\mu` and, for entries
:math:`L_{ij}, L_{kl}`,

.. math::

   c\,(\delta_{jl}\Sigma_{ik} + M_{il} M_{kj}) - (1 - c) M_{ij} M_{kl}

(times :math:`L_{ii}` for each log-diagonal entry). The Student-t case follows
from writing :math:`z` through a vector uniform on the sphere of dimension
:math:`\nu + d`, whose fourth moments are :math:`(\delta\delta + \delta\delta +
\delta\delta)/((\nu+d)(\nu+d+2))` (Lange, Little & Taylor 1989). The natural
gradient of the location is closed-form, :math:`(w/c)(\mu - y)` with
:math:`w = (\nu+d)/(\nu+|z|^2)` (1 for the normal); the factor's solves a
:math:`d(d+1)/2` system per row. The starting point is the sample mean and
covariance (normal) or 50 EM iterations (Student-t). Tests check gradients against
finite differences, the Fisher information against Monte-Carlo estimates and the
density's integral.

``predict`` returns the means (``n × d``), ``predict_covariance`` the covariance
matrices (``n × d × d``; :math:`\nu/(\nu-2)` times the scale matrix for the
Student-t), ``predict_variance`` their diagonals, ``predict_params`` the locations
and the lower triangle of the covariance (normal) or scale (Student-t) matrices,
and ``log_likelihood`` / ``score`` the joint log-density. CDFs, quantiles, CRPS
and censoring are univariate only. On 5 000 rows of two outputs whose correlation
varies with a feature from −0.8 to 0.8, the held-out log-likelihood was −1.994
(normal) and −1.998 (Student-t, ``df=10``) against −2.082 for two independent
normals; the predicted correlation was off by 0.06 on average (0.35 s to fit).

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> X = rng.uniform(-1, 1, size=(2000, 2))
   >>> e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=2000)
   >>> Y = np.column_stack([X[:, 0], -X[:, 1]]) + e
   >>> m = bamboo_forest.ProbabilisticRegressor("multivariate_normal").fit(X, Y)
   >>> m.predict(X[:3]).shape, m.predict_covariance(X[:3]).shape
   ((3, 2), (3, 2, 2))

Censored targets (survival analysis)
------------------------------------

``fit(X, y, censored=mask)`` handles right-censored outcomes. These are
durations only known to exceed ``y``: a patient alive at the end of a study, a
policy still open, a shipment still in transit. Censored rows contribute
:math:`-\log S(y \mid \theta) = -\log P(Y > y)` to the likelihood, and the
other rows contribute the usual :math:`-\log p(y \mid \theta)`.

* :math:`\log S` is computed in closed form or from the complementary special
  function (e.g. :math:`Q(k, \lambda y)` for the gamma, :math:`\Phi(-z)` for
  the log-normal). It stays finite far in the tail, where :math:`1 - F`
  underflows.
* Its gradient is taken by central differences in :math:`\theta`, and is
  exact to about :math:`10^{-10}`.
* Like NGBoost's survival models, the natural gradient preconditions it with
  the Fisher information of the *uncensored* distribution. The censored Fisher
  information has no closed form. The line search on the censored NLL keeps
  every step a descent step.
* The constant starting point, the uncensored moment estimate, is biased towards
  short durations. With censoring present, it is first moved to the censored
  maximum-likelihood constant by natural-gradient steps with step halving.
* Count distributions reject censoring.

In a simulated Weibull study (20 000 rows, 56 % censored by an exponential
follow-up), the median survival time predicted across the covariate range was
off by 6.7 % on average. Ignoring the censoring gave a 49 % error; dropping the
censored rows gave 36 %. Early stopping uses the censored NLL as well
(``eval_set=(X, y, censored)``, or the automatic validation split).

Interval and left censoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``fit(X, y, y_upper=upper)`` generalises the flags. Where ``upper > y`` the
outcome is only known to lie in :math:`(y, \text{upper}]` and the row contributes
:math:`-\log P(y < Y \le \text{upper}) = -\log (F(\text{upper}) - F(y))`:

* ``upper = inf`` is right censoring (``censored=True`` is a shorthand for it);
* ``y = -inf``, or the lower bound of the support such as 0 for durations, is
  left censoring: an event that happened before the first visit, or a
  measurement below a detection limit;
* both finite is interval censoring: an event between two visits, a claim
  reported in a payment band, a delivery between two scans;
* ``upper == y`` marks an exact observation.

Bounds at the edges of the support count exactly (:math:`F = 0` or 1), and in the
right tail the mass is the difference of survival functions, which keeps
precision where :math:`1 - F` underflows. Gradients, the natural-gradient
approximation and the censored starting point work as for right censoring; the
moment estimate behind that starting point uses a representative point of each
interval (its midpoint, or its finite end).

With Weibull event times observed only at visits every 3 time units up to 9
(35 % left-censored, 19 % right-censored, the rest in intervals), the predicted
median was off by 5.6 % on average; imputing interval midpoints gave 12 %.

.. testcode::

   import numpy as np
   import bamboo_forest

   rng = np.random.default_rng(0)
   z = rng.normal(2.0, 1.0, size=2000)
   limit = 1.5  # values below the detection limit are only known to be < 1.5
   y = np.where(z < limit, -np.inf, z)
   upper = np.where(z < limit, limit, z)
   model = bamboo_forest.ProbabilisticRegressor("normal", n_estimators=1)
   model.fit(np.zeros((len(z), 1)), y, y_upper=upper)
   loc = model.predict_params(np.zeros((1, 1)))["loc"][0]
   print(round(loc, 1))

.. testoutput::

   2.0

Predictive distributions
------------------------

``predict_cdf``, ``predict_quantiles`` and ``predict_interval`` evaluate the
predicted distributions. The CDFs are closed-form or reduce to the regularized
incomplete gamma :math:`P(a, x)` (gamma, Poisson, normal through
:math:`\operatorname{erfc}(t) = Q(\tfrac12, t^2)`) and beta :math:`I_x(a, b)`
(beta, Student-t, negative binomial) functions, computed in the core with series
and Lentz continued fractions to about 1e-15. The negative binomial with a size
:math:`r = 1/\alpha` above :math:`10^4` sums its probabilities instead, from
:math:`P(0) = e^{-r \log(1 + \mu/r)}`: :math:`I_x(r, k + 1)` takes differences
of log-gammas of size :math:`r \log r` and was 3e-4 off at :math:`r = 3 \cdot
10^{12}` (a fitted :math:`\alpha` near 0, i.e. Poisson data). Quantiles are
closed-form where possible (normal through Acklam's approximation refined by
Newton steps, Laplace, logistic, exponential, Weibull and their log versions).
Otherwise they
come from bisection on the log scale (gamma), the logit scale (beta) or the real
line (Student-t). For counts the quantile is the smallest integer :math:`k` with
:math:`P(Y \le k) \ge q`. Tests compare every distribution with
``scipy.stats`` to 1e-7, and the core checks that each CDF matches a numerical
integral of the density.

``crps(X, y)`` returns the continuous ranked probability score
:math:`\int (F(x) - \mathbf 1\{x \ge y\})^2\,dx` of each observation, a proper
score in the units of :math:`y` that reduces to the absolute error for a point
forecast. Normal, log-normal (Baran & Lerch 2015), Laplace, logistic, exponential
and gamma (Scheuerer & Möller 2015) use closed forms. The others use the quantile
representation :math:`2\int_0^1 (\mathbf 1\{y < q(u)\} - u)(q(u) - y)\,du` with
the midpoint rule on 400 levels, within 2% of a fine integral in the core's tests
and of ``scipy.integrate`` in the Python tests.

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> X = rng.uniform(size=(2000, 2))
   >>> y = 3 * X[:, 0] + rng.normal(size=2000)
   >>> m = bamboo_forest.ProbabilisticRegressor("normal").fit(X[:1500], y[:1500])
   >>> crps = m.crps(X[1500:], y[1500:])
   >>> mae = np.abs(m.predict(X[1500:]) - y[1500:])
   >>> bool(crps.mean() < mae.mean())   # a calibrated distribution beats its mean
   True

Planned: mixtures (see :doc:`../design/roadmap`).
