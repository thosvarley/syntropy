Overview
========

This page gives a compact, high-level map of what Syntropy can do and which
estimator to reach for, before diving into the :doc:`quickstart`.

How the package is organized
----------------------------

Syntropy is broken into two main arms — **discrete** estimators (which operate on
multivariate probability distributions represented as Python dictionaries) and
**continuous** estimators (covariance- and sample-based) — together with a small
number of additional estimator families. Within each arm, functionality is
grouped into sub-modules:

* ``shannon`` — basic Shannon quantities (entropy, conditional entropy, mutual
  information, Kullback-Leibler divergence, etc.).
* ``multivariate_mi`` — higher-order generalizations of mutual information
  (total correlation, dual total correlation, O-information, S-information).
* ``decompositions`` — the partial information decomposition (PID), partial
  entropy decomposition (PED), generalized information decomposition (GID), and
  integrated information decomposition.
* ``temporal`` — functions for time-series analysis (information rates,
  Lempel-Ziv complexity, sample entropy).
* ``utils`` — basic operations on discrete and Gaussian probability
  distributions. Example distributions of theoretical note are in
  ``syntropy.discrete.distributions``.

Estimator families
------------------

Syntropy provides several estimators so you can choose the most appropriate tool
for your data, rather than transforming the data to fit the estimator:

* **Discrete** (:mod:`syntropy.discrete`) — exact computation on a joint
  probability distribution supplied as a dictionary.
* **Gaussian** (:mod:`syntropy.gaussian`) — parametric estimation from a
  covariance matrix or continuous samples.
* **KNN / Kraskov** (:mod:`syntropy.knn`) — non-parametric estimation for
  continuous data via k-nearest-neighbors (KSG).
* **Neural** (:mod:`syntropy.neural`) — normalizing-flow estimators for complex,
  high-dimensional continuous distributions (optional ``neural`` extra).
* **Mixed** (:mod:`syntropy.mixed`) — mutual information between discrete and
  continuous variables.

Units and conventions
---------------------

The estimators share function names and, where possible, arguments, but differ
in a few conventions:

* **Units.** Measures computed from a discrete distribution
  (:mod:`syntropy.discrete`) are in bits. All other estimators, including the
  sample-based estimators in :mod:`syntropy.discrete.estimators`, are in nats.
* **Data layout.** Gaussian, KNN, and mixed estimators take NumPy arrays of shape
  (variables, samples). Neural estimators take PyTorch tensors of shape
  (samples, variables).
* **Return values.** Gaussian functions return the average value, and separate
  ``local_*`` functions return the local values. Most other functions return the
  local values together with the average.

Available measures
------------------

The table below summarizes which measures are currently implemented for each
estimator family. A checkmark (✓) indicates the measure is available, and can be
imported directly from that estimator's module (e.g.
``from syntropy.neural import o_information``).

Every family with time-series functions can estimate the entropy rate: discrete
data with Lempel-Ziv complexity, Gaussian processes with spectral estimators, and
KNN with sample entropy. Sample entropy estimates the entropy rate at the
resolution set by its tolerance ``r``, so its value depends on ``r`` and the
embedding dimension ``m``. Rates of mutual information and of higher-order
measures are available only for discrete and Gaussian data.

.. csv-table:: Available measures by estimator
   :header: "Measure", "Discrete", "Gaussian", "KNN", "Neural", "Mixed"
   :widths: 34, 12, 12, 10, 10, 10

   "Entropy", "✓", "✓", "✓", "✓", "✓"
   "Conditional entropy", "✓", "✓", "✓", "✓", "✓"
   "Mutual information", "✓", "✓", "✓", "✓", "✓"
   "Conditional mutual information", "✓", "✓", "✓", "✓", ""
   "Kullback-Leibler divergence", "✓", "✓", "✓", "✓", ""
   "Total correlation", "✓", "✓", "✓", "✓", ""
   "Dual total correlation", "✓", "✓", "✓", "✓", ""
   "O-information", "✓", "✓", "✓", "✓", ""
   "S-information", "✓", "✓", "✓", "✓", ""
   "Co-information", "✓", "✓", "", "", ""
   "TSE complexity", "✓", "✓", "", "", ""
   "Partial information decomposition", "✓", "✓", "", "", ""
   "Partial entropy decomposition", "✓", "✓", "", "", ""
   "Generalized information decomposition", "✓", "✓", "", "", ""
   "Integrated (Φ) information decomposition", "✓", "✓", "", "", ""
   "Entropy rate", "✓", "✓", "✓", "", ""
   "Mutual information and higher-order rates", "✓", "✓", "", "", ""
   "Connected information", "✓", "", "", "", ""
   "α-synergy decomposition", "✓", "", "", "", ""
   "I_dep decomposition", "", "✓", "", "", ""

Optimizations and utilities
---------------------------

Beyond the estimators above, Syntropy includes a number of optimization
algorithms and helpers, for example:

* finding optimally-synergistic submatrices of a covariance matrix,
* finding the maximum-entropy discrete distribution consistent with given
  k-order marginals.

The ``utils`` modules also provide a range of functions for constructing and
manipulating discrete and continuous probability distributions.

For worked examples of these measures in action, see the :doc:`quickstart`.
