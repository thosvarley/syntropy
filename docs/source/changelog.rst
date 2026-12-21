Changelog
=========

All notable changes to Syntropy are documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.1.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

1.1.0
-----

This version accompanies the paper submitted to the Journal of Open Source
Software.

The GitHub releases tagged v1.0.0, v1.0.1, and v1.0.2 (October 2025 to January
2026) were snapshots made before the first PyPI release. Their package version
was 0.0.1, and they are superseded by this version.

Added
~~~~~

* ``syntropy.neural`` gained ``dual_total_correlation``, ``s_information``,
  ``o_information``, and ``kullback_leibler_divergence``.
* ``syntropy.knn`` gained ``conditional_entropy``, using the approach of Kraskov
  et al. (2004).
* ``syntropy.discrete.estimators`` gained ``delta_k``, ``s_information``,
  ``dual_total_correlation``, and ``o_information``.
* These existing functions can now be imported directly from their estimator's
  module: ``conditional_entropy``, ``conditional_mutual_information``, and
  ``higher_order_information`` from ``syntropy.neural``; ``co_information`` and
  ``local_co_information`` from ``syntropy.gaussian``; and
  ``partial_entropy_spectra``, ``partial_total_correlation_spectra``, and
  ``partial_information_spectra`` from ``syntropy.discrete``.

Changed
~~~~~~~

* All ``syntropy.knn`` functions now use the Chebyshev norm. The ``p`` and
  ``norm`` arguments were removed, and passing them raises a ``TypeError``. With
  any other norm, the mutual information and multivariate entropy estimates were
  wrong. Results with the default norm are unchanged.
* The ``noise_level`` and ``seed`` arguments of
  ``syntropy.knn.differential_entropy`` must now be passed by name.
* ``from syntropy import *`` no longer imports ``syntropy.neural``.
* The discrete total correlation no longer builds the full product distribution,
  so it can be used on larger systems.

Fixed
~~~~~

* ``syntropy.gaussian.total_correlation`` ignored ``idxs`` if the selected
  variables did not all have unit variance, and returned the total correlation of
  the whole system. This also made ``syntropy.gaussian.tse_complexity`` wrong for
  covariance matrices that are not correlation matrices. **This affects version
  0.0.2: please check any results that used these functions on unstandardized
  data.**
* ``syntropy.gaussian.local_total_correlation`` used the sample variances of the
  data for the marginal entropies instead of the variances in ``cov``. This made
  the local total correlation, S-information, and O-information wrong whenever
  ``cov`` was not the covariance of the data (computed with ``ddof=0``). The local
  dual total correlation was not affected. Results from the Gaussian copula
  transform change slightly; their averages are essentially unchanged.
* The neural ``total_correlation`` and ``higher_order_information`` no longer
  crash if ``data_test`` and ``data`` have different numbers of samples.
* The neural conditional entropy and mutual information functions no longer
  modify the ``flow_kwargs`` dictionary passed to them.
* ``from syntropy import *`` no longer fails if ``torch`` is not installed.
* ``syntropy.__version__`` now matches the installed version.

0.0.2
-----

Added
~~~~~

* ``syntropy.knn`` gained a Kullback-Leibler divergence estimator for estimation 
  of the DKL between two point clouds
* ``syntropy.knn`` gained sample entropy (``sample_entropy``) and cross-sample
  entropy (``cross_sample_entropy``): non-parametric, distance-based measures of
  complexity and dynamical similarity for continuous time series.
* ``syntropy.mixed.mutual_information`` now accepts a ``continuous_estimator``
  argument (``"gaussian"`` or ``"knn"``, with a ``k`` parameter for the KNN
  option), matching the mixed entropy functions. The KNN estimator recovers the
  true mutual information for non-Gaussian continuous marginals, where the
  Gaussian plug-in is only an approximation.

Fixed
~~~~~

* ``syntropy.mixed`` estimators no longer raise an ``IndexError`` when given a
  single continuous variable (the covariance is now treated as a 1x1 matrix).

0.0.1
-----

Added
~~~~~

* Initial alpha release.
* Discrete, Gaussian, KNN (Kraskov), neural (normalizing-flow), and mixed estimators.
* Pointwise (local) values alongside expected values across estimators.
* Higher-order measures: total correlation, dual total correlation,
  O-information, and S-information.
* Partial information decomposition, partial entropy decomposition,
  generalized information decomposition, and integrated information decomposition.
* Information rates and Lempel-Ziv complexity measures for time series.
