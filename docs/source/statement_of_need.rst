Statement of Need
==================

Information theory has emerged as a kind of *lingua franca* for the study of
complex systems, finding applications in neuroscience, climatology,
developmental biology, economics, sociology, and beyond. Despite this broad
reach, the software landscape remains fragmented: most existing packages are
restricted to a single subset of analyses or a single type of data.

The `DIT <https://github.com/dit/dit>`_ package is a comprehensive library for
discrete information theory, including many redundancy functions for the partial
information decomposition (PID) and, in recent versions, the partial entropy
decomposition (PED), generalized information decomposition (GID), integrated
information decomposition, and alpha-synergy decomposition. It focuses on
discrete random variables, however, and uses a customized distribution object.
The `JIDT <https://github.com/jlizier/jidt>`_ and
`IDTxl <https://github.com/pwollstadt/IDTxl>`_ packages support both discrete
and continuous data, but focus on information dynamics and time-series analysis;
JIDT also includes the O-information and S-information, and IDTxl includes a PID
for discrete data. For continuous data, the
`HOI <https://github.com/brainets/hoi>`_ toolbox estimates higher-order measures
such as the O-information, as well as redundancy, synergy, and a pairwise
integrated information decomposition based on the minimum mutual information,
and the
`gpid <https://github.com/praveenv253/gpid>`_ package computes several PIDs for
Gaussian random variables.

Syntropy brings these families of analysis together in one library, with the
same function names and similar arguments across estimators. In particular, the PID, PED, GID, and integrated
information decomposition are all available for both discrete and Gaussian random
variables, so that the same analysis can be applied to different types of data.
Syntropy also includes spectral estimators of information rates for Gaussian
processes, and Lempel-Ziv estimators for discrete dynamical processes.

The goal of Syntropy is to provide an accessible, easy-to-use API for scientists
who want to apply information-theoretic analyses to arbitrary datasets. It takes
considerable inspiration from `NetworkX <https://networkx.org/>`_: by providing a
high-level interface to complex analyses, Syntropy aims to lower the barrier to
entry for information theory so that these tools are accessible to scientists
from many different fields, without each researcher having to re-implement the
underlying measures.

To support this goal, Syntropy is built on a small, standard set of scientific
Python dependencies — ``numpy``, ``scipy``, and ``networkx`` — with the neural
(normalizing-flow) estimators available as an optional extra that additionally
requires ``torch`` and ``nflows`` (see :doc:`installation`).

Wherever possible, each information-theoretic function is provided with both
discrete and continuous implementations (e.g. a discrete *and* a continuous
entropy estimator, mutual information estimator, and so on). This lets
researchers choose the most appropriate tool for the data they have, rather than
being forced to transform their data to fit the estimator (for example, by
discretizing continuous data).

Syntropy is intended to be a "living package": the library of functions and
estimators will continue to grow as the field of multivariate information theory
develops.
