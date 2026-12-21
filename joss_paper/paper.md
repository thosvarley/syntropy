---
title: "Syntropy: a Python package for discrete and continuous information theory."
tags:
    - information theory 
    - data science
    - complex systems 
authors:
    - name: Thomas F. Varley
      orcid: 0000-0002-3317-9882 
      affiliation: "1"
affiliations:
    - name: Vermont Complex Systems Institute, University of Vermont, Burlington, VT, USA. 
      index: 1
date: 21 December 2026
bibliography: references.bib
---

# Summary
Information theory (a branch of mathematics concerned with the logic of inference and uncertainty) has emerged as a kind of *lingua franca* for the study of complex systems [@varley_information_2024], finding applications in neuroscience [@timme_synergy_2014; @varley_serotonergic_2024], climatology [@goodwell_its_2020; @goodwell_debatesdoes_2020], developmental biology [@blackiston_revealing_2025], economics [@kim_predicting_2020; @rajpal_synergistic_2025], sociology [@varley_untangling_2022] and more. 
The goal of the Syntropy package is to provide an accessible, easy-to-use API for scientists interested in applying information-theoretic analyses to arbitrary data sets. 
To this end, Syntropy implements a variety of different measures, as well as a variety of estimators for different types of data (discrete, continuous, time series, etc). 
Being primarily concerned with multivariate information theory and the application to complex systems, a core part of the Syntropy package is implementing the various information decompositions and higher-order mutual information measures that have been developed in recent years for the study of redundant and synergistic interactions in complex systems. 

The Syntropy package takes considerable inspiration from the NetworkX package [@hagberg_exploring_2008]. 
By providing an accessible, high-level interface for complex analyses, the developers of NetworkX have made network science and graph-theoretic tools available to a much more diverse range of scientists than would ever have been possible if every researcher were required to develop their own functions. 
The goal of Syntropy is to be the NetworkX of information theory: lowering the barrier to entry for information theory so that powerful tools are accessible to scientists from many different fields. 
Accordingly, the Syntropy package is written in Python and depends on only a small number of standard scientific-computing libraries: ``numpy``, ``scipy``, and ``networkx``. The optional neural (normalizing-flow) estimators additionally require ``torch`` and ``nflows``. 

While the core information-theoretic functions have been implemented and tested for correctness, the goal is for Syntropy to be a "living package": updating the library of functions and estimators as the field of multivariate information theory continues to develop. Future work may also include porting the library to other scientific programming languages such as Julia, R, or MATLAB. 

# Description of package
The Syntropy package is broken up by different classes of estimators (discrete, Gaussian, KNN-based, etc), which can be applied to different kinds of data (\autoref{fig:overview}). 
Within each branch, we have several sub-modules that describe different families of analysis. 
There is a ``shannon`` module which contains basic Shannon information theory functions (entropy, conditional entropy, mutual information, Kullback-Leibler divergence, etc). 
There is a ``multivariate_mi`` module that includes higher-order generalizations of mutual information and their extensions (total correlation, dual total correlation, O-information, etc [@rosas_quantifying_2019]). 
The ``decompositions`` module contains the partial information [@williams_nonnegative_2010], partial entropy [@ince_partial_2017], and generalized information decompositions [@varley_generalized_2024]. 
The ``temporal`` module contains a small number of functions designed for time series analysis specifically [@blanc_quantifying_2008; @sparacino_decomposing_2025]. 
Finally, most branches have a ``utils`` module which contains basic operations on probability distributions, and the discrete branch has a ``distributions`` module with example distributions of theoretical note (such as the James dyadic and triadic distributions [@james_multivariate_2017]). 
These primarily support the higher-level functions, but may be of interest to those working on more basic probability theory.

![Overview of Syntropy. Data collected from a system may be discrete or continuous, and each kind of data has its own estimators; the mixed estimators take both. Not every measure is available for every estimator (see the table of available measures in the documentation).\label{fig:overview}](figure.png)

Wherever possible, we have tried to ensure consistency between all branches, so that most information-theoretic functions have both discrete and continuous implementations (e.g. one can estimate the mutual information using discrete, Gaussian, Kraskov-based, neural, and mixed-datatype estimators, and there are multiple estimators of the Shannon/differential entropy, the O-information, etc). 
This ensures that researchers can select the most appropriate tool for the data they have, rather than being forced to transform their data to make it fit (e.g. discretizing continuous data). 

# Example
A short example illustrates the basic workflow for two different estimators on the same real-valued data. A feature of Syntropy is that, in addition to the expected (average) value of a measure, most estimators return the *pointwise* (local) value for every sample, allowing the distribution of an information measure across a dataset to be inspected directly. Below, we compute the mutual information between two correlated Gaussian variables using Gaussian and KNN-based estimators, recovering both the expected value and its local values.

```python
import numpy as np
from syntropy.gaussian import mutual_information, local_mutual_information

rng = np.random.default_rng(0)
num_samples, rho = 100_000, 0.6
x = rng.standard_normal(num_samples)
y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(num_samples)
data = np.vstack([x, y])
cov = np.cov(data, ddof=0)

mi_gaussian = mutual_information(idxs_x=(0,), idxs_y=(1,), cov=cov)
lmi_gaussian = local_mutual_information(idxs_x=(0,), idxs_y=(1,), cov=cov, data=data)
# mi_gaussian == 0.223 nats == lmi_gaussian.mean()

# The same analysis, with Kraskov-based estimators
from syntropy.knn import mutual_information
lmi_kraskov, mi_kraskov = mutual_information(
    idxs_x = (0,), 
    idxs_y = (1,),
    data = data, 
    k = 5,
    algorithm = 1
)
# mi_gaussian and mi_kraskov should be close.
print(f"Gaussian MI: {mi_gaussian:.4} nat\nKraskov MI: {mi_kraskov:.4} nat")
```

# Statement of need
Many packages for information-theoretic analysis exist, but most focus on a single type of data or family of analyses. 
DIT [@james_dit_2018] is a comprehensive library for discrete information theory, including many information decompositions; JIDT [@lizier_jidt_2014] and IDTxl [@wollstadt_idtxl_2019] focus on information dynamics and time series analysis; and HOI [@neri_hoi_2024] and gpid [@venkatesh_gaussian_2023] provide higher-order measures and information decompositions for continuous data. 

Syntropy brings these families of analysis together in one library, with the same function names and similar arguments across estimators. 
In particular, the PID, PED, GID, and integrated information decomposition are all available for both discrete and Gaussian random variables, so that the same analysis can be applied to different types of data. 
Syntropy also includes spectral estimators of information rates for Gaussian processes, and Lempel-Ziv estimators for discrete dynamic processes. 
 
# AI usage disclosure
Generative AI tools were used in the development of Syntropy: several versions of Anthropic's Claude Opus, and Claude Fable, as they were released. The exact versions used before the final revision were not recorded; the final revision used Claude Opus 5.5 in Claude Code, with Claude Haiku 5.5 for some web lookups. 
The design of the package and its core code are the author's own work. AI was used to debug the code and check its correctness, to write tests and documentation, and to configure continuous integration. 
In the final revision, AI was also used to write small additions that build on the existing code (the neural dual total correlation, S-information, and O-information, and the KNN conditional entropy), to fix bugs in existing functions and examples, to draft changes to the Statement of need and this disclosure, and to correct errors in the rest of the text. 
The author made all of the main design decisions, and reviewed, edited, and validated all AI-generated content. 

# Acknowledgments 
This work was supported by the Cold Regions Research and Engineering Laboratory, under contract number W913E524C0012. TFV would also like to thank Dr. Olaf Sporns and Dr. Maria Pope for extensive support and discussion about all things information theory over many years, and Dr. Josh Bongard for support while finalizing this package. 

# References
