from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma
from scipy.spatial import cKDTree
from .utils import build_tree_and_get_distances, get_counts_from_tree
from ..utils import check_idxs


def differential_entropy(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    *,
    noise_level: float = 0.0,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    r"""
    Computes the differential entropy using the Kozachenko-Leoneko estimator.

    .. math::
        \hat{H}(X) = -\psi(k) + \psi(N) + \frac{d}{N}\sum_{i=1}^{N}\log 2\epsilon_i

    where :math:`\epsilon_i` is the distance from point i to its k-th neighbor
    under the Chebyshev norm, and d is the number of variables.

    Parameters
    ----------
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)
    k : int
        Number of nearest neighbors
    idxs : tuple[int, ...] | None
        Indices of channels to use.
        If None, all channels are used.
        The default is None.
    noise_level : float
        The standard deviation  of the noise to add to the data.
        The default is 0.0
    seed : int
        The seed for the random number generator used to draw the noise,
        only relevant when noise_level > 0. Using a local, seeded
        generator (rather than the global NumPy RNG) keeps results
        reproducible regardless of what else has run before this call.
        The default is 0.

    Returns
    -------
    NDArray[np.floating]
        The local differential entropy for each sample.
    float
        The expected differential entropy over all samples

    References
    ----------
    Delattre, S., & Fournier, N. (2017).
    On the Kozachenko–Leonenko entropy estimator.
    Journal of Statistical Planning and Inference, 185, 69–93.
    https://doi.org/10.1016/j.jspi.2017.01.004

    Kozachenko, L. F., & Leonenko, N. N. (1987).
    Sample Estimate of the Entropy of a~Random Vector.
    Problems of Information Transmission, 23(2), 9.

    """

    idxs_: tuple[int, ...] = check_idxs(idxs, data)

    d: int = len(idxs_)
    N: int = data.shape[1]

    psi_k: float = digamma(k)
    psi_N: float = digamma(N)

    data_idxs: NDArray[np.floating] = data[idxs_, :]
    if noise_level > 0:
        rng: np.random.Generator = np.random.default_rng(seed)
        data_idxs += rng.standard_normal(data_idxs.shape) * noise_level

    _, distances, _ = build_tree_and_get_distances(data_idxs, k=k)

    ptw: NDArray[np.floating] = np.zeros((1, N))
    ptw[0, :] += -psi_k + psi_N + d * np.log(2 * distances[:, -1])

    return ptw, ptw.mean()


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
) -> tuple[NDArray[np.floating], float]:
    r"""
    Computes the conditional differential entropy H(X|Y) = H(X,Y) - H(Y), using
    the approach of Kraskov et al., (2004): H(Y) is estimated with the same
    neighborhoods as H(X,Y), so that much of the bias cancels.

    .. math::
        \hat{H}(X|Y) = -\psi(k) + \langle \psi(n_y+1) + d_x\log(2\epsilon) \rangle

    where :math:`\epsilon` is the distance from each point to its k-th neighbor
    in the joint space, :math:`n_y` is the number of other points strictly within
    that distance in the space of Y, and :math:`d_x` is the dimension of X.

    Distances are computed with the Chebyshev norm. The variables should be on
    comparable scales (e.g. z-scored): if one has a much larger variance than
    the others, it dominates the joint distances and biases the estimate.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the x-variable.
    idxs_y : tuple[int, ...]
        Indices of the conditioning variable y.
    k : int
        Number of nearest neighbors
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)

    Returns
    -------
    NDArray[np.floating]
        The local conditional entropy for each sample.
    float
        The expected conditional entropy over all samples

    References
    ----------
    Kozachenko, L. F., & Leonenko, N. N. (1987).
    Sample Estimate of the Entropy of a Random Vector.
    Problems of Information Transmission, 23(2), 9.

    Kraskov, A., Stögbauer, H., & Grassberger, P. (2004).
    Estimating mutual information.
    Physical Review E, 69(6), 066138.
    https://doi.org/10.1103/PhysRevE.69.066138

    """

    N: int = data.shape[1]

    _, distances, _ = build_tree_and_get_distances(data[idxs_x + idxs_y, :], k=k)
    eps: NDArray[np.floating] = distances[:, -1]

    tree, _, _ = build_tree_and_get_distances(data[idxs_y, :], k=k)
    counts: NDArray[np.integer] = get_counts_from_tree(tree, data[idxs_y, :], eps)

    ptw: NDArray[np.floating] = np.full((1, N), -digamma(k))
    ptw[0, :] += digamma(counts + 1) + len(idxs_x) * np.log(2 * eps)

    return ptw, ptw.mean()


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    algorithm: int = 1,
) -> tuple[NDArray[np.floating], float]:
    """
    A wrapper function for the two KSG mutual information functions.

    See Also
    --------
    mutual_information_1 : Using the KSG-1 algorithm.
    mutual_information_2 : Using the KSG-2 algorithm.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the x-variable.
    idxs_y : tuple[int, ...]
        Indices of the y-variable.
    k : int
        Number of nearest neighbors
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)
    algorithm : int
        Whether to use algorithm 1 or 2.
        Defaults to 1

    Returns
    -------
    NDArray[np.floating]
        The local mutual information for each sample.
    float
        The expected mutual information over all samples

    """

    assert algorithm in {1, 2}, "Algorithm must be 1 or 2."

    if algorithm == 1:
        return mutual_information_1(idxs_x=idxs_x, idxs_y=idxs_y, k=k, data=data)
    else:
        return mutual_information_2(idxs_x=idxs_x, idxs_y=idxs_y, k=k, data=data)


def mutual_information_1(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
) -> tuple[NDArray[np.floating], float]:
    r"""
    Computes the Kraskov, Stogbauer, Grassberger estimate of the bivariate mutual information
    using the first algorithm presented in Kraskov et. al., (2004)

    .. math::
        \hat{I}(X;Y) = \psi(k) - \psi(N) -\langle \psi(x+1) + \psi(y+1)\rangle

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the x-variable.
    idxs_y : tuple[int, ...]
        Indices of the y-variable.
    k : int
        Number of nearest neighbors
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)

    Returns
    -------
    NDArray[np.floating]
        The local mutual information for each sample.
    float
        The expected mutual information over all samples

    References
    ----------
    Kraskov, A., Stögbauer, H., & Grassberger, P. (2004).
    Estimating mutual information.
    Physical Review E, 69(6), 066138.
    https://doi.org/10.1103/PhysRevE.69.066138

    """

    idxs_xy: tuple[int, ...] = idxs_x + idxs_y

    N: int = data.shape[1]

    psi_k: float = digamma(k)
    psi_N: float = digamma(N)

    distances: NDArray[np.floating]
    _, distances, _ = build_tree_and_get_distances(data[idxs_xy, :], k=k)

    ptw: NDArray[np.floating] = np.full((1, N), psi_k + psi_N)
    for idxs in (idxs_x, idxs_y):
        tree, _, _ = build_tree_and_get_distances(data[idxs, :], k=k)
        counts: NDArray[np.integer] = get_counts_from_tree(
            tree, data[idxs, :], distances[:, -1]
        )
        ptw[0, :] -= digamma(counts + 1)

    return ptw, ptw.mean()


def mutual_information_2(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
) -> tuple[NDArray[np.floating], float]:
    r"""
    Computes the Kraskov, Stogbauer, Grassberger estimate of the bivariate mutual information
    using the second algorithm presented in Kraskove et. al., (2004).

    .. math::
        \hat{I}(X;Y) = \psi(k) - \frac{1}{k} - \psi(N) - \langle \psi(x) + \ldots + \psi(y) \rangle

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the x-variable.
    idxs_y : tuple[int, ...]
        Indices of the y-variable.
    k : int
        Number of nearest neighbors
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)

    Returns
    -------
    NDArray[np.floating]
        The local mutual information for each sample.
    float
        The expected mutual information over all samples

    References
    ----------
    Kraskov, A., Stögbauer, H., & Grassberger, P. (2004).
    Estimating mutual information.
    Physical Review E, 69(6), 066138.
    https://doi.org/10.1103/PhysRevE.69.066138

    """

    idxs_xy: tuple[int, ...] = idxs_x + idxs_y

    N: int = data.shape[1]

    psi_k: float = digamma(k)
    psi_N: float = digamma(N)

    _, distances, indices = build_tree_and_get_distances(data[idxs_xy, :], k=k)
    neighbors: NDArray[np.integer] = indices[:, 1:]

    ptw: NDArray[np.floating] = np.full((1, N), psi_k - (1 / k) + psi_N)
    for idxs in (idxs_x, idxs_y):
        data_idx: NDArray[np.floating] = data[idxs, :].T
        eps: NDArray[np.floating] = np.repeat(-np.inf, N)

        for j in range(k):
            norm: NDArray[np.floating] = np.linalg.norm(
                data_idx - data_idx[neighbors[:, j]], ord=np.inf, axis=1
            )
            eps = np.maximum(norm, eps)

        tree, distances, _ = build_tree_and_get_distances(data_idx.T, k=k)
        counts = get_counts_from_tree(tree, data_idx.T, eps, strict=False)
        ptw[0, :] -= digamma(counts)

    return ptw, ptw.mean()


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
) -> tuple[NDArray[np.floating], float]:
    """
    Computes the conditional mutual information I(X;Y|Z) using the KSG algorithm 1
    as described in Frenzel & Pompe (2007).

    The conditional mutual information is estimated using:

    .. math::
        \\hat{I}(X;Y|Z) = \\psi(k) - \\langle \\psi(n_{xz}+1) + \\psi(n_{yz}+1) - \\psi(n_z+1) \\rangle

    where n_{xz}, n_{yz}, and n_z are the counts of neighbors within the epsilon-ball
    in the respective subspaces.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the x-variable.
    idxs_y : tuple[int, ...]
        Indices of the y-variable.
    idxs_z : tuple[int, ...]
        Indices of the conditioning variable z.
    k : int
        Number of nearest neighbors
    data : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)

    Returns
    -------
    NDArray[np.floating]
        The local conditional mutual information for each sample.
    float
        The expected conditional mutual information over all samples

    References
    ----------
    Frenzel, S., & Pompe, B. (2007).
    Partial Mutual Information for Coupling Analysis of Multivariate Time Series.
    Physical Review Letters, 99(20), 204101.
    https://doi.org/10.1103/PhysRevLett.99.204101

    Kraskov, A., Stögbauer, H., & Grassberger, P. (2004).
    Estimating mutual information.
    Physical Review E, 69(6), 066138.
    https://doi.org/10.1103/PhysRevE.69.066138

    """

    N: int = data.shape[1]
    psi_k: float = digamma(k)

    idxs_xz: tuple[int, ...] = idxs_x + idxs_z
    idxs_yz: tuple[int, ...] = idxs_y + idxs_z
    idxs_joint: tuple[int, ...] = idxs_x + idxs_y + idxs_z

    ptw: NDArray[np.floating] = np.full((1, N), psi_k)

    distances: NDArray[np.floating]
    _, distances, _ = build_tree_and_get_distances(data=data[idxs_joint, :], k=k)

    counter: int = 0
    for idxs in (idxs_z, idxs_xz, idxs_yz):
        tree, _, _ = build_tree_and_get_distances(data[idxs, :], k=k)
        counts: NDArray[np.integer] = get_counts_from_tree(
            tree, data[idxs, :], distances[:, -1]
        )

        if counter == 0:
            ptw[0, :] += digamma(counts + 1)
        else:
            ptw[0, :] -= digamma(counts + 1)
        counter += 1

    return ptw, ptw.mean()


def kullback_leibler_divergence(
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int,
) -> tuple[NDArray[np.floating], float]:
    """
    Computes the Kullback-Leibler divergence of two distributions based on point 
    clouds sampled from those distributions. 

    Parameters
    ----------
    data_posterior : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)
    data_prior : NDArray[np.floating]
        Numpy array of shape (n_variables, n_samples)
    k : int
        Number of nearest neighbors

    Returns
    -------
    NDArray[np.floating]
        The local relative entropy for each sample. 
    float
        The average Kullback-Leibler divergence

    References
    ----------
    Q. Wang, S. R. Kulkarni and S. Verdu, "A Nearest-Neighbor Approach to Estimating Divergence between Continuous Random Vectors," 2006 IEEE International Symposium on Information Theory, Seattle, WA, USA, 2006
    https://ieeexplore.ieee.org/document/4035959/authors#authors

    F. Perez-Cruz, "Kullback-Leibler divergence estimation of continuous distributions," 2008 IEEE International Symposium on Information Theory, Toronto, ON, Canada, 2008
    https://ieeexplore.ieee.org/document/4595271
    """

    assert posterior_data.shape[0] == prior_data.shape[0], (
        "The data must have the same number of dimensions."
    )

    P: NDArray[np.floating] = posterior_data.T
    Q: NDArray[np.floating] = prior_data.T
   
    n: int
    d: int
    m: int
    n, d = P.shape
    m, _ = Q.shape

    dists_within, _ = cKDTree(P).query(P, k=k + 1, p=np.inf)
    dists_between, _ = cKDTree(Q).query(P, k=k, p=np.inf)

    rho: NDArray[np.floating] = dists_within.reshape(P.shape[0], k + 1)[:, -1]
    nu: NDArray[np.floating] = dists_between.reshape(P.shape[0], k)[:, -1]

    ptw: NDArray[np.floating] = d * np.log(nu / rho) + np.log(m / (n - 1))
    avg: float = np.mean(ptw)

    return ptw, avg
