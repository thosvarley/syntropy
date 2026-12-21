from __future__ import annotations

import torch
import nflows
from .utils import initialize_flow, train_flow, evaluate_flow
from typing import Any


def differential_entropy(
    idxs: tuple[int, ...],
    data: torch.Tensor,
    data_test: None | torch.Tensor = None,
    flow_kwargs: None | dict[str, Any] = None,
    train_kwargs: None | dict[str, Any] = None,
    verbose: bool = False,
) -> tuple[torch.Tensor, float, nflows.flows.base.Flow]:
    """
    Computes the differential entropy of the data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        The tuple of indices the differential entropy is computed for.
    data : torch.Tensor
        The training data, in samples x features format.
    data_test : None | torch.Tensor
        If not None, the testing data in samples x features format.
    flow_kwargs : dict
        Arguments for the utils.initalize_flow function.
    train_kwargs : dict
        Arguments for the utils.train_flow function.
    verbose : bool
        Whether to print the training progress.


    Returns
    -------
    float

    nflows.flows.base.Flow


    """
    flow_kwargs = flow_kwargs or {}
    train_kwargs = train_kwargs or {}

    # initialize the flow
    dim: int = len(idxs)
    flow = initialize_flow(dim=dim, **flow_kwargs)

    # train the flow
    flow = train_flow(
        flow=flow,
        data=data[:, idxs],
        verbose=verbose,
        **train_kwargs,
    )
    # evaluation
    eval_data = data if data_test is None else data_test
    ptw, avg = evaluate_flow(flow, eval_data[:, idxs])

    return ptw, avg, flow


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: torch.Tensor,
    data_test: None | torch.Tensor = None,
    flow_kwargs: None | dict[str, Any] = None,
    train_kwargs: None | dict[str, Any] = None,
    verbose: bool = False,
) -> tuple[torch.Tensor, float, nflows.flows.base.Flow]:
    """
    Computes the differential entropy of the data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        The tuple of indices the differential entropy is computed for.
    idxs_y : tuple[int, ...]
        The tuple of indices to condition on.
    data : torch.Tensor
        The training data, in samples x features format.
    data_test : None | torch.Tensor
        If not None, the testing data in samples x features format.
    flow_kwargs : dict
        Arguments for the utils.initalize_flow function.
    train_kwargs : dict
        Arguments for the utils.train_flow function.
    verbose : bool
        Whether to print the training progress.


    Returns
    -------
    torch.Tensor

    float

    nflows.flows.base.Flow


    """
    # Build a new dict, so that the caller's flow_kwargs is not modified.
    flow_kwargs = {**(flow_kwargs or {}), "dim_context": len(idxs_y)}
    train_kwargs = train_kwargs or {}

    # initialize the flow
    dim: int = len(idxs_x)
    flow = initialize_flow(dim=dim, **flow_kwargs)

    # train the flow
    flow = train_flow(
        flow=flow,
        data=data[:, idxs_x],
        context=data[:, idxs_y],
        verbose=verbose,
        **train_kwargs,
    )
    # evaluation
    eval_data = data if data_test is None else data_test

    ptw: torch.Tensor
    avg: float

    ptw, avg = evaluate_flow(flow, eval_data[:, idxs_x], context=eval_data[:, idxs_y])

    return ptw, avg, flow


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: torch.Tensor,
    data_test: None | torch.Tensor = None,
    flow_kwargs: None | dict[str, Any] = None,
    train_kwargs: None | dict[str, Any] = None,
    verbose: bool = False,
) -> tuple[torch.Tensor, float]:
    """
    Computes the mutual information between the elements given by idxs_x and idxs_y.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        The tuple of indices the x variable.
    idxs_y : tuple[int, ...]
        The tuple of indices for the y variable.
    data : torch.Tensor
        The training data, in samples x features format.
    data_test : None | torch.Tensor
        If not None, the testing data in samples x features format.
    flow_kwargs : dict
        Arguments for the utils.initalize_flow function.
    train_kwargs : dict
        Arguments for the utils.train_flow function.
    verbose : bool
        Whether to print the training progress.


    Returns
    -------
    float


    """
    flow_kwargs = flow_kwargs or {}
    train_kwargs = train_kwargs or {}

    ptw_x, avg_x, _ = differential_entropy(
        idxs=idxs_x,
        data=data,
        data_test=data_test,
        verbose=verbose,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
    )
    ptw_cond, avg_cond, _ = conditional_entropy(
        idxs_x=idxs_x,
        idxs_y=idxs_y,
        data=data,
        data_test=data_test,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
        verbose=verbose,
    )

    ptw: torch.Tensor = ptw_x - ptw_cond
    mi: float = avg_x - avg_cond

    return ptw, mi


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: torch.Tensor,
    data_test: None | torch.Tensor = None,
    flow_kwargs: None | dict[str, Any] = None,
    train_kwargs: None | dict[str, Any] = None,
    verbose: bool = False,
) -> tuple[torch.Tensor, float]:
    """
    Computes the mutual information between the elements given by idxs_x and idxs_y.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        The tuple of indices the x variable.
    idxs_y : tuple[int, ...]
        The tuple of indices for the y variable.
    data : torch.Tensor
        The training data, in samples x features format.
    data_test : None | torch.Tensor
        If not None, the testing data in samples x features format.
    flow_kwargs : dict
        Arguments for the utils.initalize_flow function.
    train_kwargs : dict
        Arguments for the utils.train_flow function.
    verbose : bool
        Whether to print the training progress.


    Returns
    -------
    float


    """
    flow_kwargs = flow_kwargs or {}
    train_kwargs = train_kwargs or {}

    ptw_x_given_z, avg_x_given_z, _ = conditional_entropy(
        idxs_x=idxs_x,
        idxs_y=idxs_z,
        data=data,
        data_test=data_test,
        verbose=verbose,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
    )
    ptw_x_given_yz, avg_x_given_yz, _ = conditional_entropy(
        idxs_x=idxs_x,
        idxs_y=idxs_y + idxs_z,
        data=data,
        data_test=data_test,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
        verbose=verbose,
    )

    ptw: torch.Tensor = ptw_x_given_z - ptw_x_given_yz
    avg: float = avg_x_given_z - avg_x_given_yz

    return ptw, avg


def kullback_leibler_divergence(
    flow_posterior: nflows.flows.base.Flow,
    flow_prior: nflows.flows.base.Flow,
    n_samples: int = 10_000,
) -> tuple[torch.Tensor, float]:
    """
    Computes the local and expected Kullback-Leibler divergence between two
    trained normalizing flows via Monte Carlo integration: samples are drawn
    from the posterior flow and their log-densities are evaluated under both
    flows directly, without a separate entropy estimation step.

    .. math::

        D_{KL}(P||Q) = \\mathbb{E}_{x\\sim P}[\\log p(x) - \\log q(x)]

    Parameters
    ----------
    flow_posterior : nflows.flows.base.Flow
        A trained normalizing flow parameterizing the posterior distribution P.
    flow_prior : nflows.flows.base.Flow
        A trained normalizing flow parameterizing the prior distribution Q.
        Must have the same dimensionality as flow_posterior.
    n_samples : int
        The number of samples drawn from flow_posterior to estimate the
        divergence. The default is 10,000.

    Returns
    -------
    torch.Tensor
        The local Kullback-Leibler divergence for each sample.
    float
        The average Kullback-Leibler divergence.

    """
    flow_posterior.eval()

    x: torch.Tensor
    with torch.no_grad():
        x = flow_posterior.sample(n_samples)

    ptw_p: torch.Tensor
    avg_p: float
    ptw_p, avg_p = evaluate_flow(flow_posterior, x)

    ptw_q: torch.Tensor
    avg_q: float
    ptw_q, avg_q = evaluate_flow(flow_prior, x)

    ptw: torch.Tensor = ptw_q - ptw_p
    avg: float = avg_q - avg_p

    return ptw, avg
