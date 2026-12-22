import warnings

import numpy as np
import pytest

# The neural estimators are an optional extra; skip the whole module if their
# dependencies are not installed.
torch = pytest.importorskip("torch")
pytest.importorskip("nflows")

from syntropy import gaussian
from syntropy.neural import (
    conditional_entropy,
    conditional_mutual_information,
    dual_total_correlation,
    higher_order_information,
    kullback_leibler_divergence,
    mutual_information,
    o_information,
    s_information,
    total_correlation,
)
from syntropy.neural import multivariate_mi as neural_mi
from syntropy.neural.utils import initialize_flow, train_flow

# Fast configuration: a tiny flow trained for a couple of epochs. The default
# tests below check structural properties (shapes, finiteness, the local/average
# identity, and regression guards) that hold regardless of training quality, so
# they do not need convergence and run in ~1 second.
FAST_FLOW = {"num_layers": 2, "hidden_features": 8}
FAST_TRAIN = {"num_epochs": 2}
FAST_N = 256


def _toy_data(n=FAST_N, d=3, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, d)


# ---------------------------------------------------------------------------
# Fast tests (default suite)
# ---------------------------------------------------------------------------
def test_mutual_information_runs():
    data = _toy_data()
    ptw, mi = mutual_information(
        idxs_x=(0,),
        idxs_y=(1,),
        data=data,
        flow_kwargs=FAST_FLOW,
        train_kwargs=FAST_TRAIN,
    )
    assert np.isfinite(float(mi))
    assert ptw.shape == (FAST_N,)
    # Structural identity: pointwise values average to the expected value
    # (holds regardless of how well the flow trained).
    assert float(ptw.mean()) == pytest.approx(float(mi), abs=1e-5)

def test_kullback_leibler_divergence_runs():
    data_p = _toy_data(d=1, seed=0)
    data_q = _toy_data(d=1, seed=1)

    flow_p = train_flow(initialize_flow(dim=1, **FAST_FLOW), data_p, num_epochs=2)
    flow_q = train_flow(initialize_flow(dim=1, **FAST_FLOW), data_q, num_epochs=2)

    ptw, kl = kullback_leibler_divergence(flow_p, flow_q, n_samples=FAST_N)
    assert np.isfinite(float(kl))
    assert ptw.shape == (FAST_N,)
    # Structural identity: pointwise values average to the expected value
    # (holds regardless of how well the flows trained).
    assert float(ptw.mean()) == pytest.approx(float(kl), abs=1e-5)


# The test set may be a different size from the training set: the pointwise
# values must follow the test set.
@pytest.mark.parametrize("n_test", [FAST_N // 4, FAST_N * 2])
def test_total_correlation_test_set_size(n_test):
    ptw, tc = total_correlation(
        idxs=(0, 1, 2),
        data=_toy_data(),
        data_test=_toy_data(n=n_test, seed=1),
        flow_kwargs=FAST_FLOW,
        train_kwargs=FAST_TRAIN,
    )
    assert ptw.shape == (n_test,)
    assert np.isfinite(tc)
    assert float(ptw.mean()) == pytest.approx(tc, abs=1e-5)


@pytest.mark.parametrize("n_test", [FAST_N // 4, FAST_N * 2])
def test_higher_order_information_test_set_size(n_test):
    results = higher_order_information(
        idxs=(0, 1, 2),
        data=_toy_data(),
        data_test=_toy_data(n=n_test, seed=1),
        flow_kwargs=FAST_FLOW,
        train_kwargs=FAST_TRAIN,
    )
    for measure in results.values():
        assert measure["ptw"].shape == (n_test,)
        assert np.isfinite(measure["avg"])

    # S = TC + DTC and O = TC - DTC hold for every sample.
    tc, dtc = results["tc"]["ptw"], results["dtc"]["ptw"]
    assert torch.allclose(results["sinfo"]["ptw"], tc + dtc, atol=1e-4)
    assert torch.allclose(results["oinfo"]["ptw"], tc - dtc, atol=1e-4)


def test_flow_kwargs_not_modified():
    flow_kwargs = dict(FAST_FLOW)
    shared = {
        "data": _toy_data(),
        "flow_kwargs": flow_kwargs,
        "train_kwargs": FAST_TRAIN,
    }
    conditional_entropy(idxs_x=(0,), idxs_y=(1,), **shared)
    mutual_information(idxs_x=(0,), idxs_y=(1,), **shared)
    conditional_mutual_information(idxs_x=(0,), idxs_y=(1,), idxs_z=(2,), **shared)
    assert flow_kwargs == FAST_FLOW


@pytest.mark.parametrize(
    "measure", [dual_total_correlation, s_information, o_information]
)
@pytest.mark.parametrize("n_test", [None, FAST_N // 4])
def test_higher_order_measures_run(measure, n_test):
    ptw, avg = measure(
        idxs=(0, 1, 2),
        data=_toy_data(),
        data_test=None if n_test is None else _toy_data(n=n_test, seed=1),
        flow_kwargs=FAST_FLOW,
        train_kwargs=FAST_TRAIN,
    )
    assert ptw.shape == (n_test or FAST_N,)
    assert float(ptw.mean()) == pytest.approx(avg, abs=1e-5)


@pytest.mark.parametrize(
    "name",
    ["total_correlation", "dual_total_correlation", "s_information", "o_information"],
)
@pytest.mark.parametrize("idxs", [(0, 1, 2, 3), (3, 0, 2)])
def test_higher_order_measures_match_gaussian(monkeypatch, name, idxs):
    """
    Replacing the trained flows with exact Gaussian entropies isolates how each
    measure combines its entropies, which must then match the Gaussian module.
    """
    data = _toy_data(d=4).double()
    data[:, 3] += data[:, 0] + data[:, 1]
    data[:, 2] += 0.5 * data[:, 0]
    data_np = data.numpy().T
    cov = np.cov(data_np, ddof=0)

    def gaussian_entropy(idxs, **kwargs):
        h = gaussian.local_differential_entropy(data_np, cov=cov, idxs=idxs)
        ptw = torch.from_numpy(h.flatten())
        return ptw, ptw.mean().item(), None

    monkeypatch.setattr(neural_mi, "differential_entropy", gaussian_entropy)

    ptw, avg = getattr(neural_mi, name)(idxs=idxs, data=data)
    local = getattr(gaussian, f"local_{name}")(data_np, cov=cov, idxs=idxs)
    assert avg == pytest.approx(getattr(gaussian, name)(cov=cov, idxs=idxs), abs=1e-8)
    assert ptw.numpy() == pytest.approx(local.flatten(), abs=1e-8)


# ---------------------------------------------------------------------------
# Slow test (opt-in via `pytest --runslow`)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_converges_to_gaussian_mi():
    """
    With proper training, the neural estimate recovers the analytic Gaussian
    mutual information I = -1/2 * ln(1 - rho^2). Gated behind --runslow because
    training the flows takes ~1 minute.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    n, rho = 10_000, 0.6
    x = torch.randn(n)
    y = rho * x + np.sqrt(1 - rho**2) * torch.randn(n)
    data = torch.stack([x, y], dim=1)

    ptw, mi = mutual_information(idxs_x=(0,), idxs_y=(1,), data=data, verbose=True)

    analytic = -0.5 * np.log(1 - rho**2)
    assert float(mi) == pytest.approx(analytic, abs=3e-2)
    assert float(ptw.mean()) == pytest.approx(float(mi), abs=1e-5)


@pytest.mark.slow
def test_converges_to_gaussian_kl():
    """
    With proper training, the neural KL estimate recovers the analytic
    Kullback-Leibler divergence between two univariate Gaussians:

        D_KL(P||Q) = ln(sigma_q / sigma_p)
                     + (sigma_p^2 + (mu_p - mu_q)^2) / (2 * sigma_q^2)
                     - 1/2

    Gated behind --runslow because training two flows takes ~1 minute.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    n = 10_000
    mu_p, sigma_p = 0.0, 1.0
    mu_q, sigma_q = 1.0, 1.5

    data_p = (mu_p + sigma_p * torch.randn(n)).unsqueeze(1)
    data_q = (mu_q + sigma_q * torch.randn(n)).unsqueeze(1)

    flow_p = train_flow(initialize_flow(dim=1), data_p, verbose=True)
    flow_q = train_flow(initialize_flow(dim=1), data_q, verbose=True)

    ptw, kl = kullback_leibler_divergence(flow_p, flow_q, n_samples=10_000)

    analytic = (
        np.log(sigma_q / sigma_p)
        + (sigma_p**2 + (mu_p - mu_q) ** 2) / (2 * sigma_q**2)
        - 0.5
    )
    assert float(kl) == pytest.approx(analytic, abs=5e-2)
    assert float(ptw.mean()) == pytest.approx(float(kl), abs=1e-5)


@pytest.mark.slow
def test_converges_to_gaussian_conditionals():
    """
    With proper training, the neural conditional entropy and conditional mutual
    information recover the analytic values for a trivariate Gaussian. Gated
    behind --runslow because training three flows takes 1-2 minutes.
    """
    torch.manual_seed(0)
    # Chosen so that I(X;Y|Z) = 0.42 nats is well separated from I(X;Y) = 0.22.
    cov = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, -0.1], [0.5, -0.1, 1.0]])
    chol = torch.tensor(np.linalg.cholesky(cov), dtype=torch.float32)
    data = torch.randn(10_000, 3) @ chol.T

    ptw_h, h, _ = conditional_entropy(idxs_x=(0,), idxs_y=(1,), data=data)
    analytic_h = gaussian.conditional_entropy(idxs_x=(0,), idxs_y=(1,), cov=cov)
    assert h == pytest.approx(analytic_h, abs=3e-2)
    assert float(ptw_h.mean()) == pytest.approx(h, abs=1e-5)

    ptw_cmi, cmi = conditional_mutual_information(
        idxs_x=(0,), idxs_y=(1,), idxs_z=(2,), data=data
    )
    analytic_cmi = gaussian.conditional_mutual_information(
        idxs_x=(0,), idxs_y=(1,), idxs_z=(2,), cov=cov
    )
    assert cmi == pytest.approx(analytic_cmi, abs=3e-2)
    assert float(ptw_cmi.mean()) == pytest.approx(cmi, abs=1e-5)
