"""Synthetic software tests. Tiny path enumeration is independent of forward-backward."""
from itertools import product
from math import log, prod
from statistics import NormalDist

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from fhmm.model import FHMM


def parameters():
    return dict(
        initial=[[0.8, 0.2], [0.25, 0.45, 0.30]],
        transitions=[
            [[0.7, 0.3], [0.2, 0.8]],
            [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.4, 0.4]],
        ],
        effects=[[0, -1.5], [0, 0.6, 1.8]],
        intercept=0.2,
        sigma=0.7,
    )


def enumerate_paths(y, initial, transitions, effects, intercept, sigma):
    states = list(product(*(range(len(p)) for p in initial)))
    posterior = np.zeros((len(y), len(states)))
    counts = np.zeros((len(states), len(states)))
    likelihood = 0.0
    for path in product(range(len(states)), repeat=len(y)):
        weight = prod(p[s] for p, s in zip(initial, states[path[0]]))
        for t, j in enumerate(path):
            if t:
                previous = states[path[t - 1]]
                weight *= prod(a[u][v] for a, u, v in zip(transitions, previous, states[j]))
            mean = intercept + sum(w[s] for w, s in zip(effects, states[j]))
            weight *= NormalDist(mean, sigma).pdf(y[t])
        likelihood += weight
        for t, j in enumerate(path):
            posterior[t, j] += weight
            if t:
                counts[path[t - 1], j] += weight
    return log(likelihood), posterior / likelihood, counts / likelihood


def test_inference_against_all_paths_and_prefixes():
    params = parameters()
    model = FHMM(**params)
    assert_array_equal(model.states, list(product(range(2), range(3))))
    y = np.array([0.2, -0.3, 1.1, -0.8])
    answer = model.infer(y)
    for length in range(1, len(y) + 1):
        ll, posterior, counts = enumerate_paths(y[:length], **params)
        result = model.infer(y[:length])
        assert result.log_likelihood == pytest.approx(ll, abs=1e-12)
        assert_allclose(result.smoothed, posterior, atol=1e-12)
        assert_allclose(result.counts, counts, atol=1e-12)
        assert_allclose(answer.filtered[length - 1], posterior[-1], atol=1e-12)


def test_first_em_update_matches_expected_sufficient_statistics():
    params = parameters()
    y = np.array([0.2, -0.3, 1.1, -0.8])
    model = FHMM(**params)
    ll, posterior, counts = enumerate_paths(y, **params)
    fit = model.fit(y, max_iter=1, tol=1e-12)
    assert not fit.converged
    assert len(fit.history) == 2
    assert fit.history[0] == pytest.approx(ll)
    assert fit.history[-1] > ll
    assert model.infer(y).log_likelihood == pytest.approx(ll)
    updated = fit.model
    assert updated.infer(y).log_likelihood == pytest.approx(fit.history[-1])
    # Sum the path weights over the other chain to get chain-specific counts.
    for chain, size in enumerate([2, 3]):
        indicator = np.eye(size)[model.states[:, chain]]
        assert_allclose(updated.initial[chain], posterior[0] @ indicator)
        totals = indicator.T @ counts @ indicator
        assert_allclose(updated.transitions[chain], totals / totals.sum(axis=1, keepdims=True))
        assert updated.effects[chain][0] == 0
    # At a least squares optimum each design column is orthogonal to residuals.
    residuals = y[:, None] - updated.means
    for group in (np.ones(6), model.states[:, 0], model.states[:, 1] == 1, model.states[:, 1] == 2):
        assert abs(np.sum(posterior * residuals * group)) < 1e-10
    assert updated.sigma**2 == pytest.approx(np.sum(posterior * residuals**2) / len(y))


def test_zero_probabilities_and_log_domain():
    model = FHMM([[1, 0], [0, 1]], [np.eye(2), np.eye(2)], [[0, 2], [0, 3]], 0, 1)
    y, states = model.simulate(20, seed=14)
    assert_array_equal(states, np.tile([0, 1], (20, 1)))
    assert_array_equal(y, model.simulate(20, seed=14)[0])
    result = model.infer(np.full(20, 103.0))
    assert result.log_likelihood == pytest.approx(-10 * (100**2 + log(2 * np.pi)))
    assert_array_equal(result.smoothed[:, 1], np.ones(20))
    assert result.counts[1, 1] == pytest.approx(19)


@pytest.mark.parametrize("bad", [
    {"sigma": 0}, {"sigma": np.nan}, {"intercept": np.inf},
    {"initial": [[-0.1, 1.1], [0.2, 0.5, 0.3]]},
    {"transitions": [np.ones((2, 2)), np.eye(3)]},
    {"effects": [[1, 2], [0, 2, 3]]},
    {"effects": [[0, 1], [0, 2]]},
])
def test_reject_invalid_parameters(bad):
    with pytest.raises(ValueError):
        FHMM(**(parameters() | bad))


@pytest.mark.parametrize("y", [[], [0, np.nan], [np.inf], [[1], [2]]])
def test_reject_invalid_observations(y):
    with pytest.raises(ValueError):
        FHMM(**parameters()).infer(y)


def test_chain_order_is_not_identifiable():
    params = parameters()
    y = [-0.1, 0.3, 0.2, -0.4]
    original = FHMM(**params).infer(y)
    for key in ("effects", "initial", "transitions"):
        params[key].reverse()
    swapped = FHMM(**params).infer(y)
    assert original.log_likelihood == pytest.approx(swapped.log_likelihood)
    reindexed = swapped.smoothed.reshape(len(y), 3, 2).transpose(0, 2, 1)
    assert_allclose(original.smoothed, reindexed.reshape(len(y), 6))


def test_impossible_to_estimate_unvisited_effect():
    model = FHMM([[1, 0], [0, 1]], [np.eye(2), np.eye(2)], [[0, 2], [0, 3]], 0, 1)
    with pytest.raises(FloatingPointError, match="rank-deficient"):
        model.fit([1, 2, 3])


def test_extreme_overflow_is_reported():
    with pytest.raises(FloatingPointError):
        FHMM(**parameters()).infer([1e200])


def test_variance_floor_convergence():
    model = FHMM([[1], [1]], [[[1]], [[1]]], [[0], [0]], 0, 1)
    fit = model.fit([3, 3, 3], min_sigma=0.1, max_iter=3)
    assert fit.converged
    assert fit.model.intercept == pytest.approx(3)
    assert fit.model.sigma == pytest.approx(0.1)
    assert np.all(np.diff(fit.history) >= -1e-10)
    assert abs(fit.history[-1] - fit.history[-2]) <= 1e-6


def test_extreme_observation_cannot_silently_corrupt_transition_counts():
    model = FHMM([[.5, .5]], [[[1, 0], [1, 0]]], [[0, 1]], 0, 1)
    with pytest.raises(FloatingPointError, match="posterior normalization"):
        model.infer([0.5, 1e10])
