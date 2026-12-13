"""Exact dense inference for small, univariate Gaussian factorial HMMs."""

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np


@dataclass(frozen=True)
class Inference:
    log_likelihood: float
    filtered: np.ndarray
    smoothed: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class Fit:
    model: "FHMM"
    history: tuple[float, ...]
    converged: bool


def _probabilities(values, shape):
    a = np.asarray(values, dtype=float)
    if (a.shape != shape or not np.isfinite(a).all() or (a < 0).any()
            or not np.allclose(a.sum(axis=-1), 1, rtol=0, atol=1e-10)):
        raise ValueError("expected normalized nonnegative probabilities")
    return a / a.sum(axis=-1, keepdims=True)


def _positive_integer(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("expected a positive integer")


class FHMM:
    """Specify one initial vector, row transition matrix and effect vector per chain.

    State zero has zero effect in each chain. Joint states use lexicographic
    order. Parameters are copied on construction and should be treated as fixed.
    """

    def __init__(self, initial, transitions, effects, intercept, sigma):
        sizes = tuple(np.size(p) for p in initial)
        if not sizes or min(sizes) < 1 or len(sizes) != len(transitions) or len(sizes) != len(effects):
            raise ValueError("inconsistent or empty chains")
        if prod(sizes) > 1024:
            raise ValueError("dense implementation limited to 1024 joint states")
        self.initial = tuple(_probabilities(p, (k,)) for p, k in zip(initial, sizes))
        self.transitions = tuple(_probabilities(a, (k, k)) for a, k in zip(transitions, sizes))
        self.effects = tuple(np.array(w, dtype=float) for w in effects)
        for w, k in zip(self.effects, sizes):
            if w.shape != (k,) or not np.isfinite(w).all() or w[0] != 0:
                raise ValueError("each effect vector needs finite entries and zero baseline")
        self.intercept, self.sigma = float(intercept), float(sigma)
        if not np.isfinite([self.intercept, self.sigma]).all() or self.sigma <= 0:
            raise ValueError("expected finite intercept and positive finite sigma")

        self.states = np.array(list(product(*(range(k) for k in sizes))))
        self.means = np.full(len(self.states), self.intercept)
        self._log_initial = np.zeros_like(self.means)
        self._log_transition = np.zeros((len(self.states), len(self.states)))
        # Zero probability is an exact structural constraint.
        with np.errstate(divide="ignore", over="raise"):
            for s, p, a, w in zip(self.states.T, self.initial, self.transitions, self.effects):
                self.means += w[s]
                self._log_initial += np.log(p[s])
                self._log_transition += np.log(a[np.ix_(s, s)])

        for array in (*self.initial, *self.transitions, *self.effects, self.states, self.means):
            array.setflags(write=False)

    @np.errstate(over="raise", invalid="raise")
    def simulate(self, n, seed):
        """Generate observations and a time-by-chain hidden state array."""
        _positive_integer(n)
        rng = np.random.default_rng(seed)
        states = np.empty((n, len(self.initial)), dtype=int)
        means = np.full(n, self.intercept)
        for s, p, a, w in zip(states.T, self.initial, self.transitions, self.effects):
            s[0] = rng.choice(len(p), p=p)
            for t in range(1, n):
                s[t] = rng.choice(len(p), p=a[s[t - 1]])
            means += w[s]
        return means + self.sigma * rng.standard_normal(n), states

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def infer(self, y):
        """Return joint-state posteriors and summed expected transition counts."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError("expected a nonempty vector of finite observations")
        residual = (y[:, None] - self.means) / self.sigma
        emission = -0.5 * residual**2 - np.log(self.sigma) - 0.5 * np.log(2 * np.pi)
        lse = np.logaddexp.reduce
        a = self._log_transition
        forward = np.empty_like(emission)
        scales = np.empty(len(y))
        for t, density in enumerate(emission):
            prior = self._log_initial if t == 0 else lse(forward[t-1, :, None] + a, axis=0)
            joint = prior + density
            scales[t] = lse(joint)
            forward[t] = joint - scales[t]

        smooth = np.empty_like(forward)
        smooth[-1] = np.exp(forward[-1])
        counts = np.zeros_like(a)
        backward = np.zeros_like(self.means)
        for t in range(len(y)-1, 0, -1):
            step = a + (emission[t] + backward)
            pairs = forward[t-1, :, None] + step
            probabilities = np.exp(pairs - lse(pairs.ravel()))
            if abs(probabilities.sum() - 1) > 1e-10:
                raise FloatingPointError("lost transition posterior normalization")
            counts += probabilities
            backward = lse(step, axis=1) - scales[t]
            posterior = forward[t-1] + backward
            smooth[t-1] = np.exp(posterior - lse(posterior))
        filtered = np.exp(forward)
        if not np.allclose(filtered.sum(axis=1), 1, atol=1e-10, rtol=0):
            raise FloatingPointError("lost filter normalization")
        if not np.allclose(smooth.sum(axis=1), 1, atol=1e-10, rtol=0):
            raise FloatingPointError("lost smoothed posterior normalization")
        return Inference(float(scales.sum()), filtered, smooth, counts)

    def _maximize(self, y, result, min_sigma):
        initial, transitions, blocks = [], [], []
        for s, old in zip(self.states.T, self.transitions):
            indicators = np.eye(len(old))[s]
            blocks.append(indicators[:, 1:])
            initial.append(result.smoothed[0] @ indicators)
            counts = indicators.T @ result.counts @ indicators
            total = counts.sum(axis=1, keepdims=True)
            transitions.append(np.divide(counts, total, out=old.copy(), where=total > 0))

        # Collapse repeated design rows to one weighted mean per joint state.
        design = np.column_stack([np.ones(len(self.states)), *blocks])
        weights = result.smoothed.sum(axis=0)
        root = np.sqrt(weights)
        target = np.divide(result.smoothed.T @ y, root, out=np.zeros_like(root), where=root > 0)
        coef, _, rank, _ = np.linalg.lstsq(root[:, None] * design, target, rcond=None)
        if rank < design.shape[1]:
            raise FloatingPointError("rank-deficient emission design")
        offsets = np.cumsum([block.shape[1] for block in blocks])
        effects = [np.r_[0., w] for w in np.split(coef[1:], offsets[:-1])]
        errors = y[:, None] - design @ coef
        variance = np.sum(result.smoothed * errors**2) / len(y)
        return FHMM(initial, transitions, effects, coef[0], max(np.sqrt(variance), min_sigma))

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def fit(self, y, max_iter=100, tol=1e-6, min_sigma=1e-6):
        """EM on one training sequence. Use absolute total log-likelihood tolerance."""
        _positive_integer(max_iter)
        if not np.isfinite([tol, min_sigma]).all() or tol < 0 or not 0 < min_sigma <= self.sigma:
            raise ValueError("check tolerance and sigma floor against initial model")
        y = np.asarray(y, dtype=float)
        if y.size < 2:
            raise ValueError("training requires at least two observations")
        model = self
        result = model.infer(y)
        history = [result.log_likelihood]
        for _ in range(max_iter):
            model = model._maximize(y, result, min_sigma)
            result = model.infer(y)
            change = result.log_likelihood - history[-1]
            if change < -1e-10 * max(1, abs(history[-1])):
                raise FloatingPointError("EM log-likelihood decreased")
            history.append(result.log_likelihood)
            if abs(change) <= tol:
                return Fit(model, tuple(history), True)
        return Fit(model, tuple(history), False)
