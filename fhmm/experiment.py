"""SYN-001. A small, well-separated two-chain recovery experiment."""
import json

import numpy as np

from .issues import record_failure
from .model import FHMM

TRAIN_SIZE = 400
EVAL_SIZE = 200
TOL = 1e-5
STARTS = 3


def _truth():
    return FHMM(
        [[0.5, 0.5], [0.5, 0.5]],
        [[[0.9, 0.1], [0.12, 0.88]], [[0.78, 0.22], [0.24, 0.76]]],
        [[0, 2], [0, 5]], -3.5, 0.5,
    )


def _initial(train, seed):
    """Approximate four equally populated modes using training quantiles."""
    rng = np.random.default_rng(seed)
    lo, second, third, hi = np.quantile(train, [0.125, 0.375, 0.625, 0.875])
    effects = [[0, (q - lo) * rng.uniform(0.9, 1.1)] for q in [second, third]]
    transitions = [[[p, 1-p], [1-p, p]] for p in rng.uniform(0.6, 0.95, 2)]
    return FHMM([[0.5, 0.5]] * 2, transitions, effects, lo, (hi - lo) / 10)


def _select(train, seeds, max_iter):
    """Require every planned fit to converge before evaluating any candidate."""
    runs = []
    fits = []
    for seed in seeds:
        fit = _initial(train, seed).fit(train, max_iter=max_iter, tol=TOL)
        history = np.asarray(fit.history)
        if not np.isfinite(history).all() or np.any(np.diff(history) < -TOL):
            raise FloatingPointError(f"Invalid EM likelihood history at start {seed}: {history}")
        if not fit.converged or len(history) < 2 or abs(history[-1] - history[-2]) > TOL:
            raise RuntimeError(f"Start {seed} did not converge in {max_iter} iterations: {history}")
        runs.append(dict(seed=seed, iterations=len(history)-1, log_likelihood=history[-1],
                         final_change=history[-1]-history[-2], converged=True))
        fits.append(fit.model)
    best = int(np.argmax([r["log_likelihood"] for r in runs]))
    return fits[best], best, runs


def _canonical_states(model):
    """Order binary chains by contrast magnitude and orient low to high."""
    delta = np.array([w[1] - w[0] for w in model.effects])
    states = np.where(delta < 0, 1 - model.states, model.states)
    return states[:, np.argsort(abs(delta))]


def _evaluate(model, observed, states):
    inference = model.infer(observed)
    if not np.isfinite(inference.log_likelihood) or not np.isfinite(inference.filtered).all():
        raise FloatingPointError("Nonfinite evaluation likelihood or filtering probability")
    separation = float(np.min(np.diff(np.sort(model.means))) / model.sigma)
    accuracy = None
    if separation > 1e-8:
        probability_high = inference.filtered @ _canonical_states(model)
        accuracy = ((probability_high >= 0.5) == states).mean(axis=0).tolist()
    return dict(mean_log_density=inference.log_likelihood / len(observed),
                minimum_gap_in_sigma=separation, filtered_chain_accuracy=accuracy)


def run(seed=2026, max_iter=100):
    """Generate evaluation observations only after freezing model selection."""
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(STARTS + 2)]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Duplicate synthetic random seeds")
    truth = _truth()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        train, _ = truth.simulate(TRAIN_SIZE, seeds[0])
        model, best, runs = _select(train, seeds[2:], max_iter)
        observed, states = truth.simulate(EVAL_SIZE, seeds[1])
        metrics = _evaluate(model, observed, states)
        metrics["sorted_mean_rmse"] = float(np.sqrt(np.mean(
            (np.sort(model.means) - np.sort(truth.means)) ** 2)))
    return dict(experiment="SYN-001", source="synthetic", seed=seed,
                train_seed=seeds[0], eval_seed=seeds[1], train_size=TRAIN_SIZE,
                eval_size=EVAL_SIZE, starts=runs, selected_index=best, metrics=metrics)


def main():
    try:
        print(json.dumps(run(), indent=2, allow_nan=False))
    except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        record_failure("SYN-001", "Finite, converged synthetic fits and held-out scores",
                       "Synthetic run aborted", str(exc), "python -m fhmm.experiment",
                       "Inspect convergence, numerical diagnostics and model inputs")
        raise


if __name__ == "__main__":
    main()
