"""Checks of the synthetic protocol. These do not establish statistical validity."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fhmm import experiment as exp


def test_replay_and_selection():
    result = exp.run()
    assert result == exp.run()
    runs = result["starts"]
    assert len({result["train_seed"], result["eval_seed"], *(r["seed"] for r in runs)}) == 5
    assert all(r["converged"] and abs(r["final_change"]) <= exp.TOL for r in runs)
    assert result["selected_index"] == np.argmax([r["log_likelihood"] for r in runs])
    assert np.isfinite(result["metrics"]["mean_log_density"])
    assert len(result["metrics"]["filtered_chain_accuracy"]) == 2


def test_evaluation_is_generated_after_selection(monkeypatch):
    events = []
    simulate = exp.FHMM.simulate
    select = exp._select

    def simulate_spy(self, n, seed):
        events.append(n)
        return simulate(self, n, seed)

    def select_spy(train, seeds, max_iter):
        assert len(train) == exp.TRAIN_SIZE
        choice = select(train, seeds, max_iter)
        events.append("frozen")
        return choice

    monkeypatch.setattr(exp.FHMM, "simulate", simulate_spy)
    monkeypatch.setattr(exp, "_select", select_spy)
    exp.run()
    assert events == [exp.TRAIN_SIZE, "frozen", exp.EVAL_SIZE]


def test_label_permutation():
    truth = exp._truth()
    swapped = exp.FHMM([[0.5, 0.5]] * 2, truth.transitions,
                       [[0, -5], [0, 2]], 1.5, 0.5)
    canonical = exp._canonical_states(swapped)
    np.testing.assert_allclose(-3.5 + canonical @ [2, 5], swapped.means)


def test_coincident_means_suppress_chain_scores():
    tied = exp.FHMM([[0.5, 0.5]] * 2, exp._truth().transitions,
                    [[0, 2], [0, 2]], 0, 1)
    metrics = exp._evaluate(tied, *tied.simulate(10, 1))
    assert metrics["filtered_chain_accuracy"] is None


@pytest.mark.parametrize("history,converged,error", [
    ([0, np.nan], True, FloatingPointError),
    ([0, -1], True, FloatingPointError),
    ([0, 1], False, RuntimeError),
])
def test_invalid_fit_aborts_before_scoring(monkeypatch, tmp_path, history, converged, error):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(exp.FHMM, "fit", lambda *a, **kw:
                        SimpleNamespace(history=history, converged=converged))
    with pytest.raises(error):
        exp.main()
    issue, = tmp_path.glob("reports/issues/*.json")
    assert json.loads(issue.read_text())["resolution_status"] == "BLOCKED"
