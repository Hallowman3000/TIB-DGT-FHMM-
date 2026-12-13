"""Regression for REV-001, deterministic transition with an extreme observation."""
import pytest

from fhmm.model import FHMM


@pytest.mark.parametrize("x", [1e5, 1e8, 1e10])
def test_lost_transition_mass_is_reported(x):
    model = FHMM([[0.5, 0.5]], [[[1, 0], [1, 0]]], [[0, 1]], 0, 1)
    with pytest.raises(FloatingPointError, match="transition posterior normalization"):
        model.infer([0.5, x])
