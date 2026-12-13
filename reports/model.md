# FHMM implementation review

The model role implemented and checked the Gaussian special case of Martin K §§2–3 for synthetic sequences. Each discrete step represents one transition per chain. Observations are complete, scalar and conditionally independent with common positive standard deviation. Inputs should be on a numerically reasonable scale. Treat each instance as fixed and construct a new instance for different parameters.

Inference uses normalized log forward and backward messages. Smoothing uses future data and cannot supply causal features. Pair probabilities are accumulated per step. Exact dense inference requires quadratic work per step in the number of joint states, capped at 1,024. EM uses chain marginal counts and weighted least squares with state zero as reference. A row receiving no expected transitions retains its previous values. The scale floor defaults to 1e-6 in observation units. Check the fitted scale against the floor. A likelihood decrease larger than 1e-10 times the previous absolute likelihood (minimum multiplier one), filter or posterior normalization loss, arithmetic overflow or deficient design rank raises an error. Exponentiating tiny posterior weights can still round them to zero. The iteration cap returns a nonconverged fit if tolerance was never met.

## Synthetic checks

Ran `python -m pytest tests/test_model.py -q` with 19 passes including exhaustive paths and an independent one-step EM check. A smoke run simulated 200 points with seed 42, two binary chains with uniform initial laws, self-transition 0.9, effects [0,1] and [0,2], intercept 0 and sigma 0.3. Starting at those same parameters, default EM met tolerance after 11 updates. This checks execution only.

## Open limitations

Chain and state permutations remain possible. Shared or overlapping effects can obscure recovery. Initialization can lead to local optima, and a single sequence provides little information about the initial distribution. No real-data inference, large-state approximation, or heavy-tailed emission validation was attempted by this role.

A review regression uses one very large observation (1e10) after two equally plausible initial states converge on one destination. Before the fix, transition mass rounded to 2 for one transition. Inference now raises FloatingPointError when posterior normalization fails. The model role added this nineteenth test after the testing role finished its original suite.
