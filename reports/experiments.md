# Experiment register

## SYN-001 · Independent synthetic recovery · 2026-12-12

Statistical validation role. Execution completed for the default seed. Statistical generalization remains **UNVERIFIED**. This is a new simulation design. No observations from the supplied bars, tick data or paper experiments were used.

Run `python -m fhmm.experiment` from the repository root. The JSON output identifies the random streams, final likelihood changes and evaluation metrics. The program stops and logs a failure under `reports/issues/` for nonconvergence or detected numerical failure.

### Design

Two independent binary Markov chains start uniformly. The probabilities of staying in states 0 and 1 are respectively (0.90, 0.88) and (0.78, 0.76). The observation has baseline −3.5 and additive effects +2 and +5 for the two high states. Independent centered Gaussian noise has standard deviation 0.5. The model family and chain sizes are known in advance.

NumPy SeedSequence with root 2026 produced training seed 2727543821 and evaluation seed 2207150826. Three independently randomized starts use only the 400 training observations. The initialization approximates four equally populated modes from training quantiles. Require all three fits to converge within 100 EM updates at absolute total log likelihood change ≤ 0.00001. Check histories for nonfinite values and decreases. Freeze the highest training likelihood fit before generating the independent 200-observation sequence. Evaluate from the fitted initial law, without carrying over the training filter.

| Start seed | EM updates | Final train log likelihood | Final change | Converged |
| --- | ---: | ---: | ---: | --- |
| 508070823 | 12 | −606.91043646 | 0.00000783 | yes |
| 1505698380 | 14 | −606.91043619 | 0.00000745 | yes |
| 1703033196 | 17 | −606.91043528 | 0.00000620 | yes |

The last start won by less than the convergence tolerance. No numerical warnings or failed starts were observed. Mean evaluation log predictive density was −1.657994 nats per observation. Root mean squared error between sorted fitted and generating joint means was 0.015415 observation units.

### Identifiability and limitations

Orient each fitted binary chain by increasing emission contribution and order chains by absolute contrast. This uses fitted parameters alone. The generating labels already follow that convention. Filtered marginal classifications at probability ≥ 0.5 agreed with simulated labels on 99% and 100% of evaluation observations respectively. Filtering includes the current measurement. These scores do not measure future-state forecast accuracy.

The smallest fitted joint mean gap was 4.045 fitted standard deviations. For a gap ≤ 1e−8 standard deviations the protocol suppresses chain accuracy because emission ordering becomes ambiguous. This numerical guard cannot diagnose weak identification at larger gaps. Label symmetry, low occupancy and local optima remain possible. Similar training likelihoods do not establish uniqueness. One path gives little information about initial probabilities. Unequal occupancy can undermine the quantile start. Replications across seeds, weak separation, misspecification and uncertainty estimation remain unverified. No inference about real time series follows.

### Tests

`python -m pytest tests/test_experiment.py -q` ran 7 passing cases. They cover replay and selection, timing of evaluation generation, reversed and swapped labels, coincident means, and injected nonfinite history, decreasing likelihood and nonconvergence. Injected failures logged temporary issues and aborted scoring as expected.
