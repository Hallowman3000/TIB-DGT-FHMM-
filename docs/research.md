# Research traceability and mathematical review

The literature agent reviewed the text of all three supplied PDFs in `Research papers/` before development. Section references below refer to those documents. The model is a small synthetic research baseline. No source performance numbers have been adopted as targets.

| Source | Evidence and scope | Decision |
| --- | --- | --- |
| Martin K, *Factorial hidden Markov models for regime detection and forecasting in financial markets: a Python implementation*, Dec 12, 2026, 26 pages | §§2–4 give the joint distribution, emission model, estimation and inference. §§5–8 discuss diagnostic checks, simulation and evaluation. §§10–12 discuss additional streams, practical caveats and extensions. | Use parallel chains on a common observation index. Keep a scalar Gaussian subset and evaluate it independently. The paper describes its evidence as simulated (§11). |
| Kai-Yuan Chen, Kai-Hsin Chen and Jyh-Shing Roger Jang, *Dynamic Grid Trading Strategy: From Zero Expectation to Market Outperformance*, arXiv:2506.11921v1, 7 pages | §2.2, equations (1)–(6) concern finite boundaries under symmetric moves and a fee-free idealization. The recurrence (4) describes time to absorption. §§3–5 study a different procedure with resets and historical observations. | No FHMM likelihood, estimation method or latent-state validation follows from the boundary argument. Exclude strategy logic and historical performance claims. |
| *RA-DGT / Financial Machine Learning Knowledge Base*, 9 pages | pp. 1, 8–9 describe a secondary reading companion with proposed review criteria. pp. 2–7 cover granularity, dependence, leakage, repeated tests, uncertainty and structural change. | Treat bars as bars. The cumulative signed tick count on p. 2 needs tick order, which OHLC observations lack. Keep independent series separate. Fit transformations and choose configurations using training data only. |

## Probability model

Martin K §2.1 specifies independent, time-homogeneous first-order chains. Let
$s=(s_1,\ldots,s_M)$ index one of $N=\prod_m K_m$ Cartesian states.
In row-vector notation the source's Kronecker products give

$$
\pi(s)=\prod_m\pi_m(s_m),\qquad A(s,r)=\prod_m A_m(s_m,r_m).
$$

Summing a row factors into the product of chain row sums, each one. This gives
$\sum_m K_m(K_m-1)$ free transition probabilities, four for two binary
chains. Observations generally induce posterior dependence, so multiplying
independently inferred chain posteriors would discard information.

Martin K §2.2 uses a Student distribution with additive location and additive
log-scale. Taking its Gaussian limit and setting all log-scale effects to zero
gives the project restriction

$$
X_t\mid S_t=s\sim\mathcal N\left(c+\sum_m w_m(s_m),\sigma^2\right).
$$

The first state of each chain has zero effect to remove offset redundancy.
Noise terms are independent conditional on the path. One transition is taken per observation step. This ignores irregular elapsed time, within-state dynamics, heteroscedasticity and heavy tails.

## Inference and estimation

With $B_t$ diagonal in the conditional densities, the likelihood in §3.1 is

$$
L=\pi B_1 A B_2\cdots A B_T\mathbf{1}.
$$

Forward propagation alternates transition and emission weighting. Rescaling at
each step and summing the log normalizers, or using log-sum-exp, preserves
the likelihood in exact arithmetic. The implementation normalizes log
forward vectors and uses log-add-exp reductions. Under §4.1, prediction at step $t$ uses
information through $t-1$, filtering through $t$, and smoothing the entire
sequence. A smoothed posterior describes history. It leaks future information
if used as a contemporaneous prediction. Marginal posterior modes need not
form the most probable joint path.

In the §3.2 expectation step, forward and backward messages yield smoothed
occupancies $\gamma_t(s)$ and expected joint transition counts $\xi(s,r)$
summed over adjacent times. Each of the $T-1$ transitions contributes unit
posterior mass. For chain $m$, sum counts over all other state coordinates
and normalize each source row. The first occupancy marginalized to each
chain gives its unconstrained initial-distribution update. A row with no mass
has no data-determined update, so the implementation retains its old row.

For Gaussian emissions, substituting the restricted density into §3.2's
weighted objective gives a direct derivation. At fixed positive common
variance, maximizing that objective minimizes

$$
\sum_{t,s}\gamma_t(s)\left[x_t-c-\sum_m w_m(s_m)\right]^2.
$$

The unconstrained common variance is the minimized weighted sum divided by
$T$, since occupancies sum to one at each step. This specialization avoids
the paper's numerical Student likelihood optimization. A variance floor
changes the feasible parameter set and guards against collapse. The default
standard deviation floor is $10^{-6}$ in observation units. Rank-deficient
emission designs raise an error. Monitor
likelihood differences, iteration limits, finite arithmetic and singular
designs. Convergence alone cannot certify a global optimum.

Dense joint forward-backward costs $O(TN^2)$ per pass (§3.1). Storing
messages and accumulating pair counts incrementally as implemented requires
$O(TN+N^2)$ space plus $O(NM)$ state indices. A 1024-state cap limits the
joint state count. Available memory and time may impose tighter limits.
Multiply pass cost by iterations and starts, plus the emission solve.
Transition parameter savings leave exponential growth in the chain count.
The source discusses structured multiplication and approximate methods in
§§3.1 and 12.2. Its timing table is hardware-specific.

## Independent checks and open questions

A standalone NumPy calculation enumerated all 64 paths for three observations
$(-0.2,0.7,1.2)$, unit noise standard deviation, means $(0,1,2,3)$ in
lexicographic product order, initial vectors $(0.3,0.7)$ and $(0.6,0.4)$,
and transition matrices with first columns $(0.8,0.4)$ and $(0.9,0.3)$
(second columns are complements). Forward likelihood agreed with enumeration
at relative tolerance $10^{-13}$, yielding log likelihood
$-4.894027034195998$. Both sets of chain transition counts agreed at the same
tolerance. Total joint count was two to rounding. This checks the formulas
independently of the software tests.

The baseline constraint still permits state relabeling with a changed
intercept and exchange of entire chains. Equal joint means can make distinct
states observationally indistinguishable at a single step. Weak effects,
rare transitions and similar dynamics complicate separation even over time
(§§3.3, 7.3–7.5, 12). Use training-only alignment or permutation-invariant
metrics. Keep all starts visible and freeze model choices before evaluation.
A single trajectory cannot quantify between-path uncertainty. For overlapping
labels, exclude training intervals intersecting evaluation and assess
additional gaps for dependence (companion pp. 3–5).

The cited book and external implementations were not supplied for verification.
The FHMM PDF contains figure placeholders and references a §9.3 absent
between §§9.2 and 10. Its reported results remain independently unverified.
No historical latent-state ground truth follows from file validation.
