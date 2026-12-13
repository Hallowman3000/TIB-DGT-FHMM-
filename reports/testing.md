# Software testing review

Scope is synthetic software behavior. Run `/workspace/fhmm-env/bin/python -m pytest -q tests/test_model.py` from the repository root in the prepared environment.

## Assumptions and method

The reference calculation uses the independent chain law and additive mean described in Martin K §§2–3 with a common Gaussian standard deviation. The test uses a fixed asymmetric two-by-three state space so reversing a transition or mixing up chain axes changes the result. At four observations it can afford all 1,296 paths. It uses scalar normal densities, products and sums, independent of the implementation's joint recursion. Each prefix has its own posterior so the final filtered distribution at that prefix can be checked for future leakage. Occupancies and counts also test the first EM update, including residual orthogonality for each free mean coefficient.

Other checks cover exact zeros, an extreme but representable log likelihood, simulation repeatability, malformed inputs, and invariance to chain permutation. The last property prevents assigning semantic labels to chains by array order alone.

## Limits

The direct probability calculation is only appropriate for short, moderate inputs. These checks cannot establish statistical consistency, global optimality, practical identifiability, large-scale performance or validity on real data. No market observations enter these tests.

## Findings

All 18 synthetic cases passed, with no skipped cases or unresolved software failures in this scope. Prefix filtering and smoothed counts matched enumeration. One EM step improved the fixture likelihood and satisfied the moment checks. A constant signal reached the specified scale floor and convergence tolerance. The model raised the expected numerical exceptions for an unvisited effect and overflow. Chain exchange preserved likelihood, leaving label identity unresolved without additional constraints.

## Integration rerun

After independent review, the full suite passed 45 cases in the prepared Python 3.12 environment. These included 19 model cases, three independent stress cases for REV-001, 15 ingestion cases, seven experiment protocol cases and one check for persistent unique failure reports. Two consecutive SYN-001 executions produced byte-identical JSON in this environment. Cross-platform bitwise reproducibility remains unverified.
