# Does the tracking-accuracy rule hold at larger distances?

Test at distances 7, 9 and 11, 25 December 2026. The predictions were locked before any test data existed.

## Verdict

**Yes overall, so by the preset rule the project continues. But the result rests on the fast-oscillation scenario, and two of the four locked rules failed.**

The rule being tested:

> extra logical errors = exp(k × distance × v) − 1, where v is the mean squared error in the log noise rates the decoder used

"Extra" means compared with a decoder that knows the true rates. Distances 3 and 5 gave k = 0.066.

| Locked rule | Result | Outcome |
| --- | --- | --- |
| **1. Decides the project.** k at each new distance is between half and twice 0.066 | 0.067 at d=7, 0.067 at d=9, 0.074 at d=11 | **Met** |
| **2.** Cost grows as distance to a power between 0.5 and 1.5 | Power 1.14 (1.02 to 1.24) | **Met** |
| **3.** Counting only errors that differ between locations predicts better than counting all errors | Typical miss 0.0218 against 0.0228; the interval of the difference includes zero (−0.0019 to 0.0005) | **Not met** |
| **4.** The rule picks the better of two methods at least 90% of the time | 53 of 60 (88%) | **Not met** |

Brackets are 95% intervals from resampling whole trajectories.

![Extra errors against tracking error, and fitted strength by distance](../experiments/distance_rule.png)

## The main weakness: small tracking errors

Fast oscillation (S7) has far larger tracking errors than any other scenario, so it dominates the fit. Without it, the rule is not confirmed:

| Fitted k | d=3 | d=5 | d=7 | d=9 | d=11 |
| --- | --- | --- | --- | --- | --- |
| All scenarios | 0.065 | 0.067 | 0.067 | 0.067 | 0.074 |
| Without S7 | 0.043 (0.036 to 0.052) | 0.065 (0.059 to 0.073) | 0.078 (0.058 to 0.096) | **0.144** (0.084 to 0.201) | 0.130 (0.033 to 0.201) |

- **The strength seems to rise with distance.** At d=9 it is just outside the allowed range (0.033 to 0.133), although its interval overlaps that range.
- **In absolute terms the misses are small.** The rule's cost differs from the observed cost by 0.4 percentage points on average, and 1.9 at most, because these trackers cost little to begin with.
- **The cause is not settled.** Failures concentrate in the noisiest periods, when tracking is also worst. Allowing for that lowers k to 0.121 at d=9 and 0.096 at d=11, which explains only part of the rise. Few failures at large distance also add noise: as few as 178 in one case.

This check was added after the predictions were locked but before the test data were seen. It does not change the outcome of rule 1.

## Why rules 3 and 4 failed

**Rule 4: every wrong call was uniform drift (S2), where all qubits change together.** The rule expected outdated rates to cost 2.9% to 4.6% there. The observed cost was zero or slightly negative. In the other scenarios the rule was right 48 times out of 48, though S4 had no predicted differences large enough to count.

**Rule 3 was a weak test.** It covered only the two trackers, whose errors are mostly not shared between qubits, so the two ways of counting were nearly the same.

Two exploratory checks, done after seeing the scores, suggest that shared errors really are close to free:

- For the static decoder, counting only unshared error predicts better (typical miss 0.039 against 0.046; interval of the difference −0.009 to −0.005).
- Rule 4 repeated with unshared error gets 46 of 46 right. S2 mostly drops out, because it no longer predicts a difference there.

These need a new locked test before they can be claimed.

## Forecasts against results

Extra logical errors at distance 11, both decoders combined. Forecasts assumed tracking would be as accurate as at distance 5.

| Scenario | Static, average rates: forecast | observed | Sliding window: forecast | observed | METIS: forecast | observed |
| --- | --- | --- | --- | --- | --- | --- |
| S2 uniform drift | 4.6% | −0.4% (−0.7 to −0.2) | 0.4% | −0.1% (−0.2 to 0.1) | 0.1% | −0.1% (−0.2 to 0.1) |
| S3 independent drift | 9.7% | 10.0% (7.6 to 12.4) | 1.5% | 0.7% (−0.9 to 2.1) | 0.6% | 1.0% (−0.4 to 2.1) |
| S4 hotspot | 3.9% | 2.9% (0.1 to 5.5) | 0.4% | 0.8% (−0.2 to 1.6) | 0.2% | 0.5% (−0.3 to 1.4) |
| S5 abrupt shift | 12.1% | 7.0% (5.9 to 8.8) | 1.1% | 0.9% (0.5 to 1.3) | 0.7% | 0.8% (0.5 to 1.1) |
| S6 bursts | 10.9% | 8.3% (5.6 to 10.8) | 4.2% | 2.2% (−0.1 to 4.3) | 2.9% | 1.2% (−0.8 to 3.0) |
| S7 fast oscillation | 35.4% | 30.8% (27.6 to 33.4) | 51.0% | 50.3% (47.1 to 52.6) | 23.2% | 19.9% (17.0 to 22.3) |

Forecasts for the static decoder were too high by 2.4 points on average across the three distances. S2 and S5 were furthest out, and both have a large shared error.

## What this means for METIS

- **Ordinary drift: still almost no gain.** Averaged over S3 to S6, METIS made 0.3% fewer errors than the sliding window at every new distance. At 9 and 11 that cannot be told apart from zero.
- **Tracking at all is worth it when qubits drift differently.** At distance 11, outdated average rates cost 3% to 10% in S3 to S6. A sliding window removes most of that.
- **Fast oscillation is the exception, and the gain grows with distance.** This comparison was not one of the locked rules.

| S7, METIS compared with | d=7 | d=9 | d=11 |
| --- | --- | --- | --- |
| Static decoder, average rates | 4.5% fewer errors (3.6 to 5.4) | 6.1% (5.0 to 7.1) | 8.3% (5.8 to 10.7) |
| Sliding window | 12.4% fewer (11.5 to 13.3) | 16.4% (14.7 to 17.7) | 20.2% (18.2 to 21.9) |

The static decoder is the fairer comparison, because the sliding window does worse than not adapting at all in S7. The static decoder also has an advantage: its rates are averaged over the whole run, including the future.

## How accurate does tracking need to be?

A rough answer, not a tested one: to keep extra errors under 5% at distance 11, noise rates need to be right to within about 30% (k = 0.066). If the higher strength seen without S7 is real (k = 0.144), that tightens to about 20%. Error shared by all qubits probably matters much less.

## Limits

- **Simulation only,** with one noise model, one physical error level and seven artificial scenarios, six of them used here.
- **One decoder family.** The rule is stronger for correlated matching (k = 0.074 to 0.088 at the new distances) than for standard matching (0.059 to 0.061).
- **The published strength is not supported.** Theory gives k = 0.125, and the overall fit is about half that.
- **The run was interrupted.** It stopped without an error at 40 of 216 runs and was resumed with the same code and seeds. Every planned run is included once.

## Next step

Do not write the paper on this result alone. Small tracking errors are the realistic case, and that is where the rule is unproven. The next test should be locked in advance, use new seeds, leave out S7, count only unshared error, and have enough shots to settle whether k rises with distance.

## Reproduce

Scoring and figure, from the saved runs:

```powershell
.\.venv\Scripts\python.exe experiments\distance_rule_writeup.py
```

Exploratory checks:

```powershell
.\.venv\Scripts\python.exe experiments\distance_rule_explore.py
```

The locked predictions are in `experiments/distance_rule_predictions.json`. The simulations are in `experiments/distance_rule.py`.
