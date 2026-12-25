## What this means

**Adapting to changing noise works. The four METIS abilities add almost nothing to it.**

- **The formal pass is narrow.** Under bursts at distance 5, METIS makes 5% to 6% fewer logical errors than the best static decoder, but only 0.3% to 0.4% fewer than a sliding window. That is statistically clear and practically negligible.
- **A plain filter does as well.** With all four abilities removed, the error rate in that same case changes by under 0.2%. Across every scenario the change is under 0.5%, in either direction.
- **Forecasting, safe fallback and joint inference show no benefit** that survives correction for multiple comparisons.
- **Uncertainty helps slightly under bursts** (0.2% to 0.5%). This probably comes from how it controls the fallback, not from better decoding: the plain filter also ignores uncertainty but always adapts, and it loses almost nothing.
- **METIS is not always better than the sliding window.** It is measurably worse, by 0.2% to 0.5%, in 5 of 28 cases: three under uniform drift, plus the hotspot and abrupt shifts at distance 3 (correlated matching).
- **Fast oscillation (S7) is the exception.** METIS beats the sliding window there by 3% to 9%. S7 was set aside in advance as a stress test, so it cannot support the main claim. Neither method was tuned on it, and the plain filter gains about as much. For distance 3 with correlated matching, METIS is still worse than the time-averaged static decoder.

**Why the gain is so small:** METIS estimates noise rates more accurately than the sliding window in every scenario, but matching decoders barely respond to the difference. In S3 to S5 both methods are already within about 1.2% of a decoder that knows the true rates. In bursts, METIS is 1% to 2% short of that limit, and some of that gap is unavoidable because no method can see a burst before it starts.

**For the paper:** these results do not support a claim that combining the four abilities improves decoding. They do support a narrower one: in these simulations, simple adaptation captures most of the available gain. That still needs a proper literature review.

## Limitations

- Simulation only, distances 3 and 5, with noise fixed within each epoch of 1000 shots. That is plenty of data per epoch. Results could differ with far fewer shots per epoch, larger codes or faster noise.
- The static decoder starts from perfectly known rates, which real calibration cannot provide.
- The noise scenarios are invented, not fitted to hardware. There is no leakage, crosstalk or telemetry.
- The filter's 90% intervals cover the truth only 81% to 84% of the time for independent drift (S3), below the 85% target, and over 99% when noise is stationary. The check passed only when pooled over scenarios.
- The fallback's consistency check was tuned to its loosest setting, so the fallback was barely exercised, even in S7.
- Memory-Z was checked on validation data only, with 4 trajectories per case. METIS again matched the static decoder in S1. Oddly, at distance 3 with correlated matching the sliding window beat both of them there by about 3%, which is unexplained and may reflect the small sample or a quirk of the decoder. In S6 it made about 5% to 6% fewer errors than the time-averaged static decoder and was indistinguishable from the sliding window (correlated matching).
- Code and settings were fingerprinted before the test and matched afterwards (`results/frozen_code.sha256`). Only the report layout in `metis/report.py` changed after that.
