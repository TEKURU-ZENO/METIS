# When is noise-adaptive decoding worth it?

Literature review and proposed paper question, 25 December 2026.

**Update, same day:** the experiment proposed below has been run. The rule held overall at distances 7, 9 and 11, but not reliably for small tracking errors, and two of four locked rules failed. See [the distance test](distance-rule.md). The text below is unchanged from before that test.

## Verdict

**"Simple adaptation captures most of the gain" should not be the main claim.** I found no paper that states it for drifting noise, but it is a weak claim for three reasons:

- **Parts of it are known.** Simple estimators have already been shown to come close to a decoder that knows the true noise.
- **It may only hold for small codes.** Published theory and simulation say the value of knowing the noise grows with code distance. We tested only distances 3 and 5.
- **It is only partly true in our own data.** At distance 5 the sliding window captured 79% (76% to 82%) of the available gain in S3 to S6. Under fast oscillation (S7) it did worse than a static decoder using time-averaged rates.

**A better question is available: how accurate does noise tracking have to be, and when can a real tracker reach that accuracy?** A November 2026 paper gives a rule for the first half, tested only with artificial errors. It leaves drifting noise to future work. Our existing data already follow the shape of that rule, at about half its predicted strength.

## What is already published

### Knowing the noise matters more as codes grow

| Paper | Finding |
| --- | --- |
| [Hockings et al. 2025](https://arxiv.org/abs/2502.21044) | Fixed, uneven circuit noise with correlated matching. At distance 25, a decoder using average rates made 1.31 times the errors of one using true rates. The projected factor at distance 63 is about 1.9. The authors warn that gains may be hard to see in small codes |
| [Aitchison et al. 2026](https://arxiv.org/abs/2611.26506) | The cost of wrong rates grows exponentially with distance. An estimate helps only if its error is smaller than the real spread in the rates |
| [Wang et al. 2024 (DGR)](https://arxiv.org/abs/2311.16214) | With rates wrong by up to 10 times, errors rose 3.6 times on average. The gain from correcting them grows with distance |

This is the strongest evidence against reading our small gains as a general result.

### Simple estimators can get close to the true noise

| Paper | Finding | Limit |
| --- | --- | --- |
| [Wang et al. 2024 (DGR)](https://arxiv.org/abs/2311.16214) | Counting recent matches fully recovers performance in one noise model, and comes within 1.1 times in the hardest circuit-level case | Fixed mismatch, not real drift; distance up to 9 |
| [Bhardwaj et al. 2026](https://arxiv.org/abs/2511.09491) | A window-based estimate lands within about 0.01% to 0.1% of the true-noise error rate | That figure is for a distance 3 repetition code with one smooth sine-wave drift |
| [Spitz et al. 2018](https://arxiv.org/abs/1712.02360) | The gap to the true-noise decoder shrinks steadily with more data. Tracking works only if noise changes slowly enough | Repetition code |
| [Hockings et al. 2025](https://arxiv.org/abs/2502.21044) | Estimates from a million shots recover about 97% of the available improvement (my arithmetic) | Dedicated calibration runs, fixed noise |

### Real hardware shows modest gains and mostly slow drift

- **Better rates help by a few percent to about 10%.** [Sivak et al.](https://arxiv.org/abs/2406.02700) report 10.6% fewer errors than an uninformed decoder at distance 5, but only 3.3% fewer than a simple correlation-based estimate. [Takou et al.](https://arxiv.org/abs/2606.11496) find syndrome-based estimates about as good as heavily optimised ones on Google's Willow data.
- **Drift was often harmless.** [Google's Willow team](https://arxiv.org/abs/2408.13687) saw little difference in logical error just before and after recalibration, over 15 hours.
- **Some noise is fast.** [ReloQate](https://arxiv.org/abs/2603.00837) models volatile changes over seconds, based on hardware data.

### One paper asks nearly the same question, but its evidence is weak

[Ashuraliyev 2026](https://doi.org/10.21203/rs.3.rs-8475008/v1), a preprint, reports that adapting hurts by 14.3% on quiet hardware and helps by 8.3% on noisy hardware.

- **It tests something else.** It picks better qubits using short probe runs. It does not retune the decoder.
- **The effect may be a statistical artefact.** Runs were sorted by the same baseline measurement used to calculate the benefit. The adapted error rate was nearly equal in both groups (0.109 and 0.111), which is what regression to the mean would produce.

It should be cited, but it does not settle the question.

## What our data add

Aitchison et al. imply a simple rule for matching decoders:

> extra logical errors ≈ exp(k × distance × mean squared error in the log noise rate) − 1, with k = 1/8

The exponential form is my rearrangement of their Eq. 82. I checked it against the saved v0.1 test results, with no new simulations.

![Extra logical errors against tracking error](../experiments/error_rule_check.png)

- **The shape holds.** Distances 3 and 5 fall close to one line (correlation 0.99). Most of that comes from S7, which has by far the largest errors; without it the correlation is 0.79.
- **The strength is about half.** Our k is 0.065 (0.063 to 0.067), or 0.055 (0.049 to 0.063) without S7. The theory assumes small error rates and larger codes, so some gap is expected.
- **Errors shared by all qubits seem harmless.** Under uniform drift (S2), tracking errors cost nothing measurable. That makes sense, because matching depends mainly on how qubits compare with each other. It could also explain part of the lower k, but I have not tested that.

**What this predicts for METIS at larger distances.** These are extrapolations from distance 5, using k from 0.065 to 0.125:

| Scenario | Gain over sliding window, d=11 | d=25 |
| --- | --- | --- |
| S3 independent drift | 0.8% to 1.5% | 1.8% to 3.4% |
| S4 hotspot | 0.2% to 0.5% | 0.5% to 1.1% |
| S5 abrupt shift | 0.4% to 0.8% | 0.9% to 1.7% |
| S6 bursts | 1.1% to 2.2% | 2.6% to 4.9% |
| S7 fast oscillation | 18% to 32% | 36% to 58% |

So larger codes probably would not rescue the original METIS claim for ordinary drift. The gain would stay under 5% even at distance 25. Fast noise is the exception, but there METIS beat a static decoder using time-averaged rates by only 2% to 3% at distance 5, and lost to it by 1.4% in one distance 3 case.

## Proposed paper

**Question:** How accurately must drifting noise be tracked before adapting the decoder pays off, and when can syndrome data provide that accuracy?

**Working title:** *When is noise-adaptive decoding worth it? A tracking-accuracy rule for surface codes under drift*

**Claims to test:**

1. The published rule still predicts logical errors when the mistakes come from real trackers following drifting noise, including with correlated matching.
2. Only errors that differ between qubits matter; errors shared by all qubits are nearly free.
3. Drift speed, shots per update and code distance together predict when adapting beats a static decoder, and when a better tracker beats a sliding window.

**What appears to be new:** Aitchison et al. used artificial random errors, no drift, and standard matching only. They list drifting noise and correlated error mechanisms as future work. I found no paper that tests such a rule with real trackers.

**Main risks:**

- **Being overtaken.** The closest paper is a month old and names drift as a next step.
- **The rule may fail.** k varied between scenarios at distance 5, from about zero to 0.17. If it cannot be predicted, the rule is only descriptive.
- **It is an incremental result.** It would be a useful, practical paper, not a new decoder.

**Smallest useful next experiment:** test the rule at distances 7, 9 and 11 on new seeds, with the predictions written down first. It needs no new METIS features. Stop if the measured cost is more than twice, or less than half, what the distance 3 and 5 fit predicts.

## Limits of this review

- It covers the main lines of work, not every paper. I may have missed something, especially from the last few weeks.
- I read Hockings and DGR in full, and the main text of Aitchison except its simulation appendices. Others were read partly, or through a page-reading tool's summaries. Check any number against the paper before citing it.
- Several sources are preprints.
- The rule check was done after seeing the test results, so it is exploratory. It suggests a hypothesis and does not confirm one. 
- **Correction:** for METIS, v0.1 recorded the error of its best-guess rates, but decoded with slightly raised, uncertainty-adjusted rates. The METIS points in the check are therefore approximate. The sliding window points are exact. The follow-up in `experiments/distance_rule.py` measures the rates each decoder actually used.

## Reproduce the check

```powershell
.\.venv\Scripts\python.exe experiments\error_rule_check.py
```
