# Low-data check: is there room for better noise tracking?

**No, by the rule set before the run.** With 50 or 100 shots per epoch, no case in S3 to S6 reaches 5% possible gain. The largest is 4.4%. Fast oscillation (S7) has 7% to 12%, but it was not one of the scenarios that counted, and the current METIS filter does worse there than the time-averaged static decoder.

This is an exploratory check on new seeds, separate from the locked v0.1 test. The `metis` package was not changed.

- **Possible gain** is how many fewer logical errors a decoder makes when it knows the true rates, compared with the better of the sliding window and the time-averaged static decoder. It is a ceiling, not something a real method would reach.
- **Last two columns** are what the existing filter achieves at 50 shots, without its fallback. Negative means METIS is worse.
- Brackets are 95% intervals over 12 trajectories.

| Case | Possible gain, 50 shots | 100 shots | 1000 shots | METIS vs sliding, 50 shots | Three-ability effect, 50 shots |
| --- | --- | --- | --- | --- | --- |
| S3 independent per-qubit drift, d=3, matching | 4.4% (2.2 to 6.5) | 4.4% (2.2 to 6.5) | 1.5% (0.8 to 2.4) | 1.0% (0.1 to 2.0) | 0.4% (-0.5 to 1.3) |
| S3 independent per-qubit drift, d=3, correlated | 2.9% (1.2 to 4.5) | 2.9% (1.2 to 4.5) | 1.3% (0.3 to 2.4) | -0.4% (-2.9 to 1.4) | 1.6% (0.4 to 3.0) |
| S3 independent per-qubit drift, d=5, matching | 4.0% (2.5 to 5.3) | 3.4% (1.9 to 4.8) | 1.6% (0.7 to 2.4) | 1.3% (-0.0 to 2.2) | 0.4% (-0.6 to 1.3) |
| S3 independent per-qubit drift, d=5, correlated | 3.2% (1.4 to 5.1) | 3.2% (1.4 to 5.1) | 2.1% (0.6 to 3.4) | 1.2% (-1.1 to 3.0) | 0.6% (-0.3 to 1.4) |
| S4 moving hotspot, d=3, matching | 1.1% (0.5 to 1.6) | 0.6% (-0.1 to 1.2) | 0.2% (0.0 to 0.4) | -0.5% (-1.1 to 0.0) | 0.4% (0.0 to 0.9) |
| S4 moving hotspot, d=3, correlated | 1.2% (0.5 to 1.7) | 1.0% (0.4 to 1.7) | 0.9% (0.3 to 1.4) | -1.1% (-2.3 to -0.1) | 1.0% (0.5 to 1.5) |
| S4 moving hotspot, d=5, matching | 1.3% (0.6 to 1.9) | 0.5% (-0.1 to 1.1) | 0.0% (-0.6 to 0.5) | 0.8% (0.2 to 1.4) | 0.3% (-0.2 to 0.7) |
| S4 moving hotspot, d=5, correlated | 1.2% (0.1 to 2.2) | 0.5% (-0.5 to 1.4) | -0.1% (-0.7 to 0.6) | 0.9% (0.0 to 1.7) | 0.3% (-0.1 to 0.7) |
| S5 abrupt shift, d=3, matching | 0.9% (-0.3 to 2.0) | 0.6% (-0.2 to 1.5) | -0.3% (-0.7 to 0.2) | -0.7% (-2.6 to 0.8) | 1.6% (0.7 to 2.4) |
| S5 abrupt shift, d=3, correlated | 0.2% (-1.2 to 1.8) | -0.1% (-1.6 to 1.4) | -0.1% (-0.8 to 0.6) | -3.2% (-6.4 to -0.4) | 2.8% (1.6 to 3.9) |
| S5 abrupt shift, d=5, matching | 1.3% (0.3 to 2.2) | 1.0% (0.2 to 1.8) | 0.4% (0.2 to 0.7) | -1.2% (-2.4 to -0.3) | 1.0% (0.4 to 1.5) |
| S5 abrupt shift, d=5, correlated | 1.3% (-0.3 to 3.0) | 0.3% (-1.3 to 1.8) | 0.4% (-0.5 to 1.4) | -1.3% (-2.8 to 0.3) | 1.8% (0.8 to 2.6) |
| S6 bursts, d=3, matching | 2.7% (1.7 to 3.8) | 1.9% (1.1 to 2.7) | 1.2% (0.6 to 1.7) | -0.1% (-0.9 to 0.8) | 1.2% (0.6 to 1.8) |
| S6 bursts, d=3, correlated | 2.3% (1.5 to 3.3) | 1.4% (0.6 to 2.3) | 1.4% (0.8 to 2.1) | -2.4% (-3.7 to -1.2) | 1.9% (1.3 to 2.6) |
| S6 bursts, d=5, matching | 3.4% (2.5 to 4.3) | 2.3% (1.7 to 3.0) | 1.5% (0.9 to 2.1) | 0.6% (-0.6 to 1.6) | 0.5% (-0.0 to 1.2) |
| S6 bursts, d=5, correlated | 2.9% (1.6 to 4.2) | 1.6% (0.5 to 2.8) | 1.8% (0.9 to 2.9) | -0.3% (-1.4 to 0.6) | 1.8% (0.9 to 2.9) |
| S7 fast oscillation, d=3, matching | 7.3% (5.2 to 9.9) | 7.3% (5.2 to 9.9) | 7.3% (5.2 to 9.9) | -6.0% (-12.3 to 0.5) | 2.7% (1.1 to 4.0) |
| S7 fast oscillation, d=3, correlated | 8.4% (7.0 to 9.4) | 8.4% (7.0 to 9.4) | 8.4% (7.0 to 9.4) | -13.0% (-21.1 to -5.5) | 4.6% (2.7 to 6.3) |
| S7 fast oscillation, d=5, matching | 11.7% (10.3 to 13.1) | 11.7% (10.3 to 13.1) | 11.7% (10.3 to 13.1) | -1.8% (-3.3 to -0.1) | 2.1% (1.3 to 2.8) |
| S7 fast oscillation, d=5, correlated | 12.0% (10.6 to 13.5) | 12.0% (10.6 to 13.5) | 12.0% (10.6 to 13.5) | -4.5% (-7.6 to -1.1) | 4.7% (3.9 to 5.5) |

"Three-ability effect" compares METIS with the plain filter. The fallback is off in both, so it covers forecasting, uncertainty and joint inference only.

## Limits

- Some intervals for S3 reach above 5%, so a possible gain slightly over the cut-off there cannot be ruled out.
- The sliding window was retuned for each data level (50 shots: 8 epochs; 100 shots: 5). The METIS filter kept its v0.1 settings, so retuning might improve it. Retuning cannot be expected to lift the ceiling.
- Matching decoders at distances 3 and 5 only. Larger codes, or decoders that respond more strongly to noise rates, were not tested.

Reproduce with `.\.venv\Scripts\python.exe experiments/low_data_headroom.py` (about 15 minutes; root seed 20261225).
