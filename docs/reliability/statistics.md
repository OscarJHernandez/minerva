# Evaluation statistics

One module, `packages/knowledge/src/minerva_knowledge/evalstats.py` (standard library only, every function
seeded and deterministic), is shared by the agent benchmark reports (`scripts/eval_models.py --compare`,
`agent/evaluation/report.py`, `matrix.py`) and the tutoring QA metrics (`tutorqa/metrics.py`), and is
available to the retrieval benchmarks. It follows the practice in "Adding Error Bars to Evals"
(arXiv 2411.00640).

| Question | Function | Notes |
| --- | --- | --- |
| Interval for a pass rate of independent trials | `wilson` | tutoring QA (one session per problem) |
| Interval for a pass rate when cases have repeats | `cluster_bootstrap_ci` | cases are resampled, repeats are averaged inside a case; more repeats never narrow it below the spread between cases |
| Did two single runs differ? | `mcnemar` (`sign_test`) | exact binomial on the cases that flipped |
| Did two runs with repeats differ? | `paired_bootstrap` | per-case difference of pass rates on shared cases, 95% percentile interval; "better"/"worse" only when it excludes 0 |
| How many cases do I need? | `min_detectable_difference`, `required_cases` | normal approximation, below |

`--compare` now prints, after the old "Run-to-run noise" line (kept so reports stay comparable with earlier ones):
the pass rate of each side with its interval, the paired change with its interval and verdict, the exact McNemar
result when both sides have one repeat, and the smallest change the suite could detect. A suite is frozen
(`heldout`, `probe`, `heldout2` are not tuned against); these lines read results and change no case.
`matrix.pass_interval(row)` gives a model-matrix row an interval from its repeats; it describes run-to-run noise
only, and the screening rule (`within_noise`) is unchanged.

## Power

Per case, the difference between two runs has variance `2 p (1 - p) / k + s_b^2` (`k` repeats, pass rate `p`,
`s_b` the case-to-case spread of the true effect). The smallest true change detected with 80% power at
alpha = 0.05 is `(1.96 + 0.84) * sd / sqrt(n_cases)`. With the **assumed** `p = 0.8` and `s_b = 0.1`
(replace them with the values of a real pair of runs; the table is a guide, not a measurement), in percentage
points:

| Cases | 1 repeat | 3 repeats | 5 repeats |
| --- | --- | --- | --- |
| 20 | 36.0 | 21.4 | 17.0 |
| 50 | 22.8 | 13.5 | 10.8 |
| 100 | 16.1 | 9.6 | 7.6 |
| 200 | 11.4 | 6.8 | 5.4 |
| 400 | 8.0 | 4.8 | 3.8 |

For the current suites: `cases` has 178 cases, `reliability` 43, `heldout2` 35, `probe` 38 and `heldout` 6. At three
repeats `cases` can detect roughly a 7-point change and `reliability` roughly 14; `heldout` cannot detect
anything smaller than about 40 points, so its comparisons are descriptive. Repeats cannot buy what cases do: the
`s_b` term does not shrink with `k`.

Limits: a normal approximation, pass rates near 0 or 1 make it optimistic, and cases of one family are not
independent (cluster them if you add a family-level analysis). Not done yet: export to Inspect AI or
`pydantic-evals` formats, intervals on the `/benchmarks` page, and wiring into `eval_offline.py`.
