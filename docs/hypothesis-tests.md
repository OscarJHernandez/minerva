# Deriving statistical tests in Minerva

Ask, for example, “Derive Welch's t-test from first principles.” An explicit request for one named test opens its handbook entry in chat. The chat card shows the handbook’s derivation notes alongside the formula and source. The entry identifies the sampling model, the null hypothesis, the construction of the statistic, its reference distribution and a published source. These general results have the handbook verification level `stated`. The finite computation checks the requested example separately.

For an observed sample, use the chat tool `hypothesis_test` or send the same JSON to the authenticated `POST /v1/compute/hypothesis-test` endpoint. For example, four independently sampled pairs with Normal within-pair differences can be tested for zero mean difference with

```json
{
  "test": "paired_t",
  "samples": [[4, 8, 6, 9], [3, 5, 6, 7]],
  "null_value": 0,
  "assumptions_confirmed": true
}
```

Rows in the result show how the data enter the calculation. The response includes the statistic, degrees of freedom where applicable, the tail convention, and the sampling premises. Check `calibration` before using the p-value. `exact` refers to the reference law or enumeration under the stated null, `asymptotic` uses an approximation, and `statistic_only` withholds the tail. A p-value is the probability of an outcome at least as extreme according to the test's ordering, conditional on the null and sampling model. Confirm the premises only when they describe the study.

| Test and handbook suffix | Finite calculation |
|---|---|
| Z-test · `z_test` | One Normal mean. Supply the null mean and known population standard deviation. |
| Student's t-test · `student_t` | One mean, or two independent Normal groups with a common variance. Center the mean contrast, estimate the variance and use its residual degrees of freedom. |
| Welch's t-test · `welch_t` | Independent groups with separate variances. Uses the Welch–Satterthwaite approximation. |
| Paired t-test · `paired_t` | Two aligned rows. Form the differences first and use their sample variance. |
| F-test · `f_test` | Ratio of independent Normal sample variances, tested against a positive null ratio. |
| Chi-squared · `chi_squared` | Categorical goodness of fit to prespecified probabilities, or independence in a count table. Uses an asymptotic upper tail and checks expected counts. |
| ANOVA · `anova` | One-way fixed effects. Partition between-group and within-group sums of squares. |
| ANCOVA · `ancova` | Compare nested full-rank models for a group effect with one covariate and a common slope. |
| Mann–Whitney · `mann_whitney` | Two independent samples, cross-group wins with midrank ties. Equality of distributions supplies the exchangeable-label null. |
| Wilcoxon signed-rank · `wilcoxon` | Paired differences about the null shift. Drop zeros, rank absolute differences and compare signs. |
| Kruskal–Wallis · `kruskal_wallis` | Dispersion of pooled ranks among independent groups, with tie correction. |
| Friedman · `friedman` | One row per complete block. Rank treatments inside each block. |
| Fisher's exact · `fisher_exact` | Fixed-margin two-by-two table. The two-sided tail orders feasible tables by hypergeometric probability. |
| McNemar · `mcnemar` | Matched binary pairs. Condition on the discordant total and use its exact binomial law. |
| Binomial · `binomial` | Independent Bernoulli trials. Supply successes, trials and the null probability. The two-sided tail uses outcome probability ordering. |
| Shapiro–Wilk · `shapiro_wilk` | Test a Normal location-scale family using sorted observations and Normal order-statistic weights. The three-observation law is exact; larger samples use Royston's approximation. |
| Kolmogorov–Smirnov · `kolmogorov_smirnov` | Two-sided, one-sample distance to a fully specified standard Normal or uniform CDF. The result names the finite or approximate calibration. |
| Anderson–Darling · `anderson_darling` | Weighted empirical-CDF discrepancy against a fully specified standard Normal or uniform CDF. The finite one-observation case and the checked range of the limiting calibration are distinguished. |
| Levene · `levene` | Median-centered Brown–Forsythe variant. Compare group means of absolute deviations from the group median. |
| Bartlett · `bartlett` | Compare pooled and group Normal variance likelihoods with Bartlett's correction. |
| Pearson · `pearson` | Zero correlation in independent bivariate Normal pairs. The reference law accounts for estimating the marginal means. |
| Spearman · `spearman` | Correlation of midranks. Pair permutations test independence; a larger example may use the labeled approximation. |
| Likelihood ratio · `likelihood_ratio` | The handbook treats regular nested models. The finite tool compares a fitted binomial proportion with an interior point null using twice the log-likelihood difference. |
| Wald · `wald` | The handbook derives the quadratic form for smooth restrictions. The finite tool standardizes an unrestricted binomial estimate using its fitted variance. |
| Permutation · `permutation` | Enumerate exchangeable two-group label assignments with fixed group sizes and compare the absolute mean difference. |
| Breusch–Pagan · `breusch_pagan` | Original Gaussian variance-score test on supplied OLS residuals with an intercept and prespecified variance predictors. Uses half the explained sum of squares. |
| Ljung–Box · `ljung_box` | Residuals or ordered observations, prespecified maximum lag, and an explicit fitted AR/MA parameter count. Uses a corrected sum of squared autocorrelations. |

To open a full derivation explicitly, use `get_entry` with `test.` followed by the suffix in the table. The finite input accepts at most 128 observations per sample row. Individual tests also impose limits on enumeration, dimensions and numerical tails. A fitted distribution for an empirical-CDF test, a repeated-measures ANOVA, or a nonlinear restriction for a numerical Wald test requires a different calculation from the implemented finite variant.

For the local likelihood expansion behind Wilks’ calibration and the covariance comparison behind Gauss–Markov BLUE, see [the two theorem derivations and their researcher QA](reliability/wilks-gauss-markov.md).

## Multiple testing, power and confidence intervals

`hypothesis_test` has an `action` field (default `test`, the single tests above). The other actions take values only the user chooses: there are no defaults for alpha, the confidence level, the effect size, the target power or the sample size, and a missing one is a question (`invalid_test_input`).

| Action | Input | Result and how it is checked |
|---|---|---|
| `multiple_testing` | `method` (`holm` or `benjamini_hochberg`), `p_values`, `alpha` | Adjusted p-values and the rejected set in exact rational arithmetic (decimals and fractions are read exactly). The adjusted-value formula (running maximum of $(m-k+1)p_{(k)}$ for Holm, running minimum of $mp_{(k)}/k$ for BH) must agree exactly with a separately written step loop (compare with $\alpha/(m-k+1)$ and stop; largest $k$ with $p_{(k)}\le k\alpha/m$). The p-values are the user's and are not checked to be valid; BH needs independence or positive dependence. |
| `power` | `family` (`z`/`t`), `design` (`one_sample`/`two_sample`), `tails`, `effect_size` (standardized), `alpha`, `sample_size` (per group) | Noncentrality $\delta\sqrt n$ (one sample) or $\delta\sqrt{n/2}$ (two samples), degrees of freedom $n-1$ or $2(n-1)$. SciPy (`norm`, `nct`) gives the value; an mpmath route written from the definition must agree to 1e-8 (see below). |
| `sample_size` | the same, with `target_power` instead of `sample_size` | The smallest $n$ whose power reaches the target, found by doubling and bisection, then checked at $n$ (power at least the target) and $n-1$ (below it) by the independent route. A zero effect, an effect in the untested direction of a one-sided test, or a size above the cap is refused. |
| `confidence_interval` | `interval` (`mean_z`, `mean_t`, `wilson`, `clopper_pearson`), `level`, a sample or `successes` and `trials` (`known_sd` for `mean_z`) | Each endpoint is checked by inverting the test: the two-sided p-value of the endpoint (or the Wilson score statistic, or the exact binomial tail for Clopper–Pearson) must equal $1-\text{level}$. |

The independent power route recomputes the noncentrality and degrees of freedom from the raw inputs. For z it integrates the normal density with a critical value found by root finding. For t it integrates the chi-square mixture representation $T=(Z+\lambda)/\sqrt{V/\nu}$ against the chi-square density, with the critical value found from the regularised incomplete beta function. This is used instead of integrating the noncentral t density (a nested integral that is too slow). Results are worded "numerically checked", never proved; power is for the stated effect size and premises (normal observations, known or estimated variance as stated) and is not a statement about the data. Handbook: `test.holm`, `test.benjamini_hochberg`, `test.z_power`.
