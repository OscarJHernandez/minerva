# The multivariate Normal distribution (two to four components)

Operation `multivariate_normal` (engine `stats/mvn.py`, models `stats/mvn_models.py`, endpoint
`POST /v1/compute/mvn`, chat tool `multivariate_normal` in the `statistics` group; issue #229).

A model is a mean vector and a covariance matrix of **two to four** components, in plain-text syntax, plus the names of
the components. One action is asked of it:

| Action | Result | Formula |
| --- | --- | --- |
| `density` | the joint density | `exp(-(d^T Sigma^{-1} d)/2) / (2 pi sqrt(det Sigma))`, the inverse by its adjugate |
| `moments` | mean, covariance and the correlation | `rho = Sigma_12 / sqrt(Sigma_11 Sigma_22)` |
| `marginal` | the distribution of the component kept | `N(mu_i, Sigma_ii)` |
| `conditional` | the distribution of one component given the other's value | mean `mu_i + Sigma_ij/Sigma_jj (v - mu_j)`, variance the Schur complement `Sigma_ii - Sigma_ij^2/Sigma_jj` |
| `affine` | the distribution of `A X + b` (A of one or two rows) | `A mu + b`, `A Sigma A^T` |

Nothing has a default: the mean, the covariance, the component names, the component kept, the value
conditioned on and the map all come from the user. Independence of the components is never assumed: a zero
off-diagonal entry is the user's statement.

## Before anything is computed

* The covariance must be 2 x 2 and **exactly** symmetric. A matrix whose (1, 2) and (2, 1) entries differ is
  `not_symmetric`; Minerva never symmetrises it.
* Positive definiteness is decided by the leading principal minors (`Sigma_11 > 0`, `det Sigma > 0`):
  * provably false (a numeric matrix, or a sign the declared assumptions decide) is `not_positive_definite`;
  * a determinant that is identically zero is `singular_covariance` (`unsupported`): no pseudoinverse and no
    degenerate density are ever produced;
  * undecided (symbolic entries the assumptions do not decide) is an unestablished condition. The result is
    then **conditional**, "holds given $\det\Sigma > 0$", never silently true.
* Symbols are complex unless declared: a model with an undeclared symbol holds given that the entries are real.
* An affine map must have full row rank: a singular 2 x 2 `A` or a zero row is `map_singular` (`unsupported`);
  an undecided rank is a premise.

## How a result is checked

Every result is exact algebra, and it is shown only if an independent numerical leg agrees at sampled admissible
values of the symbols (one point for a fully numeric model, at least three otherwise):

* the printed result is **read back** by the text parser, so the check is of what is shown;
* the reference is a joint density built in floating point from the numeric mean and covariance with NumPy's
  inverse and determinant (no SymPy algebra), integrated by SciPy (`dblquad`, `quad`) over a box of 12 standard
  deviations, with the integrator's error estimate;
* `density`: the printed density integrates to 1 and has the given means and covariances;
  `moments`: the reference density's moments and correlation equal the printed ones;
  `marginal`: the printed marginal equals the joint integrated over the other component at three values;
  `conditional`: the printed conditional equals the joint divided by its integral over the free component;
  `affine`: the mean and covariance of `A X + b` under the reference density equal the printed ones;
* agreement means a relative difference below 1e-9 **and** an error estimate ten times smaller. A quadrature
  that cannot reach that (a correlation of 0.999 does not) counts as no agreement: the result is withheld
  (`not_verified`).

The tests inject wrong twins into the algebra: a density without the off-diagonal term, without its determinant
factor or off by one part in a million, a conditional variance of `Sigma_11` instead of the Schur complement, a
conditional mean off by one part in a million, a marginal with the other variance, and `A Sigma A` instead of
`A Sigma A^T`. Each must give `not_verified` (`packages/engine/tests/test_mvn.py`). The reference problems
(`minerva_engine/reference/mvn.py`) are worked by hand from Anderson, *An Introduction to Multivariate
Statistical Analysis*, Theorems 2.4.3, 2.4.4 and 2.5.1.

Results are worded "numerically checked", never "proved".

## Three and four components

The quadrature check does not scale (see below), so a model of three or four components (`stats/mvn_nd.py`) is
checked by a different route that shares no code with the exact algebra and takes about a second. The algebra is
the same (precision matrix by the adjugate, the Schur complement, `A Sigma A^T`, rank of `A` by `det A` or
`det A A^T`) and so are the refusals (`not_symmetric`, `not_positive_definite` and `singular_covariance` by the
leading principal minors, `map_singular`, premises for undecided signs). Symbolic entries are sampled at
admissible values as for two components. The printed result is read back, then:

* `density`: its value at the mean equals `(2 pi)^(-d/2) det(Sigma)^(-1/2)` (NumPy's log-determinant), and it
  equals `scipy.stats.multivariate_normal.pdf` of the numeric mean and covariance at six sample points
  `mu + L z`;
* `marginal` (`keep` names one or several components, comma-separated) and `conditional` (`given` fixes one to
  `d - 1` components): the joint density factorises, `f(x) = f_a(x_a) f_{b|a}(x_b | x_a)`, with the printed result
  as one factor and the other built numerically (NumPy solve), against SciPy's joint density;
* `affine` (`A` of one to `d` rows): the printed mean and covariance equal NumPy's `A mu + b` and
  `A Sigma A^T`, and the characteristic function `exp(i s.m - s^T C s / 2)` of the printed result equals
  `exp(i s.b)` times the original's at `A^T s`, at sample frequency vectors;
* `moments`: the printed correlation matrix equals `D^(-1/2) Sigma D^(-1/2)` from NumPy.

Agreement is a relative difference below 1e-9. Two components keep the quadrature check unchanged. The pair
likelihood (`iid_likelihood`) stays two-component only (`dimension_unsupported` above). Wrong twins for three
components (a precision matrix without its off-diagonals, a 1e-6 error, a conditional covariance without the
Schur complement, a conditional mean that forgets to centre, `A Sigma A` for `A Sigma A^T`, a correlation that is
the covariance) are in `test_mvn.py`; each gives `not_verified`.

## Why the two-component check is a quadrature, and why not above four

The independent leg for two components is a nested quadrature. Measured with mpmath (with its error estimate),
one integral took about 1 s in two dimensions and 144 to 600 s in three, far over the time a chat tool has.
SciPy's `dblquad` takes about 40 ms per integral in two dimensions. A model of one component is the Normal family
of `statistical_model`; five or more components are `dimension_unsupported`.
`statistical_model(family="multivariate_normal")` refuses and names this operation.

## Correlation inference from two pairs

For two independent pairs, conditional on the specified means, the handbook records the
likelihood integrated over both positive scales with separate measures dσ_x/σ_x and dσ_y/σ_y
in `prob.bivariate_normal_two_pair_scale_integral`. Its constant depends on the convention for
these improper priors. Supply a prior for the correlation to continue to a posterior.

For an independent uniform correlation prior on (−1, 1), `prob.two_pair_correlation_posterior`
gives the normalized density, including the zero and perfectly aligned cross-scatter limits.
Both entries require positive scatter in each coordinate. Use deviations from the specified
means when forming the paired cross-products. The entries are stated handbook formulas.
Regression tests compare the scale integral with direct density quadrature and check posterior mass.

## Not covered

Estimation from data, conjugate priors, singular (degenerate) distributions, more than two components, and a
workbench form.

For a likelihood written as a finite product of scalar exponentials, use
`sums(action="expand")`. For example, a factor independent of the observation
index becomes its power with exponent equal to the inclusive number of pairs.
The exponential contains the sum of the original exponents over those same bounds.

## Deriving posteriors when both parameters are unknown

For iid multivariate normal data, specify a joint prior on the mean vector and covariance before
requesting their marginal posteriors. For example, ask “Under a normal–inverse-Wishart prior,
derive both marginal posteriors from the sampling density and show where each determinant power
comes from.” The handbook gives the derivation under that prior and under a flat mean prior times
the covariance measure proportional to |Σ|^{−(d+1)/2}. The latter requires a full-rank centered
scatter matrix and more observations than dimensions. With two observations in two dimensions,
the centered scatter has rank at most one.

For the proper prior, write $\Sigma\sim IW_d(\Psi_0,\nu_0)$ and
$\mu\mid\Sigma\sim N_d(m_0,\Sigma/\kappa_0)$. Here the inverse-Wishart density has determinant
power $-(\nu+d+1)/2$. With $W=\sum_i(x_i-\bar x)(x_i-\bar x)^T$, completing the square gives

$$
\kappa_n=\kappa_0+n,\quad \nu_n=\nu_0+n,\quad
m_n=(\kappa_0m_0+n\bar x)/\kappa_n,\quad
\Psi_n=\Psi_0+W+\frac{\kappa_0n}{\kappa_n}(\bar x-m_0)(\bar x-m_0)^T.
$$

Integrating the joint Gaussian kernel over $\mu$ supplies a factor proportional to
$|\Sigma|^{1/2}$ and gives $\Sigma\mid D\sim IW_d(\Psi_n,\nu_n)$.
Integrating over $\Sigma$ instead gives a multivariate Student distribution for $\mu\mid D$
with $h=\nu_n-d+1$ degrees of freedom, location $m_n$, and **scale** $\Psi_n/(\kappa_n h)$.
The full calculation is in `prob.normal_inverse_wishart_joint_posterior`.

Under the flat-mean determinant-power prior, there is no conditional Normal prior factor
$|\Sigma|^{-1/2}$. The same mean integration leaves determinant power $-(n+d)/2$.
Thus $\Sigma\mid D\sim IW_d(W,n-1)$, while $\mu\mid D$ has a multivariate Student
distribution with $n-d$ degrees of freedom, location $\bar x$, and scale $W/[n(n-d)]$.
See `prob.flat_mean_jeffreys_covariance_joint_posterior` for both integrations and the
propriety conditions. These degrees of freedom use the stated prior on both unknown parameters.

For exactly two bivariate pairs there is also a result for a different prior. With flat unknown
means, separate log-uniform scales and independent uniform correlation, integrate the means first.
The data enter through the difference of the two pairs, whose covariance is 2Σ. If neither
coordinate is tied and s is the sign of the product of the two differences, the posterior density
on (−1,1) is 1/2 + arcsin(sρ)/π. See `prob.two_pair_unknown_means_correlation` for the
scale integral, normalizer and tie case. These are stated derivations; their regression tests
check finite instances against independent calculations.
