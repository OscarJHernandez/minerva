# Random variable transforms

Tool `random_variable_transform` (engine `minerva_engine.stats.transform`, endpoint
`POST /v1/compute/random-variable-transform`, group `statistics`).

## Actions

- `change_of_variables`: Y = g(X) for one continuous variable, or two outputs of two variables (rectangular support, inverse given by the user or found uniquely by SymPy).
- `sum_independent` and `difference`: density of X + W or X - W for independent X, W.
- `order_statistic`: the k-th smallest of n iid draws (n at most 50).

Densities (numeric constants, text syntax), supports, the transform, `n` and `k` are the user's. Independence (`independent`) and iid (`iid`) have no default: without the user's statement the call is refused, and a result that used one lists it as a premise.

## Verification

SymPy only proposes the density (inverse branches, Jacobian `|dx/dy|`, convolution pieces, binomial form of the order statistic). A result is shown only if quadrature in floating point, sharing no code with the derivation, agrees:

1. the input density is non-negative and integrates to 1 on its support (else refused);
2. the candidate density integrates to 1;
3. for 1D maps, the distribution function P(Y <= y) obtained by integrating f_X over {g(x) <= y} (found by sign changes and bisection) equals the integral of the candidate density at several y;
4. sums compare with an iterated double integral over the half plane; order statistics compare with the binomial-sum distribution function;
5. 2D maps: total mass by iterated sections and E[phi(U, V)] for bounded test functions against a direct double integral of phi(g(x, y)) f.

Tolerance is 5e-8 (1D, sums, order statistics) and 5e-7 (2D). Results are worded "numerically checked", never proved, and carry no symbolic evidence.

## Refused

Free parameters, unnormalised or negative densities, discrete or mixed laws, undecidable branch structure (`solveset` not finite), piecewise forms (`Max`, `Min`, `floor`, `sign`), inverses that land in the support but do not invert g (for example the square-root form of `(xw, x/w)`), more than two variables, `product` and `ratio` of two variables (not implemented).

## Wrong twins

`tests/test_random_variable_transform.py` feeds the verifiers a missing |g'|, a 1e-6 factor, a wrong support, a dropped branch, a shifted or scaled convolution piece, sum for difference, k and n-k swapped, and a wrong 2D region; each must be rejected. The 1e-6 twin is caught in 1D; the 2D twin uses 2e-6 because of the looser 2D tolerance.
