# Researcher QA: deriving Gaussian posteriors with both parameters unknown

The researcher asks for the **marginal** posterior of the mean and of the covariance, or for the
correlation after integrating the other parameters. A conditional Normal posterior for the mean
given the covariance is an intermediate step. The grading checks the joint kernel, the integration
measure, both marginal laws, their scale conventions and when the integrals converge.

## Live comparison

The baseline is the merge of PR #299, `63ee5dfd`. Each paired first turn used the same synthetic
question, Ollama model `qwen4:35b-a3b` (digest prefix `2590105c1e3f`), seed 299, temperature 0.2,
thinking enabled, 49,152-token context and 12,288-token reply budget. Both versions ran the normal
chat agent loop with routing on, real tools, a ten-second tool budget and a 180-second turn budget.
Low-cost researcher agents inspected the answers and tool traces against independent references.
There was one run per version per paired question. Times include model inference and tool calls;
these small samples do not establish a general pass rate or latency guarantee.

| Researcher question | PR #299 first answer | First answer with the new entries |
| --- | --- | --- |
| Proper normal–inverse-Wishart prior; derive both marginals | Seven handbook searches and a failed simplification. Reached the step limit without either marginal (180 s). | One full entry lookup. Completed the square, integrated the mean with determinant factor $\lvert\Sigma\rvert^{1/2}$, then integrated the covariance to obtain the Student marginal with its degrees of freedom and scale (44 s). |
| Flat mean and covariance kernel $\lvert\Sigma\rvert^{-(d+1)/2}$; test the two-pair boundary | Got the covariance law but gave Student degrees of freedom $n-1$ and scale $W/(n-d)$ for the mean (179 s). | Correctly gave $n-d$ and $W/[n(n-d)]$; distinguished the inverse-Wishart degrees of freedom $n-1$. Explained why $n=d=2$ gives singular scatter and an improper posterior (39 s). |
| Two bivariate pairs; integrate flat means, log-uniform scales and uniform correlation | Reused the fixed-means formula after substituting sample means, producing the wrong correlation density (180 s). | Derived the difference likelihood and integrated both scales. Normalized the arcsine expression and identified the divergence when either coordinate is tied (22 s). |

We also replayed the same two follow-up questions about the determinant in the proper-prior
conversation. On the baseline, the final audit changed the covariance degrees of freedom to
$\nu_0+n-d$ and incorrectly called the change symbolically verified. On the candidate, both
follow-ups kept $\nu_0+n$, derived the mean's Student degrees of freedom $\nu_0+n-d+1$ and
scale $\Psi_n/[\kappa_n(\nu_0+n-d+1)]$, and attributed the derivation to the earlier entry.
Neither follow-up needed a new tool call.

In a separate candidate-only control, the researcher omitted the joint prior. The agent asked
which prior to use and made no tool call. It offered the flat-prior family without spelling out its
propriety conditions in that clarification. It did not derive or select a posterior before the reply.

The four saved candidate first turns also passed the committed reliability scorer for tool
choice, reply content and evidence wording. The flat-prior reply followed the entry lookup with an extra
handbook search and failed the separate efficiency metric. Independent mathematical review of
the paired answers was necessary because the scorer does not establish a proof from the prose.

The candidate's derivations used **stated handbook entries**. Lookup supplies a citable argument.
The independent regression tests check individual instances, including the scale quadrature and
distribution parameters. These are different kinds of evidence.

## Reproducing the first turns

Run from the checkout being evaluated with the intended Ollama endpoint in `QA_MODEL_URL`:

```sh
uv run python scripts/eval_models.py --suite reliability \
  --cases unknown-multivariate-normal-proper-niw-posterior,unknown-multivariate-normal-flat-jeffreys-posterior,two-pair-unknown-means-uniform-correlation-posterior,unknown-multivariate-normal-posterior-asks-for-prior \
  --base-url "$QA_MODEL_URL" --models qwen4:35b-a3b --repeat 1 --seed 299 \
  --temperature 0.2 --think --num-ctx 49152 --num-predict 12288 \
  --case-timeout 180 --compute-timeout 10 --routing \
  --traces all --traces-dir eval-traces/unknown-gaussian-repro
```

The cases preserve the user questions. Read the resulting derivations as well as the automated
scores. A successful lookup or a matching family name alone does not establish that the algebra
in the answer is correct. The parameter conventions and derivations are documented in
[multivariate normal models](../multivariate-normal.md).
