# Deriving Wilks’ theorem and Gauss–Markov in chat

Both handbook cards have verification level `stated`. They give a source, assumptions and the derivation. A successful `get_entry` call tells the researcher where a result came from. The finite regression tests below check specific steps in the derivations.

## Wilks’ theorem

Let $I$ be the Fisher information **per observation** at the true parameter and $\Delta_n=n^{-1/2}\nabla\ell_n(\theta_0)$ the normalized total score. Under regularity at an interior null point, $\Delta_n\Rightarrow N(0,I)$. For the local parameter $\theta=\theta_0+h/\sqrt n$, the log-likelihood increment is $h^\top\Delta_n-\tfrac12 h^\top I h+o_p(1)$. Two factors of $1/\sqrt n$ in the quadratic term cancel the order $n$ of the total information.

Set $u=I^{1/2}h$, $z=I^{-1/2}\Delta_n$ and let $G$ be the null constraint Jacobian of rank $q$. Completing the square gives $(\lVert z\rVert^2-\lVert u-z\rVert^2)/2$. The full model attains its maximum at $u=z$. The null tangent space in these coordinates is $T=\ker(G I^{-1/2})$. The difference of twice the maxima is therefore

$$
-2\log\Lambda_n=\min_{u\in T}\lVert z-u\rVert^2+o_p(1)
=\lVert P_{T^\perp}z\rVert^2+o_p(1).
$$

Since $z\Rightarrow N(0,I_p)$ and $T^\perp$ has dimension $q$, the squared projection converges to $\chi^2_q$. The local expansion and approximation of the constrained fit require regularity; a boundary or singular information can change the limiting law. The handbook card is `test.likelihood_ratio`. [Wilks (1938)](https://doi.org/10.1214/aoms/1177732360)

## Gauss–Markov

Fix an $n\times p$ design $X$ of full column rank. In $Y=X\beta+\varepsilon$, assume $E(\varepsilon\mid X)=0$ and $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2 I_n$ with $\sigma^2>0$. Put $B=(X^\top X)^{-1}X^\top$. Every competing linear estimator has the form $AY$ for a $p\times n$ matrix $A$. Its conditional mean is $AX\beta$, so unbiasedness for every $\beta$ requires $AX=I_p$. Since $BX=I_p$, the matrix $C=A-B$ satisfies $CX=0$. In particular, $CY=C(X\beta+\varepsilon)=C\varepsilon$.

Both cross terms vanish because $BC^\top=(X^\top X)^{-1}(CX)^\top=0$ and the error covariance is spherical. It follows that

$$
\operatorname{Cov}(AY\mid X)-\operatorname{Cov}(BY\mid X)=\sigma^2 CC^\top\succeq 0.
$$

For any contrast $v$, the variance difference is $\sigma^2\lVert C^\top v\rVert^2$. This gives the covariance ordering over all linear unbiased estimators using only the two stated error moments. The handbook card is `prob.gauss_markov_blue`. [Freedman (2004)](https://www.stat.berkeley.edu/users/freedman/GaussMar.pdf)

## Researcher QA

The baseline is the merge of PR #299 (`63ee5dfd`). Each researcher asked the same initial question on each build and then asked an audit question in the same conversation. Two low-cost QA agents reviewed the tool calls and the actual equations against a rubric fixed before the candidate runs. The rubric checks the derivation, assumptions, conclusion and description of tool evidence separately. The prompts and audit questions are preserved in the [reliability cases](../../services/api/src/minerva_api/agent/evaluation/cases_reliability.yaml).

The live model was `qwen4:35b-a3b` (digest prefix `2590105c1e3f`), with seed 299, temperature 0.2, thinking enabled, a 49,152-token context and a 12,288-token reply budget. Routing was enabled with six steps, a 180-second turn limit and a 10-second compute timeout. The cases have one paired observation per turn and build. Times include tool execution and model inference.

| Researcher request | #299 baseline | Candidate |
| --- | --- | --- |
| Derive Wilks’ theorem | Retrieved the entry, then used $nI$ in the local quadratic and minimized the norm of the tangent vector itself (101 s). | Two searches and one entry lookup. Gave the correct local scale, constrained distance and rank-$q$ limit (61 s). |
| Audit the two Wilks equations | Endorsed both errors after a search and three unsuccessful simplifications (174 s). | Reopened the previous entry in one routed lookup. Derived both equations consistently and identified the asymptotic assumptions (162 s). |
| Prove OLS is BLUE | Six searches, step limit, no proof. The fallback described four lookups as verified calculations (180 s). | One routed lookup. Cited Freedman, showed $C$ annihilates $X$, derived the covariance gap and gave its sign for every contrast (24 s). |
| Audit the Gauss–Markov comparison | Two searches. Recovered most of the proof but substituted $X\varepsilon$ for $X\beta$ (160 s). | One routed lookup. Defined the dimensions, located both moment assumptions, derived the covariance gap and identified the stated source as the only evidence (50 s). |

The first Gauss–Markov candidate located the entry but tried to use symbolic dimensions in a finite matrix tool. It stopped without delivering the proof. A preliminary Wilks audit returned the correct equations after three failed scalar simplifications. The final retrieval changes address both observed failures. The Wilks audit was replayed on the saved, correct candidate first turn. An intermediate Gauss–Markov answer gave the correct equations but said the vector $C\varepsilon$ annihilates $X$. The revised notes distinguish the matrix from the vector; the final answer made that distinction and cited the source. Its aside about iterative estimators is too broad: linearity in $Y$ determines eligibility, regardless of how the estimate is computed. The audit’s contrast should read $v^\top AY$ for $v\in\mathbb R^p$; its prose instead calls this a “vᵀY-estimator”. The displayed variance argument uses the correct $p\times p$ covariance gap. Its final covariance ordering suppresses conditioning on the fixed design.

The final automated cases also reject all four archived baseline turns and accept all four final turns. These are regression checks written for the observed failure modes. The separate equation-by-equation reviews above are what establish whether each proof answered the researcher’s question.

Run the paired questions on the candidate with a configured model endpoint:

```bash
uv run python scripts/eval_models.py --suite reliability \
  --cases wilks-theorem-proof-from-likelihood-ratio-entry,gauss-markov-blue-proof-from-handbook-entry \
  --models qwen4:35b-a3b --repeat 1 --seed 299 --temperature 0.2 --think \
  --num-ctx 49152 --num-predict 12288 --toolset auto --routing \
  --timeout 180 --case-timeout 180 --compute-timeout 10
```

The [Wilks regression](../../packages/knowledge/tests/test_wilks_regression.py) checks the local expansion against an exact Gaussian log likelihood and the constrained projection with a nonidentity information matrix. The [Gauss–Markov regression](../../packages/knowledge/tests/test_gauss_markov_entry.py) enumerates a non-Gaussian error distribution on a rectangular design, checks the covariance difference and exhibits the failure of the ordering with nonspherical errors.
