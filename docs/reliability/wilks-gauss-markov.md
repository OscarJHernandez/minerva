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

For a fixed $v\in\mathbb R^p$, both $v^\top AY$ and $v^\top BY$ estimate $v^\top\beta$. Their conditional variance difference is $\sigma^2\lVert C^\top v\rVert^2$. The gap for that contrast vanishes if $C^\top v=0$; equality of the whole covariance matrices requires $C=0$. In response space, $v^\top AY=(A^\top v)^\top Y$ uses $n$ weights. Linearity is a property of the estimator as a function of $Y$ for fixed $X$. For example, the running mean and the batch mean compute the same linear unbiased OLS estimator in an intercept-only model. The handbook card is `prob.gauss_markov_blue`. [Freedman (2004)](https://www.stat.berkeley.edu/users/freedman/GaussMar.pdf)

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

## Gauss–Markov wording across three seeds

We compared the merged #301 source tree (`e5c68513`) with the wording change (`6f14b1ab`). Three low-cost QA agents each ran the same seed on both builds. Every conversation started fresh. Each audit received the derivation that build had actually produced. The model digest, temperature, context, reasoning, routing and tool limits matched the original run above.

The reviewers specified their two checks before running the comparisons. Does the researcher get scalar estimates for a coefficient contrast on a rectangular design? Does the answer explain how to decide whether an estimator computed iteratively is linear and unbiased? Reviewers distinguished an explicit explanation from an omission or a false statement. They checked the covariance argument and the description of tool evidence separately.

The ordinary derivation and audit did not consistently elicit a discussion of iterative solvers. We added the following third turn to both builds with their respective two-turn histories:

> I computed OLS with an iterative solver and my colleague used a direct solve. Does iteration alone put my estimate outside Gauss–Markov? For a fixed coefficient contrast v in R^p on a nonsquare n by p design, I wrote v^T Y. Give the correctly dimensioned scalar estimates and explain when they can tie even if the two estimator matrices differ.

| Seed | Baseline derivation / audit / challenge | Revised derivation / audit / challenge |
| --- | --- | --- |
| 299 | 21 / 52 / 79 s. The challenge called $v^\top Y$ a scalar despite the incompatible dimensions and attempted two matrix checks. | 28 / 46 / 35 s. The audit gave both scalar variances. The challenge rejected $v^\top Y$, gave the OLS contrast and the competitor’s response weights, and explained a tie. It omitted the explicit competitor scalar $v^\top AY$ on that turn. |
| 300 | 17 / 161 / 143 s. The audit made five matrix calls. The challenge initially confused equal expectations with equal contrast estimates and attempted a numerical check without the needed inputs. | 31 / 45 / 42 s. The challenge wrote both scalar estimates and their dimensions, distinguished early stopping from exact OLS, and gave the correct tie condition. |
| 301 | 21 / 75 / 44 s. The challenge assumed truncated iteration was approximately linear and applied the OLS variance-gap formula to two arbitrary competitors. | 149 / 82 / 56 s. The challenge gave both scalar estimates, the exact-solver qualification and the tie condition. Its attempted finite tie checks failed and it stopped after repeated calls. It disclosed the failed checks. |

In the revised seed-299 audit a nonspherical covariance was incorrectly said to give a gap of $C\Sigma C^\top$ alone. The mixed terms $B\Sigma C^\top+C\Sigma B^\top$ can survive. The audit also transposed one mixed term twice in the displayed expansion. Its spherical-covariance conclusion was correct. The seed-300 audit assigned too much to two assumptions. The identity $\operatorname{Cov}(A\varepsilon\mid X)=A\operatorname{Cov}(\varepsilon\mid X)A^\top$ holds for fixed $A$ without a zero-mean assumption, and unbiasedness for every coefficient vector implies $AX=I_p$ directly. Full column rank gives the OLS inverse. The seed-301 first turn wrote $BX=X$ before using the correct $BX=I_p$ in the decomposition. Its finite matrix checks support only the specified examples.

All three revised challenge replies distinguished the solver from the estimator and gave the correct single-contrast and full-covariance tie criteria. Two explicitly wrote both scalar estimates in that reply. The third gave the competitor’s weights and had written both variances in the preceding audit. Its claim that early-stopped solves are generally nonlinear was too broad; a fixed number of linear updates can still define a linear map.

Seeds 299 and 300 each used one stated-entry lookup on each of the first two turns and no tool on the challenge. Seed 301 used one lookup and six matrix calls in the derivation (four parse failures), one successful matrix call in the audit, and four failed or skipped matrix attempts during the challenge. It showed a final answer despite the repeated-call stop. The successful matrix checks used particular matrices. These observations describe three paired conversations and do not estimate a general success rate.

The fresh baseline derivations did not repeat the two verbatim errors recorded in #301. All three did classify ridge as nonlinear. Ordinary ridge with a fixed penalty is linear in the responses and generally biased.

Early wording candidates exposed two additional ambiguities. A scalar variance tie was read as requiring equality of the whole covariance matrices, and eligibility for comparison was confused with being BLUE. The submitted card now gives the two equality conditions separately and identifies OLS as the unique BLUE coefficient estimator. It also distinguishes computing OLS exactly from stopping within a numerical tolerance.

Run the same two turns at each seed on either revision using the configured evaluation endpoint:

```bash
uv run python scripts/eval_models.py --suite reliability \
  --cases gauss-markov-blue-proof-from-handbook-entry \
  --models qwen4:35b-a3b --repeat 3 --seed 299 --temperature 0.2 --think \
  --num-ctx 49152 --num-predict 12288 --toolset auto --routing \
  --timeout 180 --case-timeout 180 --compute-timeout 10
```

To reproduce the challenge, use the same seed and model settings in a fresh chat, send the derivation and audit prompts from the named case in order, then send the quoted third turn in that conversation. Read the actual answers and tool cards. The handbook labels the general theorem `stated`; the finite regression checks only their specified designs.
