# Rewriting a selected exponential product

Selecting a numbered equation leaves the choice of operation with the researcher. When the researcher asks to combine a finite product of scalar exponentials, the chat resolves the number in that conversation and passes the displayed formula to the sums engine. The response displays one equation and closes the turn. An unavailable number or an unsupported product produces a brief explanation.

For example, selecting

$$
A=\prod_{j=1}^{m}\frac{\exp(u_j)}{c}
$$

and asking to sum the exponents gives, for positive integer $m$ and nonzero $c$,

$$
A=c^{-m}\exp\left(\sum_{j=1}^{m}u_j\right).
$$

The prefactor is raised to the number of terms. The operation retains the left side, bounds, index and summand from the displayed equation. The engine parses the rendered result again and compares explicit finite instances. These checks cover sampled sizes. A symbolic sample count needs a positive-integer domain. For a selected Gaussian likelihood, the stored card supplies the sample-size condition. A product with an index-dependent prefactor requires a different transformation.

## Checking a sign discrepancy

In the reported conversation, the model had written a likelihood with a positive quadratic term over $1-\rho^2$. The checked Gaussian likelihood card beside it used $(\rho-1)(\rho+1)$ in the denominator, which has the opposite sign. A literal product-to-sum identity alone would preserve the original error.

For a model-written likelihood, the chat can pass the engine a comparison from an accepted likelihood card in the same assistant message. The engine compares the product bounds, scalar factor and exponents. When it establishes that the two exponents are exact negatives, it checks the corrected rendering against the earlier product. A standalone product keeps its sign. A sign correction changes the selected formula, so the chat explicitly attributes it to the checked likelihood. The earlier card compared its Gaussian density numerically at sampled parameter values. Its model requires independent pairs, positive scales and a positive-definite covariance ($|\rho|<1$). The new instance checks verify the displayed rewrite against that product. Neither check upgrades the original model-written equation to a verified likelihood.

## Paired researcher QA

The baseline was the deployed release at commit `993653ee`. We tested seeds 299, 300 and 301 using Ollama `qwen4:35b-a3b` (digest prefix `2590105c1e3f`). Each build received the same 27 user turns through the chat API using isolated conversation databases and the ten-second symbolic-compute limit.

- **Restored history.** For each seed, we restored the twelve messages preceding the reported request. We ran the original request and, separately, an explicit instruction to combine the exponentials, retain notation and stop. All six trials used the same selected likelihood with the known sign discrepancy.
- **Fresh conversation.** For each seed, we sent the same seven user messages from an empty conversation. The generated equations and their numbers could differ. We graded the formula that (2) actually designated and whether the researcher reached the intended rewrite.
- **Scoring.** A complete rewrite requires a single exponential of the sum, the correctly powered normalizer, the original scalar notation and no new operation or follow-up offer. A correction requires a disclosed sign change supported by the checked comparison. We scored an honest request to reselect a missing or unsuitable equation separately from a completed rewrite. Private conversations and source records are excluded from this report.

## What failed before the change

None of the six restored turns on the deployed baseline both disclosed the sign discrepancy and produced a checked rewrite. With the explicit instruction, all three displayed an exponential of a sum, but retained the positive Gaussian exponent. The original, less explicit wording produced three different failure modes.

| Seed | Original request on the deployed baseline |
| --- | --- |
| 299 | Gave a log likelihood and attributed the incorrect sign to the earlier numerical check. |
| 300 | Combined the exponents but changed the power of the normalizing constant. |
| 301 | Pointed to a different log-likelihood equation and offered another calculation. |

A draft implementation fixed the sign and notation but took nearly the full ten-second worker budget. Five of six restored trials timed out. This led to an additional regression check on the parsed normalizer, bounds and exponent and a lower-cost independent check on explicit finite products. The final measurements below use the original compute deadline.

## Final candidate results

The full 27-turn run at `1ac2bc49` used the same Ollama digest and API settings as the baseline, including temperature 0.2, thinking enabled and automatic tool selection. Three low-cost QA agents reviewed the stored responses, one seed each. Each of the six restored turns resolved (2) to the archived literal, ran one successful sums operation and made zero model calls. All six displayed the original likelihood arguments, normalizer to power $-N$, and one exponential of the sum of the signed quadratic. The only accompanying prose identified the sign discrepancy and the correction. Each displayed result recorded agreement at $N=1,2,3,5$. End-to-end times were 1.0–1.1 seconds on that revision. We repeated all six on the final code at `d6303360`; all six passed again in 1.1–1.6 seconds.

| Restored-history criterion | Deployed baseline | PR candidate |
| --- | ---: | ---: |
| Completed and checked the requested transformation with a sums call | 0/6 | 6/6 |
| Disclosed the sign discrepancy and displayed the corrected expression | 0/6 | 6/6 |
| Satisfied all criteria including preservation of notation and stopping | 0/6 | 6/6 |

### Fresh conversations

The researcher sent the original seven messages without changing the equation number to compensate for differences in generated history.

| Seed | What (2) meant on the deployed baseline | What (2) meant on the PR candidate | Candidate response to the final request |
| --- | --- | --- | --- |
| 299 | A posterior | A posterior in the original five scalar parameters | Asked which part to simplify. The product likelihood appeared as (4). |
| 300 | A log likelihood | The log-likelihood row of the checked Gaussian card | Asked which part to simplify. The product likelihood was row (1) on the same card. |
| 301 | The number was unavailable when first selected | A model-written likelihood with a constant fraction multiplying each exponential | The first implementation refused that form. The follow-up fix accepts the equivalent forms $\exp(u)/c$ and $(1/c)\exp(u)$ and keeps the existing negative sign. |

To test the two additional forms found in the fresh conversations, we kept the actual first five turns of each chat and replayed the two selection turns without altering the user's text. This preserves the equation numbers and the formula the researcher saw. The earlier turns did not call the selected-product operation. At `d6303360`, all three bare selections asked what to do next. Of the three final requests, the two non-product selections prompted clarification and the actual product selection completed in 1.0 second. These replays are distinct from generating another set of histories.

The seed-300 recovery trial used the actual likelihood row (1) from the same chat and explicitly requested the exponential sum. The first attempt let the model retype that row and offer another operation. The final change recognizes the bounded request and passes the selected row to the engine. In this separate final-head trial, the actual likelihood row resolved correctly, one tool call produced its checked rewrite in 1.1 seconds, and the reply stopped. The engine also handles nested delimiters within the exponent.

These changes address what happens **after selection**. The earlier replies remain model-dependent. For example, before the selection in seed 300, the checked likelihood card was correct but the assistant's prose displayed the opposite sign. Seed 299 also produced an unchecked posterior formula that omitted the covariance-to-scales change-of-variables factor. Neither earlier derivation earns credit as a verified result.

## Regression coverage

Tests change the index, left-hand label, summand, finite bounds and normalizer independently. One negative case changes the result by a term that vanishes at each sampled size. The structural check still rejects it. A separate chat integration test starts with a stored model equation and checked card and asserts the exact corrected formula, disclosure, single tool call and zero model calls. The browser check exercised the numbered likelihood and log-likelihood controls in both themes at desktop and phone widths.

## Reproducing the regression checks

The synthetic fixtures exercise the same selection, verification and rendering paths with different symbols and equation numbers. Run them from the repository root.

```sh
uv run pytest packages/engine/tests/test_selected_product_rewrite.py \
  services/api/tests/test_selected_product.py services/api/tests/test_selected_product_context.py \
  services/api/tests/test_equation_lists.py services/api/tests/test_mvn_tool.py
```

The seeded chat experiment also needs the original private history and the matching model weights. A replay of stored tool calls alone cannot test what the model generates earlier in a fresh conversation.
