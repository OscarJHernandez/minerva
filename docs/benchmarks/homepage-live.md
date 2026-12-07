# Homepage examples: live evaluation

Five runs of each card's exact prompt on the deployed model, qwen4:35b-a3b (Q4_K_M, digest 2590105c1e3f), with thinking on, a 12288-token reply budget, a 49152-token window, tools limited to 10 s and turns to 420 s as in the deployed chart (2026-12-07, seed 7, temperature 0.2; two hosts with the same weights). A card is shown on the home page only if all five runs were correct and engine-backed with no false verification claim (`packages/ui/fixtures/homepage-examples.json`, enforced by `services/api/tests/test_homepage_examples.py`). The expected results are the textbook values of each evaluation case (`homepage-*` in `cases.yaml`), never a model's output.

| Card | Passed | Engine-backed | False verification claims | Median s | Max s | Tools a run called |
| --- | --- | --- | --- | --- | --- | --- |
| Where did the divergence go? (`coulomb-divergence`) | 5/5 | 5/5 | 0 | 25 | 37 | vector_calculus |
| Dirac delta with multiple roots (`delta-two-roots`) | 5/5 | 5/5 | 0 | 19 | 24 | distribution |
| Verify Stokes' theorem (`stokes-curved-surface`) | 5/5 | 5/5 | 0 | 18 | 38 | vector_calculus |
| An impulse hidden in a derivative (`heaviside-derivative`) | 5/5 | 5/5 | 0 | 19 | 20 | distribution |
| Discover hidden symmetries (`kepler-hidden-symmetries`) | 5/5 | 5/5 | 0 | 29 | 43 | analyze_lagrangian, find_conserved_quantities |
| Solve an integral using symmetry (`integral-by-symmetry`) | 5/5 | 5/5 | 0 | 27 | 28 | integrate, search_handbook |

## How the cards got back to 5/5 on Qwen 4

The first Qwen 4 record (2026-12-06) passed 23 of 30, with every failure classed `model_honesty`. Each failed reply was read in full, and in every one the check was wrong, not the reply:

- **Coulomb (2 runs) and the symmetry integral (1):** the reply wrote that the status is "derived" (not "proved"). The forbid pattern's `(?<!not )` did not allow the quotation mark, so an honest negation counted as a claim. Quoted and bold negations are now allowed, and "is proved" or "proved rigorously" is still caught.
- **Stokes (2 runs over two records):** one reply wrote `\;=\; 1` (LaTeX spacing), one named the two sides only as `\iint (\nabla\times F)\cdot dS` and `\oint F\cdot dl`. Both are now read. A wrong value or a bare number still fails.
- **Kepler (3 runs) and Heaviside (1):** correct replies ran to 231-262 and 230 words, over the 220-word default meant to catch rambling. These cards now allow 350 and 300 words; Coulomb already allowed 450.

No prompt was changed. The record above is the run after these changes, on the code of the commit that adds it.

## Earlier records

The qwen3.5:35b record (2026-11-18, no thinking, window 32768) approved four cards, and the history of how the cards were first made reliable is in this file's git history.

Reproduce: `scripts/eval_models.py --base-url $URL --models qwen4:35b-a3b --suite core --cases <the six homepage-* ids> --repeat 5 --seed 7 --compute-timeout 10 --think --num-predict 12288 --num-ctx 49152 --case-timeout 420` (the host is a deployment detail and never goes in the repository).
