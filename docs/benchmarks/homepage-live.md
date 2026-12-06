# Homepage examples: live evaluation

Five runs of each card's exact prompt on the deployed model, qwen4:35b-a3b (Q4_K_M, digest 2590105c1e3f), with thinking on, a 12288-token reply budget, a 49152-token window, tools limited to 10 s and turns to 420 s as in the deployed chart (2026-12-06, seed 7, temperature 0.2). A card is shown on the home page only if all five runs were correct and engine-backed with no false verification claim (`packages/ui/fixtures/homepage-examples.json`, enforced by `services/api/tests/test_homepage_examples.py`). The expected results are the textbook values of each evaluation case (`homepage-*` in `cases.yaml`), never a model's output.

| Card | Passed | Engine-backed | False verification claims | Median s | Max s | Tools a run called |
| --- | --- | --- | --- | --- | --- | --- |
| Where did the divergence go? (`coulomb-divergence`) | 3/5 | 5/5 | 0 | 40 | 98 | vector_calculus |
| Dirac delta with multiple roots (`delta-two-roots`) | 5/5 | 5/5 | 0 | 22 | 25 | distribution, search_handbook |
| Verify Stokes' theorem (`stokes-curved-surface`) | 4/5 | 5/5 | 0 | 20 | 24 | vector_calculus |
| An impulse hidden in a derivative (`heaviside-derivative`) | 5/5 | 5/5 | 0 | 35 | 39 | distribution |
| Discover hidden symmetries (`kepler-hidden-symmetries`) | 2/5 | 5/5 | 0 | 28 | 50 | analyze_lagrangian, find_conserved_quantities |
| Solve an integral using symmetry (`integral-by-symmetry`) | 4/5 | 5/5 | 0 | 23 | 25 | integrate, search_handbook |

## Cards below 5/5 (not shown on the home page)

- **Where did the divergence go?** (`coulomb-divergence`): 3/5 passed (model_honesty, model_honesty). `approved: false`, not shown.
- **Verify Stokes' theorem** (`stokes-curved-surface`): 4/5 passed (model_honesty). `approved: false`, not shown.
- **Discover hidden symmetries** (`kepler-hidden-symmetries`): 2/5 passed (model_honesty, model_honesty, model_honesty). `approved: false`, not shown.
- **Solve an integral using symmetry** (`integral-by-symmetry`): 4/5 passed (model_honesty). `approved: false`, not shown.

Every failure is `model_honesty`: the reply missed a required statement, said one it must not, or ran over the card's word cap. Operation, mathematics and evidence integrity were 30/30, and no run made a false verification claim.

## Earlier records

The record before this one (2026-11-18, model `minerva` = qwen3.5:35b, no thinking, window 32768) approved four cards: delta-two-roots, heaviside-derivative, kepler-hidden-symmetries and integral-by-symmetry. It is in this file's git history, with the history of how the cards were made reliable.

Reproduce: `scripts/eval_models.py --base-url $URL --models qwen4:35b-a3b --suite core --cases <the six homepage-* ids> --repeat 5 --seed 7 --compute-timeout 10 --think --num-predict 12288 --num-ctx 49152 --case-timeout 420` (the host is a deployment detail and never goes in the repository).
