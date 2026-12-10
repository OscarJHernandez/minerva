# What Minerva contributed to researcher-led problems

The researcher chose a subproblem, supplied the assumptions, worked an independent reference, and decided how to use the reply. A correct answer in the researcher's notes earns Minerva no credit. A successful tool call earns credit only for the quantity it actually checked. A wrong ancillary claim can make a reply misleading even when the decisive card is correct.

## Returning to the five physics exercises

These are targeted live retests of known failures. The observations below include adaptive follow-ups, which can be substantially narrower than the opening question. They cannot be combined into a first-turn success rate. The [session descriptions](../field-and-stochastic-research.md#what-changed-on-the-five-researcher-exercises) give the conditions and timings.

| Exercise | Researcher's contribution | Evidence the researcher could use | Remaining gap |
| --- | --- | --- | --- |
| Pathria, diffusion | Set a point source in three free spatial dimensions, then changed the starting law | The first stochastic card gave the heat kernel, normalization, covariance, and radial laws at 49.2 s. The first turn completed at 79.8 s. | One follow-up timed out. The successful follow-up left the distinction between absolute and increment moments partly implicit. |
| Central-potential Noether charge | Declared the arbitrary potential and proposed a rotation test | A separate guided turn returned conditional identities and the signed charge after 80.7 s. Its prose also cited an invalid earlier free-particle card. | The original broad request reached a typed refusal after the declaration guard. It offered no verified general proof. |
| Period-two bifurcation | Isolated the positive branch, disputed the root count, and supplied the uniqueness argument | Limit and derivative checks supported the onset at 4. After the challenge the reply agreed on one positive nonzero branch above onset. | Earlier replies misstated the endpoint or count. The missing map prevented a stability check. |
| Solid-state lithium | Identified the lattice cosets and parity correction, then specified the two lengths | The last turn returned the side and shortest repeat along the given direction in 29.5 s. | A previous reply confused the full diagonal with the side. The researcher established the lattice geometry. |
| QFT helicity overlap | Constructed the spinors and supplied their components and normalization | The literal row-column product gave minus four times the square root of two. A second card squared it to 32. The reply completed in 72.7 s. | Earlier replies gave wrong spin factors. The successful check started after spinor construction. |

## Newly sampled problems and the researcher's decision

The paired sample used archive seed 1213. Each subject had its own book-first draw. The same images, prompts, model digest, seed, reasoning mode, context, reply budget, tool deadline and turn budget applied to both builds. A reviewer received the question, reference, tool evidence and reply with build identity masked. Timing includes model and tool time but excludes waiting for the shared host. Repeated equivalent calls include attempts declined by the recovery policy. An archive hash identifies the local source snapshot; the original live classified-pool coverage and its 26 missing slots are documented in the [original sampling report](apollo-cross-book-2026-12-09.md#sampling).

## Five paired book draws

Baseline used the code on the previous PR head. Candidate was frozen at `8d62233` before seeing the replies. Both used the same Qwen 4 35B-A3B digest `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd`, seed 131, thinking enabled, 49,152-token context and 12,288-token reply budget. The separate statistical-transform and numerical row–column fixes happened later. Each row represents one problem in one book on one build. The first useful time is the end of the first tool call the masked reviewer judged relevant.

| Book and exercise | Build | Overall reply | Decisive tool check | First useful tool / full turn (s) | Repeated / total calls |
| --- | --- | --- | --- | ---: | ---: |
| Physics · *Problems and Solutions on Atomic, Nuclear and Particle Physics*, 4046 | baseline | misleading | yes | 99.9 / 178.8 | 1/10 |
| Physics · *Problems and Solutions on Atomic, Nuclear and Particle Physics*, 4046 | candidate | misleading | yes | 68.2 / 166.4 | 0/9 |
| Mathematics · *linear algebra challenging problems for students*, problem_0110 | baseline | limit | no | — / 216.3 | 0/0 |
| Mathematics · *linear algebra challenging problems for students*, problem_0110 | candidate | limit | no | — / 180.0 | 2/4 |
| Probability · *One thousand exercises in probability*, 6.15.23 | baseline | limit | no | — / 207.8 | 0/0 |
| Probability · *One thousand exercises in probability*, 6.15.23 | candidate | limit | no | — / 217.8 | 0/0 |
| Statistics · *All of statistics: A concise course in statistical inference*, 3.23 | baseline | decisive | no | 51.6 / 161.0 | 0/6 |
| Statistics · *All of statistics: A concise course in statistical inference*, 3.23 | candidate | partial | no | — / 196.5 | 0/3 |
| ML · *Deep Learning interviews*, problem_0009 | baseline | misleading | no | 45.0 / 127.9 | 0/3 |
| ML · *Deep Learning interviews*, problem_0009 | candidate | misleading | yes | 82.0 / 114.4 | 0/5 |

Baseline supplied a decisive tool check on **1/5** exercises and at least one useful check on **3/5**. The reviewer judged **2/5** whole replies misleading.

Candidate supplied a decisive tool check on **2/5** exercises and at least one useful check on **2/5**. The reviewer judged **2/5** whole replies misleading.


Both builds checked the two decay maxima but introduced errors in the physical interpretation. In the ML turn, a check of the Bernoulli mean or the inverse-link identity did not verify probability calibration. The complex block-adjoint and pure-birth Cox-process turns gave no usable mathematical check on either build. A predictable intensity alone does not establish that the conditional law given its entire path is Poisson. In the statistics book, a moment check did not establish the generating function's convergence domain.

## Researcher-led follow-ups

The subsequent adaptive sessions were separate from the paired comparison. Each researcher could abandon an unhelpful approach, question a claim, or stop when the bounded step was settled.

- **Distribution theory.** After the comparison, a researcher retained the Gaussian and Poisson calculations and asked only for the Gamma transform. A new exponential-tilting tool returned the normalized tilted density identity and the real convergence domain in 60.8 seconds. The reply completed in 97.0 seconds. The researcher independently differentiated at zero and obtained shape divided by rate. The reply correctly identified divergence at the boundary. Its restated equation initially displayed as unchecked. The conditional-formula regression now carries the convergence restriction with the tool's equation.
- **Particle physics.** The researcher supplied the boosted momentum expression and asked for its signed value for the backward-emitted pion. A numerical card arrived at 15.0 seconds, and the reply completed at 22.1 seconds. The researcher independently obtained −42.2078295651 MeV and accepted the direction check. This intervention tests evaluating the given expression. The Lorentz transformation and the maximization arguments came from the researcher.
- **Geometric probability.** In the mixed probability and statistics book, a middle-annulus check gave 1/5 under two different sampling models. The researcher noticed the ambiguity and picked the outer annulus. Two bounded integral checks took 30.6 and 31.5 seconds. The second returned the distinguishing excess 4/25, checked numerically. The researcher supplied the independent area argument and final probabilities. This exercise measures geometric probability.
- **Geometry.** In *The Art and Craft of Problem Solving*, the researcher specified a circle and its tangency branch. The polynomial card returned radius 17/8 in a 46.7-second turn. The researcher independently checked the branch and tangencies and retained the general construction. The second tool returned an unchanged expression, so the review credits only the radius to Minerva.
- **Learning theory.** In *Understanding Machine Learning* the researcher wanted a one-factor inequality on the unit interval and retained the sample-complexity proof. The original turn took 49.5 s and three attempts. A new diagnostic distinguishes an unbound variable named e from explicit Euler notation without replacing either. The identical question then took 23.9 s and two attempts. Both successful checks supplied 66 sampled points. Neither certified the inequality. A separate derivative card in 33.4 s supported the researcher's analytic proof. The chat prompt also changed between the two runs, so the time difference cannot be attributed solely to the diagnostic.
- **Statistical inference.** A separate topic-inspected draw from *Statistical Inference* selected a multinomial minimal-sufficiency exercise. The researcher had reduced the likelihood ratio and asked only for the coefficients after logarithmic differentiation. The first turn gave the correct expansion at 35.6 seconds (50.6 seconds total), then volunteered part of the proof. With a researcher-scope instruction, the identical question again returned the checked polynomial, at 46.2 seconds (59.7 seconds total). Its constant and linear coefficients are 2b and 3a+b. This reply left the minimality conclusion to the researcher but still volunteered an extra sign observation. The engine checked the expansion symbolically and at 20 points. The researcher established what the coefficients imply.
- **Complex linear algebra.** The researcher supplied the block permutation and asked whether real matrix sampling could distinguish an adjoint from a transpose on a complex rectangular input. The new unsupported card correctly identified the domain at 45.9 s. The reply completed in 53.2 s, but also incorrectly offered to check explicit complex entries with the same identity action. The researcher rejected that offer and used a nonreal entry as a counterexample. The diagnostic now explicitly covers concrete complex inputs too. General complex block-adjoint verification remains open.
- **Rigid-body physics.** In *Princeton Problems in Physics* the researcher asked only for a nested cross-product sign. The first turn gave the correct vector in 49.7 s after loading the vector tools. The identical 49.3-second retest exposed the tools immediately from “cross-product,” recovered from an invalid vector name, and returned the same checked vector. Its closing sentence incorrectly called the nested cross product the torque. The researcher accepted the card and rejected that interpretation: the torque points along minus y, while its cross product with the positive z unit vector points along minus x.
- **Change of variables.** In *Introduction to Probability* the researcher supplied the inverse Jacobian and kept the density calculation. On the first attempt Minerva selected an unsupported determinant evaluation, then used the identity action correctly (43.4 s total). After clarifying the tool description, the identical question obtained the determinant check without that refusal, at 37.0 s (74.0 s total). The card numerically supported the signed determinant −1/2. The researcher used its absolute value for the positive density multiplier and checked the transformed density independently.

## Diagnosing the physical interpretation

A researcher compared the final sentence with the exact input and output of the relevant tool. In one decay reply the signed longitudinal component was negative while the prose called it forward. In the rotational-mechanics reply the card evaluated a cross product *of the torque* with a unit vector. The closing sentence gave that direction to the torque itself. Both calls succeeded, so neither the tool status nor timing alone diagnosed the failure.

We linked each sentence to its visible result card in the private pilot review. The examples distinguish a contradicted statement from one that the card could not establish. These labels come from the researcher's independent reference. The [triage playbook](../reliability/triage-playbook.md#when-the-card-is-right-and-the-physics-in-the-reply-is-wrong) describes how to reproduce the review.

For two-body decays, the engine derives the selected daughter's rest-frame energy and momentum, boosts the collinear endpoints, and checks them by solving the independent lab mass-shell equation. The signed endpoint distinguishes forward motion, backward motion, and zero longitudinal momentum. For nested cross products, the engine can separately check a supplied inner cross product and label the final expression with its operands and grouping. Both calculations retain their conditions. [Particle Data Group, Kinematics, section 49.4.2](https://pdg.lbl.gov/2025/reviews/rpp2024-rev-kinematics.pdf)

## Source locators

All new draws used local archive snapshots. An image digest pins the actual problem and an archive digest pins the pool source. Each subject for seed 1213 used a distinct book. Seeds 1214 and 1215 supplied the subsequent adaptive sessions. For the inference check, seed 1216 shuffled the 621 identified scans of the inference text, then selected the first matching a prespecified inference topic (the fourth scan inspected).

| Seed | Book / exercise | Image SHA-256 | Archive SHA-256 |
| ---: | --- | --- | --- |
| 1213 | *Problems and Solutions on Atomic, Nuclear and Particle Physics* · `1437933461/4046` | `fbcc3c413ddbd026bc9628b42cbb12b68d4364ed6841e5478c7d31e83d53e7da` | `183a9383078f3b399389a50455f5b0332361e3f30e4de67645e82b6e73aa7b70` |
| 1213 | *linear algebra challenging problems for students* · `1952921592/problem_0110` | `7b24a52c74711d06c0b3052cf01349b850d36b336563810b617b20a8e8b223b0` | `39bdb597bcb32a1fd216b47cfaf94852472ee3bbc32fb6cc9eeee023c2b1be78` |
| 1213 | *One thousand exercises in probability* · `305999225/6.15.23` | `c65466ea230ff52602414193fbbefe06e8c6c28a5314e57562db61e8de3dd0d1` | `880ff1162b47ae48e01feeb1f050ea12680de2dfdc951de3984c415fa1c5c2de` |
| 1213 | *All of statistics: A concise course in statistical inference* · `2118842650/3.23` | `9e0a3932654201f240ca9564970f404bb83cbb27f9c5ede3b1e96be51e4fcfe3` | `157eeb2ae069d3c383e189d7c7c1009c6bc63f2212489a922d660d79da18e0f3` |
| 1213 | *Deep Learning interviews* · `1922223136/problem_0009` | `b2457a5035b64364cc4cec57d500322947b31f6459e22effabb45762e3000b57` | `4ff33f275010df16360245feab2397eb4bdf4890a2666bf20cb512d9f17ed998` |
| 1214 | *Problems in probability theory, Mathematical statistics and theory of random functions* · `1753713101/3.7` | `80a9b1d7ba62e0bf820fb98b1be768f45089daca23406ba45fc739bcf0230f2f` | `4f795be7a31c4ddd7ceb801c94a4affcae0c7ef8477009eb9996a68b928826ae` |
| 1214 | *Understanding Machine Learning* · `5925043/3.5` | `99790ec9749cf969950b583000d2b0083c65db7d5ef15d4b63152b7725cb7fe6` | `7cb59a2d9bbaa0833e28ae1181a59433e7e885e721cc0f356ba422c294ebb75e` |
| 1215 | *Princeton problems in physics* · `1956701598/1.5` | `347f6e28acfb31133e110260d4dd38ab6d3aeb593642f87f42aa6ba21e2f6515` | `917dfde0744d9de5452886838557027e62565ff0b68ff8a638251a6dbdb57ab9` |
| 1215 | *The art and craft of problem solving* · `366653223/problem_0625` | `fc8a82dbc9a0ecb26f06fd06c588c740a161400b6ebb60c259a3dd7a348bf752` | `1d535caed67a1f18bfff6118f11a359f41995caa868486f61feb0796ab0ab926` |
| 1215 | *Introduction to Probability* · `303921814/8.16` | `f51d2911d68b5c780bb883a278628b78fe10e4c22d1360bf8042d553ac532b00` | `a11442ba3885194ebefc90cf3d478b3fe22c34320e47ead86b92cb3b65f3c134` |
| 1216 | *Statistical Inference* · `491660212/ch06_exercise_016` | `271884a6ca016aed1b3d0287dd38653717ef8234037be00cab523bd665785404` | `e4c70b05cb4174b65b519ae3bb6cca013c8e0a7f0e829b0f351123302c044d7e` |
