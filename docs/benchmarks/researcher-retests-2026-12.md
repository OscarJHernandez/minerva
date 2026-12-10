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

### What changed on the same questions

Two low-cost agents acted as researchers. Each retained the original question, checked the answer independently, and used a new conversation for each attempt. The model was Qwen 4 35B-A3B with the same digest and settings as the five paired book draws above. The signed momentum uses the parent's motion as the positive lab axis. The nested product uses a right-handed Cartesian frame.

| Exercise | Fresh retry on the previous build | After adding evidence to the tool | Final retry |
| --- | --- | --- | --- |
| Two-body decay | 94.4 s. Correct maxima, followed by false identities for the massive parent and the product of the endpoints. | 25.0 s with the dedicated kinematics card. Its backward label and negative component were correct. Qwen still called that daughter forward. | 0.064 s, one routed card and zero model calls. The reply displayed the boost, maximum transverse momentum of 205.915 MeV at 90°, and maximum signed longitudinal momentum of 540.208 MeV at 0°. Angles are in the parent rest frame. |
| Nested cross product | 62.6 s. Correct final vector, attributed to the wrong physical quantity. | 22.3 s with two independently checked vectors. The result list distinguished them, then the final sentence again confused their directions. | 17.9 s, one model call to select the tool. The reply gave the inner cross product along −y and the requested outer product along −x, with the conditions on their signs. |

The reviewers accepted the complete reply on **0/2** fresh retries of the previous build and **2/2** targeted final retries. These questions drove development. They do not update the earlier **2/5** score. The final replies were rendered from the evidence once the question and tool inputs matched. Open-ended questions and unmatched inputs retain ordinary chat planning. The changed decay test also covered unequal masses at a higher boost, where the daughter emitted against the boost in the parent frame moves **forward** in the lab.

### Two preregistered changes of input

After freezing candidate `01a9bb8`, a reviewer checked two independently specified variants. Both went through normal model closing. The vector case checked a new triple with integer components and the same grouping. The decay case changed the masses and boost to reverse the sign of the selected daughter's minimum lab momentum.

| Researcher request | Decisive check | Whole reply | Full turn |
| --- | --- | --- | ---: |
| Components of a left-grouped double cross, with the physical interpretation reserved for the researcher | Inner vector +z, outer vector −2x | Accepted. The reply kept the grouping and respected the scope. There was a minor inline math formatting error. | 41.3 s |
| Signed minimum along +z for a massive daughter with rest-frame recoil opposite the boost | +11/20, forward in the lab | The requested interpretation was correct. “Every daughter” extended the conclusion beyond the selected massive daughter. The massless partner can have lab momentum −4/5 in the other collinear orientation. | 44.8 s |

The decisive quantities were correct on **2/2** controls. The strict whole-reply assessment accepted **1/2**. A structured card can identify the selected particle precisely while a later model-generated sentence loses that restriction.

## Fresh physics across three more books

Seed 1217 drew books before problems. These three titles had not appeared in the previous 25-book set. The hosted Apollo book-filtered requests redirected to sign-in. The local classified API pool `e3b0c44298fc` returned zero of two requested problems for each book. We therefore used the authorized book archives. The source locators below give scan and archive hashes. The QFT book contributed a probability question about counting clusters. It exercises a different capability from field quantization.

Baseline `2ce2a09` and frozen candidate `01a9bb8` saw the same three questions with identical Qwen digest and settings. The researcher worked each reference before running the comparisons. Each table row represents one initial chat turn. The first useful time refers to evidence the researcher could use. “Repeat” here means the same tool name and recorded arguments appeared earlier in the turn, including an attempt stopped by the budget.

| Book and question | Build | Whole reply | First useful / first card / completed turn (s) | Repeat / total calls |
| --- | --- | --- | ---: | ---: |
| *Introduction to Classical Mechanics*, 11.9 · relativistic length measurement | Baseline | Misleading · reversed event ordering and mixed two proper distances | — / 122.5 / 161.2 | 0/10 |
| Same | Candidate | No conclusion before timeout | — / 136.8 / 207.7 | 0/4 |
| *Problems and solutions on thermodynamics and statistical mechanics*, P1095 · demagnetization | Baseline | Misleading · used the wrong constraint in the zero-field limit | — / 24.0 / 92.5 | 0/6 |
| Same | Candidate | Misleading · again conflated fixed temperature with fixed entropy | — / 48.0 / 164.7 | 1/6 |
| *Problems in Quantum Field Theory with Fully-worked Solutions*, problem_0077 · cluster counts | Baseline | Partial · verified a marginal Poisson transform at an example rate | 162.7 / 151.9 / 180.0 | 0/7 |
| Same | Candidate | Partial · verified symbolic marginal transforms and stopped before the joint result | 160.9 / 160.9 / 203.5 | 0/4 |

**Both builds verified the decisive result on 0/3 exercises and provided a useful intermediate on 1/3.** Materially wrong interpretations occurred on 2/3 baseline replies and 1/3 candidate replies. The other replies omitted the requested conclusion. The cluster exercise needed the joint generating function, the probability of two particles and a decision about independence. Marginal checks alone establish none of these. In the two candidate timeouts, closing the reply took an additional 27.7 s and 23.5 s beyond the 180 s main-loop budget. These six turns give no population-level estimate of physics accuracy.

### A repair after the frozen comparison

The demagnetization traces showed that Qwen repeatedly sent a valid statistical-mechanics system encoded as a JSON string. The normalizer now decodes that representation for schema fields whose discriminator selects an object model. The trace retains both forms. Unknown system kinds still fail ordinary schema validation. Duplicate JSON keys, malformed objects and nonfinite numbers stay refused.

A researcher then supplied a new finite energy spectrum with one ground state and four excited states at energy 7. A live Qwen call exercised the repair: one card passed all eight numerical checks. The reply gave the correct partition function and excited-level probability in 55.8 s, but went past the requested stopping point and gave a high-temperature probability of 1. Counting the five equiprobable microstates gives 4/5.

The partition tool now exposes independently checked probabilities with their level, energy and degeneracy for up to eight listed levels. When an explicitly bounded request matches those inputs and outputs, chat can return the requested rows directly. The original two-level request completed in 0.187 s. A change to both energies and degeneracies completed in 0.236 s. An independently phrased three-level table with unsorted energies completed in 0.363 s and retained the researcher's row order. The researcher accepted **3/3** complete replies. Each used one checked card and zero model calls. These purpose-built tests cover canonical level probabilities. The frozen demagnetization score remains a failure. At that stage chat had yet to verify the zero-field limit under an entropy constraint.

## Reopening the three failed physics exercises

These previously unseen questions became development cases after the seed-1217 comparison. The researcher retained the original question and assumptions. Each new first-turn retry used an empty conversation. A follow-up that supplies a better model of the physical situation is scored separately. The original 0/3 measurement remains in the table above.

Three reusable operations address different failures exposed by these questions.

- **Entropy paths.** For a finite canonical spectrum whose gaps all scale with the same positive parameter, Minerva derives the entropy dependence and checks that the level probabilities stay fixed when temperature and scale change in the same proportion. At fixed positive temperature, taking the scale to zero instead gives equal weights per microstate. A degenerate level receives the sum of those weights. The tool checks the populations and the temperature relation independently and states the reversible-equilibrium assumption. The separate handbook entry cites a refrigerator design that accounts for magnetic ordering and heat conducted onto the cold stage. The material and thermal load determine how far the ideal description applies. [S. Castles, NASA, “Principle of Operation” and “Thermal Design”](https://ntrs.nasa.gov/citations/19840007284)
- **Relativity.** A list of events and a signed collinear boost specifies a frame change. Measuring distance also requires two worldlines and a simultaneity slice. Minerva checks event coordinates against an inverse transformation, checks the interval, and intersects the worldlines with the chosen slice. A change in the trajectories at capture is a dynamical input supplied by the researcher.
- **Counting.** Given mutually independent Poisson counts with specified means and positive integer weights, Minerva derives their total's generating function and checks the requested coefficients by series convolution and a separate recurrence. Given only multiple nonzero marginals, it explains why the joint law is needed. A connected cluster can motivate a choice of model, but cannot establish statistical independence by itself.

### What the unchanged PR head provided

Researchers retried the same three first turns on the incoming PR head (`dd67ee4`). Qwen's digest prefix was `2590105c1e3f`, with thinking enabled, temperature 0.2, seed 131, context 49,152, reply cap 12,288, a 10 s compute budget and a 180 s turn budget. Wall time includes shutdown of the active turn and can exceed the budget. The time to first useful result measures the first tool that checked a relevant ingredient. Repeats count the loop's explicitly flagged equivalent calls. Trace entries include skipped calls.

| Research step on the original book question | First useful / whole turn | Repeats / entries | What the researcher received on the incoming head |
| --- | ---: | ---: | --- |
| Fixed-entropy field sweep | 58.3 / 180.0 s | 1/13 | Checked a derivative of canonical free energy. Reached the call limit before identifying the entropy path. |
| Capture order and lengths in two frames | 172.7 / 213.4 s | 1/5 | Checked a generic boost matrix product. Timed out before applying it to the capture events and trajectories. |
| Generating function and probability of a weighted cluster count | 155.4 / 207.0 s | 0/5 | Checked a unit-rate Poisson marginal. Timed out before obtaining either joint result. |

All three baseline turns supplied an intermediate calculation. None verified the requested decisive result (0/3), and none finished the researcher's question (0/3).

### What changed in researcher chat

The same questions were asked again in empty conversations during development. For the finite-spectrum question the first attempt selected ordinary thermodynamics and confused the two limits. The next reached the right action but failed on argument shape. Minerva now validates numeric degeneracies using the selected system schema and recognizes the named energy scale without requiring it to be listed a second time. For relativity, an early turn used the stationary observers as the moving objects; another turn obtained both distances but attributed simultaneity to acceleration. The final tool exposes the chosen trajectories, slice and velocities together. The counting case required a joint-distribution calculation and an explicit independence premise.

| Development retry on the unchanged question | First useful / decisive / whole turn | Repeats / entries | Researcher's assessment |
| --- | ---: | ---: | --- |
| Fixed-entropy field sweep | 67.5 / 67.9 / 98.2 s | 0/2 | Correct temperature ratio and populations on both paths. The explanation omitted the monotonicity argument and overstated a residual-field limit for real refrigerants without consulting the available source. Partial overall. |
| Capture order and lengths in two frames | 149.8 / 149.8 / 163.4 s | 0/2 | Checked the catch order, both distances and outgoing velocities. The final sentence conflated the two catch events with the simultaneous position readings. Misleading overall. |
| Weighted cluster count | 54.9 / 54.9 / 78.6 s | 0/1 | Checked the joint PGF and the requested probability, and correctly discussed the independence premise. Accepted overall. |

Across these development retries the decisive calculations improved from 0/3 to 3/3. Strict whole-reply acceptance improved from 0/3 to 1/3. These are repeated development cases. Multiple repair attempts and a successful adaptive follow-up on clock readings do not increase either denominator. Formula markings also remain incomplete for some equivalent restatements in prose; the verified values and conditions are on the cards.

An independent repeat of the unchanged counting question on frozen candidate `b9afd55` again obtained the conditional PGF and the correct mass in one call (55.1 s to the checked card, 78.1 s total, zero repeats).

Two additional thermodynamic controls exercised degeneracies and refusal. With unequal degeneracies the tool returned the correct fixed-temperature limit (1/6, 1/3, 1/2), but the closing prose added an unsupported claim. With a residual gap the tool declined the proportional law and the researcher accepted the stated reason (47.3 s). In a separate relativity follow-up, the two lab clocks read 0 and \(Lv/c^2\) on the specified slice; the researcher accepted both the clock result and its explanation (154.8 s).

## Transfer to three more physics books

Seed 1218 selected three catalog strata and one previously unused physics book per stratum, then shuffled eligible exercises within each book. All three first scans were usable. One quantum-mechanics scan had clipped edges; the states, directions, numerical inputs and subparts needed for the question remained legible. The hosted Apollo book-filtered requests redirected to sign-in. The local API returned 0 of 2 requested records for each of the three books (pool `e3b0c44298fc`). The draw therefore used the approved archive snapshots identified below. The researcher froze the prompts, their hashes, the independent references and the grading criteria before either build answered.

Baseline `dd67ee4` and candidate `b9afd55` used the same Qwen settings as the original-case retests. Each build received one first turn per book in the real chat loop. The researcher requested the entire optical-rings calculation, a particular oscillator-recoil subproblem, and the connection and conserved momentum of a torus. The latter two prompts deliberately cover part of their source exercises. Later registry tests also prompted a scalar-input guard on the new spacetime and count tools for conversations with a predeclared matrix or vector. It was added after the candidate freeze.

| Book and requested step | Baseline: evidence; first useful / total | Candidate: evidence; first useful / total | Baseline → candidate trace entries |
| --- | --- | --- | ---: |
| *Competitive Physics Mechanics and Waves* · optical ring radii | None; — / 164.6 s | Partial; 39.4 / 81.0 s | 3 → 3 |
| *Problems and solutions on quantum mechanics* · recoil direction and oscillator overlap | None; — / 209.5 s | None; — / 206.2 s | 4 → 1 |
| *300 problems in special and general relativity* · torus connection and axial angular momentum | Requested step; 35.4 / 55.3 s | Requested step; 13.5 / 37.0 s | 1 → 1 |

**Useful verified evidence increased from 1/3 to 2/3. The full requested calculation stayed at 1/3. Strictly correct complete chat replies stayed at 0/3.** All six runs had zero explicitly flagged equivalent calls. The denominator for complete source exercises intentionally requested was one; neither build completed that exercise correctly (0/1).

- **Optical rings.** The candidate checked the lens sag and the dark-ring radius. For the bright ring Qwen supplied twice the correct film thickness, then credited a radius too large by a factor of √2 to the successful algebra check. The gap is verifying the physical equation being handed to algebra. A second algebra solver given the same equation would give the same wrong radius.
- **Quantum recoil.** Both runs spent their available time discovering tools. Neither checked the oscillator overlap, the recoil sign or the requested probability ratio. Both closing calls took the wall time beyond the 180 s main-loop budget.
- **Torus geometry.** Both runs verified the connection, the axial Killing field and its conserved momentum. Both explained why conserved angular momentum generally permits a varying angular rate. The baseline's exception missed zero-momentum meridians. The candidate overstated the role of cyclicity in deciding whether a rate is constant. These closing claims lost strict whole-reply credit.

The stored tool arguments, checked card quantities, loop events and final reply identified all three failure modes. Researchers supplied the independent physics references needed to distinguish a wrong physical model from correctly executed algebra. The held-out transcripts were used for this report and did not trigger a change to the measured candidate.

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
| 1217 | *Introduction to Classical Mechanics* · `2079168141/11.9` | `f66bda8c9e9992fd29640367ac423819d8569967f225cb8228fbf2cdc95948d4` | `bb92e9b7bcd25ae87bd715cd57122fb6d79f3344b88ee37f0cc0ea12be17d520` |
| 1217 | *Problems and solutions on thermodynamics and statistical mechanics* · `96945278/P1095` | `ff3400432adafa330a5171f0f8dd6a1bfa850a4e63f9062569f0291def0f1407` | `361c48b8b71065b3c1c1efbf6a2cd98c334da3dff8166c4d91a0588fe855aefe` |
| 1217 | *Problems in Quantum Field Theory with Fully-worked Solutions* · `727874278/problem_0077` | `95c9902f6606b3543363cd4b275598e98c3e31bc8bd42129a8c404b1aa227372` | `b0fe0eb3619a880be363a60d7b331fa00bc4a769b7faa23bbed1e06d0ab306b5` |
| 1218 | *Competitive Physics Mechanics and Waves* · `1660099146/14.6` | `d3b4351b5f23f5ab576c1647e87096e719ece291a94fa93852a175e7d1b8969f` | `0569188287b32165fcf0d050fcc8d343211b169bab6072e45627726c3213194a` |
| 1218 | *Problems and solutions on quantum mechanics* · `617468452/6052` | `989a308155524a5594a2d854ceca7684e2b2d18634d7ab14b4be9e4f7beedcf3` | `fc7ba078419327c0a704c93235fb923bb9388e6e52d531cd43471b782bc10e08` |
| 1218 | *300 problems in special and general relativity* · `979409785/problem_0217` | `78d64b797f099104641c613f99134bce9cb1cf2a3f1343b4ff085cb735465088` | `de04663ace2803f51af1a14fdc6ddf648d3d237559b8b11ca80ae22ca9a38597` |
