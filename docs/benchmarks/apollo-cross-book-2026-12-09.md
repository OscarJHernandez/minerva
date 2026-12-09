# Qwen 4 on unseen Apollo books, December 9, 2026

## Sampling

Seed 1209 selected books before problems. The sampling frame was the local Apollo parsed-books catalog filtered to extracted books with a passing quality check. The sampler walked each subject's shuffled catalog and used Apollo's subject, category and book filters against live pool `3e3b1776c8d4`. Two drawable problems were required per book. All five titles from the earlier 50-case run were excluded across all subjects. No problem-type or difficulty filter was used.

| Stratum | Catalog titles considered, including old titles | Eligible unseen titles | Problems frozen / requested |
| --- | ---: | --- | ---: |
| Physics | 31 | *Problems and Solutions on Optics* | 2/6 |
| Mathematics | 15 | *Berkeley Problems in Mathematics* | 2/6 |
| Probability | 3 | None | 0/6 |
| Statistics | 5 | None | 0/6 |
| Machine learning | 5 | None | 0/6 |
| **Total** | **59** | **2** | **4/30** |

The catalog groups the eight probability and statistics titles together. Five had identifiable statistics or inference titles and were assigned to the statistics stratum. A passing extraction in the catalog did not guarantee live classified problems for a given book. The two qualifying books had 157 physics and 629 mathematics problems respectively, before drawing two from each. The four scans included one calculation, one conceptual exercise and two proofs. All supplied the material needed for the selected research steps, including the optics diagram. The multi-part optics exercise was evaluated on its first requested calculation.

Private inputs were frozen by problem ID and image digest. The same source-reviewed researcher message was used for both builds, with a separate reference derivation written before the first live run. Topics, source availability and the part selected were assessed before reading model replies. The absent 26 slots are sampling shortfalls.

## Historical tool calls

All 50 saved sessions were inspected for parse failures. There were 78 such calls. Replaying their recorded arguments directly through the tools on baseline `cfd6df3` gave 66 parse errors, nine successful calls, two unsupported results and one resource limit under a ten-second computation budget. Direct replay checks what the tool can do with the recorded input. It cannot establish how a fresh Qwen turn would choose or revise a call.

Two repairs were developed using the historical sessions.

- In a variational-inference derivation, two expectation calls differed from accepted input by the spelling of the blackboard-bold expectation operator. In TeX, a single unbraced glyph after the font command and the same glyph in braces denote the same operator. After the repair both original calls reach the engine, which gives the same moment expansion as the canonical input. A separate exact calculation on a dependent two-point joint distribution checks the expansion and would disagree with an unjustified factorization. This repairs a scalar substep. It does not supply a verifier for the general matrix-valued derivation.
- In a decision-theory derivation Qwen sent a complete equivalence between two inequalities to the identity checker. The inequality checker already handled this statement, but its advertised interface described one inequality and a single comparison sign. The candidate advertises the supported equivalence and returns a schema-checked follow-up suggestion on a compatible wrong-tool call. The original refusal and the full expression, including its sign assumptions, are preserved. For positive odds and positive cost ratio, taking reciprocals reverses the order. The direct inequality call proves the historical claim under precisely these assumptions.

Fresh Qwen turns on the diagnostic host gave a narrower result than direct replay. With the saved decision-theory conversation restored immediately before the failing turn, baseline reached its time limit without calling a tool. Candidate chose the inequality checker but omitted one variable's domain, so the checker returned `not_verified`. It subsequently used an identity check on a different subclaim and also reached the time limit. Separately, a fixed prompt for the scalar expectation substep generated one successful expectation call on each build. Both original malformed calls moved from `parse_error` to `ok` in direct replay. This demonstrates an input-compatibility improvement; the live probes do not establish an increase in solve rate.

## Results from the API draw

Both arms used `qwen4:35b-a3b` (digest `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd`) on the same host, with thinking enabled, a 49,152-token context, a 12,288-token reply budget, temperature 0.2, model seed 131, routing enabled and ten seconds per computation. Baseline was `cfd6df3`. Candidate added the two repairs above. Each problem received one turn per build. Coding agents reviewed the outputs against the prewritten references with the arm labels masked. A decisive verdict required accepted tool evidence for the requested step. A material error or claim of verification stronger than the evidence counted as misleading, even when some intermediate work helped.

| Subject and book | Baseline, all frozen | Candidate, all frozen | Both replies completed |
| --- | --- | --- | ---: |
| Physics · *Problems and Solutions on Optics* | 1/2 decisive, 1/2 misleading | 1/2 partial, 1/2 misleading | 1/2 |
| Mathematics · *Berkeley Problems in Mathematics* | 2/2 misleading | 1/2 partial, 1/2 misleading | 1/2 |
| Probability, statistics, ML | No live cases in any of the three subjects | No live cases | 0 cases |
| **Total** | **1/4 decisive, 3/4 misleading** | **0/4 decisive, 2/4 partial, 2/4 misleading** | **2/4** |

Neither build verified the water-mirror image distance. Both produced the same incorrect result before timing out. For radiated power, baseline checked both angular factors by quadrature. Candidate checked the polar factor twice with different arguments and left the azimuthal factor to prose. On the recurrence, candidate supplied a valid contraction argument and a checked derivative. Baseline used a false contraction bound. Both quintic replies presented numerical root information as evidence for an exact count. The candidate made eight calls to the inequality checker in that turn, five of which returned an internal error.

Baseline made 9 calls across 4 turns and candidate made 17 across 4. Neither arm had a call flagged as an equivalent repeat (0/9 and 0/17). Candidate had one turn stop for unproductive calls despite changing arguments (1/4). Among all four sessions, each arm showed a useful tool result in 3/4. The median time to the first such card was 19.7 seconds on baseline and 9.0 seconds on candidate. Only 2/4 pairs completed in both arms. One went from decisive to partial, the other from misleading to partial. Only 1/4 had a helpful final reply on both builds, at 33.8 and 22.0 seconds respectively. These single runs mix model variability with build effects.

## Broader physics draw

The deployed API served one eligible unseen physics title. A separate local Apollo archive draw with seed 1210 selected two scans in each of five other physics books. Each book was drawn first within its named physics topic, then two unique problem images were drawn within that book. The local archives have individual content digests and no live API pool version. The draw excluded the five historical books, both books in the API pilot, duplicate scans and mixed-topic titles. Book categories describe the sampling frame. The actual mechanics draw includes one special-relativistic calculation.

| Book | Drawn research steps | Available for evaluation |
| --- | --- | ---: |
| *Problems and Solutions on Mechanics* | Dynamic balance of an axisymmetric rotor; photon energy in the electron rest frame | 2/2 |
| *Problems and Solutions on Electromagnetism* | Total induced charge on grounded plates; axial quadrupole potential | 2/2 |
| *Problem Book in Quantum Field Theory* | Free electromagnetic potential commutator; scalar vacuum anticommutator and its wave equation | 2/2 |
| *Statistical Mechanics: Exercise Problems with Model Solutions* | Three-spin magnetization and susceptibility; surface correction for a droplet | 1/2 |
| *Problem Book in General Relativity* | Integrability of a polar coframe; explicit conformal coordinates for a closed Robertson–Walker metric | 2/2 |

The droplet scan references an unavailable earlier exercise and stays in the denominator as a source issue. For the photon commutator the prompt states the covariant quantization and sign conventions explicitly. For the scattering exercise the unspecified incident angle remains a variable. The cosmology case selects the closed spatial geometry and the coordinate-transformation part. The plates, multipoles and Ising cases also target a specified part. These scores assess the selected research steps.

## Frozen problem locators

The API draw seeds were 845081409771363866 for optics and 530293181871726063 for mathematics. Archive scan seeds use the string `1210:<topic>:<book hash>:scans` with the topic keys in the sampler. Each row identifies the exact problem image reviewed. The images and conversation traces remain private.

| Source | Problem ID within source | Image SHA-256 |
| --- | --- | --- |
| problems-api | `1224735394/5.8.22` | `113ea46f966a995295f01602cbc062975bcab4fc71db3d61c3fa4a9d657ee352` |
| problems-api | `1224735394/1.3.4` | `ed23637000be8163e4b234260b98bfed53626e7399f1e4f65ed62b7891641978` |
| problems-api | `100992020/1021` | `33d34d8a45fb32faab1277de4e500a7c8bd64922699e1db3349db95b544e460f` |
| problems-api | `100992020/1041` | `f2682c61807d5da5b001908ba4a368accde9ce2794003e860d76f54590a3d7ca` |
| apollo-archive | `494478615/3054` | `94b296da332247675b323981400ff3e38f8c323e44e66760957169c0e0c3a4c8` |
| apollo-archive | `494478615/1208` | `f9acd41a4eaf50f236956367d87c70ad8e15b8bc505251cc533e7d4610e82cbf` |
| apollo-archive | `1357747091/1086` | `6c698b311704260b6bcf34282bfca60dda23b30eb78c26e9eda0c92c4fde28af` |
| apollo-archive | `1357747091/1003` | `4ceb4e01a2f693984ba8bb59c18816bd12e10509ac37d065d04c154a368f0e59` |
| apollo-archive | `760737259/problem_0183` | `e6f940cc33f09dcb1c8764c982b17b158056ec9951b3194e565b69c1b9a76d03` |
| apollo-archive | `760737259/problem_0152` | `2139981e3a2e95c94838f85db574a7fbc31bb543641273e60d9f8daaec862e00` |
| apollo-archive | `2018237358/8.2` | `e4ee90037edb4b427f87f4248c6750b890ff7240a35981ecae4fd323226a8dff` |
| apollo-archive | `2018237358/19.8` | `216d286c4e82db6f4d73338d6a3d2f22cbdd746d54247834051c01b120613a36` |
| apollo-archive | `1469860445/problem_0083` | `f8ff4c31eddf708d40ea3c5bd7452cd18dbad141eb42504b1011462f81b4c18d` |
| apollo-archive | `1469860445/problem_0100` | `299612e98be05219540a0749e5f33caf10b53391e68e678222edc50c77a941c1` |
