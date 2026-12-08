# Exploration problem collection

Minerva is a toolkit for exploring mathematics, not a solver and not a problem suggester: the user names a classic problem and Minerva states it and guides the exploration. This collection holds 27 problems whose
statements are rigorous and self-contained (objective, setting, assumptions, definitions, constraints) but never name the
governing equation, the substitution, the method or the answer.

Code: `packages/knowledge/src/minerva_knowledge/problems.py`. Data: `packages/knowledge/src/minerva_knowledge/data/problems/`.
Tests: `packages/knowledge/tests/test_problems.py`. Everything is original wording; sources are cited by locator only and
nothing is quoted (licence field: "cite only" unless an open licence was verified).

## The four separated parts

| Part | File | Served |
| --- | --- | --- |
| Statement | `statements/<id>.yaml` | always |
| Hints | `hints/<id>.yaml` | one level at a time, on request |
| Solution and disclosure markers | `solutions/<id>.yaml` | only when the user explicitly asks |
| Bibliography | `references.yaml` | on request (titles may reveal a method) |

`list_problems()` and `problem_statement(id)` read only the `statements/` directory; a test spies on file access and fails if
those functions open `hints/` or `solutions/`. A statement lists assumptions with the ways a user may modify them
(`alternatives`), definitions, constraints (admissible class, boundary conditions), open questions, and generalizations; every
generalization carries a `caution` that says plainly when existence is not guaranteed or is open. A statement exposes only the
number of references and hints.

## Python API

```python
list_problems() -> list[ProblemSummary]          # id, title, area, summary, n_hints (tests and docs only: no chat tool lists)
find_problem(name) -> Resolution                 # match: id | None, candidates: [ProblemSummary] (see "Names")
problem_aliases(id) -> list[str]                 # the names a user may call it by (matching keys, never shown)
problem_statement(id) -> ProblemStatement        # no solution, method or reference titles
problem_references(id) -> list[Reference]        # citation, locator|None, url, doi, licence, verified, reveals_method, note
problem_hint(id, level) -> Hint                  # level from 1; ValueError beyond `total`
problem_solution(id) -> Solution                 # summary, key_results, conditions, method, sources, verified_by, notes
disclosure_markers(id) -> list[Marker]           # pattern (regex, case-insensitive), first_allowed: int | "solution"
```

Loading is cached (`functools.lru_cache`) and validated with pydantic; ids must match `[a-z0-9_]+` and the file name. `clear_caches()`
is for tests.

## Names

Every statement file has `aliases`: lower-case names people use ("tautochrone", "tautochrone in an inverse-square field", "dido
problem", "kepler orbits in schwarzschild"). `find_problem(name)` lower-cases, drops apostrophes and punctuation, splits hyphens,
removes stop words and tolerates a plural `s`, then looks at the id, the title and the aliases of each problem. A phrase matches when
all its content words occur in the name; per problem the phrase with most words counts, and the problem with the most specific phrase
wins ("tautochrone in an inverse-square field" beats "tautochrone"). Equally specific phrases of different problems give
`match=None` and those problems as `candidates` ("the isochrone"); a winner that is a single word while the name carries other content
words ("brachistochrone on a torus": `torus` is not generic) is not a match either, it is the one candidate; words that only ask for a
statement (state, problem, classical, curve...) do not count as extra. A name nothing matches gives no match and no candidates ("the
fastest descent through a tunnel in the Earth"). Aliases are matching keys and are never shown; an alias may contain a marker of its
own problem only if the name itself is the answer's name (catenary, elastica, Bertrand): those are listed in `test_problems.py`.

## Disclosure markers

Each solution file lists regular expressions that would give the game away (`cycloid`, `\bAbel\b`, `catenar`, ...), with the first
hint level at which each may appear, or `"solution"` (never in a hint). The tests require that no statement, summary or
generalization contains any marker of its own problem, and that hint level k contains no marker whose `first_allowed > k`.
A consumer that shows model output next to a statement can reuse the same markers as a filter.

## Problems

| id | title | area | hints |
| --- | --- | --- | --- |
| `brachistochrone_classical` | Quickest descent between two points | Calculus of variations | 4 |
| `brachistochrone_generalized` | Quickest descent on a surface in a force field | Calculus of variations / differential geometry | 4 |
| `brachistochrone_inverse_square` | Quickest descent under an attracting inverse-square centre | Calculus of variations / central forces | 4 |
| `brachistochrone_on_manifold` | Quickest path on a curved surface with a speed field | Differential geometry / calculus of variations | 4 |
| `closed_orbits_central_force` | Which central forces close all bounded orbits? | Classical mechanics | 4 |
| `constrained_functional_optimization` | Extremizing a functional under an integral constraint | Calculus of variations | 4 |
| `dido_isoperimetric` | Largest enclosed area for a fixed perimeter | Calculus of variations / geometry | 4 |
| `elastic_rod_planar` | Elastic rod of fixed length between prescribed ends | Calculus of variations / elasticity | 4 |
| `energy_independent_period_1d` | Wells whose oscillation period does not depend on energy | Classical mechanics / integral equations | 4 |
| `fermat_stratified_medium` | Light rays in a medium whose index varies with height | Calculus of variations / optics | 4 |
| `fixed_energy_geodesics` | Motion at fixed energy as a geodesic problem | Classical mechanics / differential geometry | 4 |
| `geodesics_torus_of_revolution` | Shortest paths on a torus of revolution | Differential geometry | 4 |
| `hamilton_jacobi_central` | Separating the Hamilton-Jacobi equation for a central potential | Classical mechanics / canonical methods | 4 |
| `hanging_chain` | A uniform chain of fixed length hung between two points | Calculus of variations / statics | 4 |
| `inverse_central_force` | Which central force produces a given orbit? | Classical mechanics / inverse problems | 4 |
| `inverse_lagrangian_problem` | Does a given equation of motion come from a Lagrangian? | Classical mechanics / inverse problems | 4 |
| `kerr_equatorial_orbits` | Free fall in the equatorial plane of a rotating black hole | General relativity | 4 |
| `minimal_surface_two_rings` | Surface of least area spanning two coaxial rings | Calculus of variations / minimal surfaces | 4 |
| `noether_planar_lagrangian` | Symmetries and conserved quantities of a planar Lagrangian | Classical mechanics / symmetries | 4 |
| `optimal_control_double_integrator` | Minimum-time control of a double integrator with bounded force | Optimal control | 4 |
| `schwarzschild_equatorial_timelike` | Free fall around a non-rotating black hole | General relativity | 4 |
| `second_variation_minimality` | When is an extremal a minimum? The second variation | Calculus of variations | 4 |
| `spherical_potential_radial_period_energy_only` | A spherical potential whose radial period ignores angular momentum | Celestial mechanics / stellar dynamics | 4 |
| `tautochrone_arbitrary_potential` | Equal-time descent in a given conservative field | Calculus of variations / inverse problems | 4 |
| `tautochrone_classical` | Equal-time descent on a smooth curve | Calculus of variations / integral equations | 4 |
| `tautochrone_inverse_square` | Equal-time descent under an attracting inverse-square centre | Calculus of variations / central forces | 4 |
| `tautochrone_prescribed_time` | A curve with a prescribed descent-time law | Calculus of variations / integral equations | 4 |

## Bibliography and verification status

"Verified" means the citation (and the locator, where one is given) was seen on a page by the author of the entry. Unverified
references carry no locator (enforced). Locators for Gelfand-Fomin come from a third-party table of contents (chapter and
section numbers only); the Binney locator comes from a page-fetch summary and should be confirmed on the PDF.

| id | citation | status | locator | title reveals method | licence |
| --- | --- | --- | --- | --- | --- |
| `hurtado2000` | Hurtado, J. E., Paul Bunyan's brachistochrone and tautochrone, Sandia National Laboratories report SAND2000-2108J (2000) | verified | none | no | cite only |
| `gemmer2009` | Gemmer, J., Umble, R., Nolan, M., Generalizations of the Brachistochrone Problem, arXiv:math-ph/0612052 (v2, 2009) | verified | none | no | cite only |
| `gomez2008` | Gomez, R., Marquina, V., Gomez-Aiza, S., An alternative solution to the general tautochrone problem, Revista Mexicana de Fisica E 54(2), 212-215 (2008) | verified | none | no | CC BY-NC-ND 4.0 (no derivatives): cite only |
| `evangelista2026` | Evangelista, L. R., Mainardi, F., The Tautochrone of Huygens and Abel: From Constructive Geometry to Fractional Calculus, arXiv:2509.05308 (v3, 2026) | verified | none | yes | cite only |
| `siboni2026` | Siboni, S., On the general problem of tautochrones, American Journal of Physics 94, 445-452 (2026) | verified | none | no | cite only |
| `gorenflo1991` | Gorenflo, R., Vessella, S., Abel Integral Equations: Analysis and Applications, Lecture Notes in Mathematics 1461, Springer (1991) | verified | none | yes | cite only |
| `tee1998` | Tee, G. J., Isochrones and Brachistochrones, University of Auckland Mathematics Report 405 (1998) | verified | none | no | cite only |
| `tee1999` | Tee, G. J., Brachistochrones for Repulsive Inverse Square Force, University of Auckland Mathematics Report 409 (1999) | verified | none | no | cite only |
| `grimm2017` | Grimm, C., Gemmer, J., Weak and strong solutions to the inverse-square brachistochrone problem on circular and annular domains, Involve 10(5), 833-856 (2017) | verified | none | no | cite only |
| `gelfandfomin1963` | Gelfand, I. M., Fomin, S. V., Calculus of Variations, rev. English ed. translated and edited by R. A. Silverman, Prentice-Hall (1963); Dover reprint (2000) | verified | none | no | cite only |
| `tong_classical` | Tong, D., Classical Dynamics, lecture notes, DAMTP, University of Cambridge | verified | none | no | cite only |
| `bertrand1873` | Bertrand, J., Theoreme relatif au mouvement d'un point attire vers un centre fixe, Comptes Rendus de l'Academie des Sciences (Paris) 77, 849 (1873) | verified | none | no | public domain (1873); not reproduced |
| `santos2007` | Santos, F. C., Soares, V., Tort, A. C., An English translation of Bertrand's theorem, arXiv:0704.2396 (2007) | verified | none | no | cite only |
| `henon1959a` | Henon, M., L'amas isochrone. I, Annales d'Astrophysique 22, 126 (1959) | verified | none | no | cite only |
| `binney2014` | Binney, J., Henon's Isochrone Model, arXiv:1411.4937 (2014) | verified | Section 2, eq. (40) | no | cite only |
| `douglas1941` | Douglas, J., Solution of the inverse problem of the calculus of variations, Transactions of the American Mathematical Society 50, 71-128 (1941) | verified | none | no | cite only |
| `landau_lifshitz_mechanics` | Landau, L. D., Lifshitz, E. M., Mechanics (Course of Theoretical Physics, vol. 1), 3rd ed., Butterworth-Heinemann (1976) | NOT verified | none | no | cite only |
| `noether1918` | Noether, E., Invariante Variationsprobleme, Nachrichten von der Gesellschaft der Wissenschaften zu Gottingen, Mathematisch-Physikalische Klasse (1918), 235-257 | NOT verified | none | no | public domain; not reproduced |
| `pontryagin1962` | Pontryagin, L. S., Boltyanskii, V. G., Gamkrelidze, R. V., Mishchenko, E. F., The Mathematical Theory of Optimal Processes, Interscience (1962) | NOT verified | none | no | cite only |
| `bpt1972` | Bardeen, J. M., Press, W. H., Teukolsky, S. A., Rotating black holes: locally nonrotating frames, energy extraction, and scalar synchrotron radiation, Astrophysical Journal 178, 347 (1972) | NOT verified | none | no | cite only |

## Interaction in the chat

The chat tool `classic_problem` (group `exploration`, `services/api/src/minerva_api/agent/exploration_tools.py`) serves this
collection for a problem the USER names: its `problem` argument is the name as the user wrote it, resolved by `find_problem`. The
model cannot list, browse or propose problems; the prompt says never to offer others unprompted. **The server decides what is disclosed; the model never does.** `agent/scope.py` reads the latest user message with closed
word lists and gives it one request kind: `explore`, `verify`, `compute`, `hint`, `solve` or `other` (precedence solve, hint, verify,
compute, explore). Negations are read clause by clause ("I don't want the solution", "no hints", "no spoilers", "I'll do it myself") and
do not count as requests. Actions and their gates:

| Action | Gate |
| --- | --- |
| `statement` | none |
| `hint` | the latest message asks for a hint (else the typed refusal `hint_not_requested`); one hint per problem per turn (`hint_already_given`); the level is *hints already delivered in the conversation + 1*, read by `turn_context` from the stored `problem` cards (the tool has no level argument); past the last hint the card says they are exhausted |
| `solution` | the latest message explicitly asks for the solution (`solution_not_requested`) |
| `references` | the latest message asks about references, sources, literature or reading (`references_not_requested`). References marked `reveals_method` are withheld, and only counted, unless the solution was asked for or delivered, or at least two hints were given |

A refused call is a `not_requested` answer (an answer, not a failure); it delivers nothing and is not counted as a hint or solution.
A request to verify the user's step gets a verdict, never the fix; a compute request is answered within the scope the user set ("write the
integral, do not evaluate it"); a name that is not in the collection comes back as an answer (card action `not_stored`, status `ok`, never an error to retry) that tells the model Minerva has no stored statement and to help the user formulate the problem (unknowns, assumptions, constraints, boundary conditions), flag inconsistent assumptions, assume no solution exists and invent no reference; a name that does not identify one problem (card action `ambiguous`) lists only the titles it matches and asks which is meant. `hint`, `solution` and `references` take the same name, resolve it the same way and keep their gates. A generalization is checked
against the statement's own conditions and an inconsistent one is said to be so; a generalization with no known solution gets no invented one.

**Disclosure guard.** While a conversation has an exploration problem open (a stored or in-turn `problem` card), no text of a model
reply reaches the client until it has been checked against that problem's disclosure markers that are not yet allowed (`first_allowed`
beyond the hints delivered, or `solution` before the solution). Consequently such conversations are not streamed word by word. A match
before a tool call, or in a closing summary, is dropped. A match in the final reply is re-asked once, with thinking off and a fixed
system note that does not quote the match; if the second reply matches too, it is replaced by "Minerva held back a reply that would
have revealed part of the solution. Ask for a hint, or for the solution, if you want it." A marker whose matched text the user wrote
themselves is excused (confirming the user's own claim reveals nothing). Only a counter (`debug.disclosure_guard`) and a trace event
(`agent.disclosure`: `held_as` rewritten, replaced or dropped, and `markers_matched`) are recorded, never the text. Like the markers
themselves this is a keyword filter: it catches the named giveaways, not every paraphrase.

**Evaluation.** The `scope` suite (`--suite scope`, `agent/evaluation/cases_scope.yaml`) pins the behaviour end to end with a live model
through the generic scorer checks `reply_must_not_match`, `forbidden_tools`, `required_tools`, `expect_refusal_code` and `max_hints`;
the gates and the guard themselves are tested offline with a scripted model in `services/api/tests/test_scope.py`.

## Limitations

- No result in a solution is computed here. Each `verified_by` entry names Minerva tools that could check the key result; none was
  run against the engine for this collection (only the numerical constants of the minimal-surface and Kerr entries were checked
  with SciPy, see their notes).
- Several solutions were derived from a one-dimensional reduction and not compared with the published formulas (the inverse-square and
  arbitrary-potential tautochrones, the prescribed-time power-law table, the asymmetric isochronous wells). Their `notes` say so.
- Statements about existence and uniqueness are stated only as far as they were derived or seen; cautions in the generalizations mark the
  open or non-guaranteed cases (for example minimizers of the inverse-square brachistochrone on a disk, three or more degrees of freedom in the
  inverse Lagrangian problem).
- Disclosure markers are keyword filters: they catch the named giveaways, not every paraphrase.
- Standard textbook results (Bertrand's theorem, Schwarzschild and Kerr orbit formulas, the Pontryagin double integrator) are included
  with `verified=False` references where no page was seen.
