# Restated formulas in research chats

We replayed six three-turn conversations recorded on revision `31e61fdc`. The inputs to this
comparison were the original tool arguments and the original visible mathematical segments.
The candidate reran the tools and the claim checks in conversation order, with model calls
replaced by the recorded calls and replies. Delimiters were reconstructed from stored segments.
The comparison measures labelling on the same content. It cannot measure a model's willingness
to retry after a diagnostic or the correctness of a new generated answer.

| Visible formula status | Original | Label fixes at `95ef1ead` | With lowercase `e` reserved |
|---|---:|---:|---:|
| Linked to tool | 3 | 11 | 15 |
| Independently checked | 1 | 1 | 1 |
| Unchecked with a difference warning | 3 | 0 | 0 |
| Other unchecked | 149 | 144 | 140 |
| Total | 156 | 156 | 156 |

The label fixes removed three false difference warnings. The eight
new links cover one Passarino–Veltman coefficient, three representation decompositions, three
Sommerfeld formulas and one Bose critical temperature. The two normalized strings for the
Passarino–Veltman coefficient were already identical. The successful action had omitted that
output from the list of verified equations.

Reserving lowercase `e` for Euler's number linked four more thermodynamic formulas, including
the three that originally had warnings. The parser now reads `e^x` as `exp(x)` in both text
and LaTeX. A researcher using `e` for charge or eccentricity must rename that variable, including
in earlier work they want to recompute. Indexed `e_1` remains a symbol.

We also ran six fresh three-turn Qwen 4 35B-A3B conversations before reserving `e`.
The run used seed 1219, a 49,152-token context and a 12,288-token generation limit.
All 18 turns eventually completed, including retries after model errors. Haiku supplied
follow-up questions and reviewed the visible responses. We replayed the same calls and
replies after reserving `e`. Of 151 formula segments, links rose from 14 to 18, independently
checked segments stayed at four and unchecked segments fell from 133 to 129. All four
additional links were in the same statistical mechanics conversation. These are repeated
examples of one notation issue. They do not establish an improvement across subjects.

The denominator includes fragments, intermediate reasoning and premises. It is unsuitable as an
answer-accuracy metric. A Casimir without its representation can refer to multiple irreps in the
same chat. A logarithm lacking parentheses can change the scope of its argument. Both remain
unchecked. A fugacity expansion written with a different density variable and an omitted tail
requires its own evidence. A checked approximation never licenses an equality.

The automated tests cover rearrangements and deliberately changed coefficients, names, zeta
arguments, multiplicities and conjugate representations. The isolated retry test verifies that
the model sees a missing-mass diagnostic and can resubmit the user's stated mass. Private chat
text, debug reports and test account details stay outside the repository.
