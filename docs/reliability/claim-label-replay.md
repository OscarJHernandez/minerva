# Restated formulas in research chats

We replayed six three-turn conversations recorded on revision `31e61fdc`. The inputs to this
comparison were the original tool arguments and the original visible mathematical segments.
The candidate reran the tools and the claim checks in conversation order, with model calls
replaced by the recorded calls and replies. Delimiters were reconstructed from stored segments.
The comparison measures labelling on the same content. It cannot measure a model's willingness
to retry after a diagnostic or the correctness of a new generated answer.

| Visible formula status | Original | Replay |
|---|---:|---:|
| Linked to tool | 3 | 11 |
| Independently checked | 1 | 1 |
| Unchecked with a difference warning | 3 | 0 |
| Other unchecked | 149 | 144 |
| Total | 156 | 156 |

Three ambiguous exponentials lost false difference warnings and remain unchecked. The eight
new links cover one Passarino–Veltman coefficient, three representation decompositions, three
Sommerfeld formulas and one Bose critical temperature. The two normalized strings for the
Passarino–Veltman coefficient were already identical. The successful action had omitted that
output from the list of verified equations.

The denominator includes fragments, intermediate reasoning and premises. It is unsuitable as an
answer-accuracy metric. A Casimir without its representation can refer to multiple irreps in the
same chat. A logarithm lacking parentheses can change the scope of its argument. Both remain
unchecked. A fugacity expansion written with a different density variable and an omitted tail
requires its own evidence. A checked approximation never licenses an equality.

The automated tests cover rearrangements and deliberately changed coefficients, names, zeta
arguments, multiplicities and conjugate representations. The isolated retry test verifies that
the model sees a missing-mass diagnostic and can resubmit the user's stated mass. Private chat
text, debug reports and test account details stay outside the repository.
