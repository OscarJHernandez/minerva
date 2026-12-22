# Trying a path in a Lagrangian or a Hamiltonian

`check_trajectory` (engine package `trajectory/`, chat tool in the group `trajectory`, `POST /v1/compute/trajectory`)
puts paths the user proposes into a Lagrangian or a Hamiltonian and reports what follows. It never proposes a path.

Questions it answers:

- "I try x(t) = A cos(ωt) in this Lagrangian. Does it work?"
- "Do q(t) and p(t) satisfy Hamilton's equations?"
- "Compare the action of these paths between t = 0 and t = 1."

Paths have two other homes. The [`variation`](variational-calculus.md) tool takes a general functional and its
boundary terms. `curve_motion` times a mass released from rest on a curve in space, which is the setting of the
brachistochrone and the tautochrone; its `mass` argument divides a potential energy such as `m g y` by the mass.

## What the user gives

| Argument | Meaning |
| --- | --- |
| `lagrangian` or `hamiltonian` | Exactly one, as an expression |
| `coordinates` | One to four |
| `momenta` | Required for a Hamiltonian, in the order of the coordinates. If they are missing, the refusal suggests names found in H and the user confirms them |
| `paths` | One to six. `q` maps every coordinate to a function of time, `p` every momentum. Pieces and corners are read |
| `lower`, `upper` | Start and end time. Both are needed for the action |
| `values` | Numbers for the constants |
| `reference` | Compare with a true motion between the same ends, found numerically. Used only when the user asks |

A Hamiltonian path given without momenta gets them from `q' = ∂H/∂p`, and the result says so; of several solutions
the real one is used only if it is the only real one along the path, otherwise the momentum is asked for. No constant, time or
momentum has a default. In the chat, whatever no message of the user states is labelled as assumed by the assistant.

## What is reported, and how it is checked

- **Equations of motion.** The remainder of each Euler–Lagrange or Hamilton equation along the path, with a verdict
  for each. The exact substitution is compared with central differences of the original L or H along the path. A
  remainder is called exactly zero only when it cancels symbolically. When a remainder vanishes for a condition on
  the constants, such as `k - m ω² = 0`, that condition is listed.
- **Energy.** The energy (or H) along the path, and whether it changes with time.
- **Action.** Between the two times, by two independent quadratures, and as a formula when one is found and agrees.
- **Comparison.** The actions of the paths the user gave, side by side. Paths with different ends are not compared
  with each other, and the result says so.
- **The numerical motion.** A solution of the boundary-value problem, confirmed by integrating the equations of motion.
  It is one motion between those ends. There may be others.

A solution of the equations makes the action stationary among paths with the same ends. That need not be its smallest
value, and no result calls it a minimum.

## Limits

- At most four coordinates and six paths. L must depend on the coordinates, velocities and time only.
- A path with pieces or corners needs both times and a number for every constant. It is checked on each smooth piece,
  and the equations fail at a corner where a momentum jumps. A path that is not continuous is not a motion, and no
  action is given for it. Only the momenta of a Hamiltonian system may jump: the action is then taken piece by piece.
- When the numbers of the system are given, they decide: a statement that holds at them only is worded so.
- Constants with no declared sign are treated as positive where a root would otherwise be complex, and the row
  states this.
- The checks are numerical unless a row says exactly zero. An action is called infinite only when the measured growth
  shows it.
