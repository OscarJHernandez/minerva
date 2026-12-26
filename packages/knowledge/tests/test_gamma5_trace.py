"""The sign of the four-gamma trace with gamma5, against explicit Dirac matrices (the entry is `stated`)."""

from itertools import product

import numpy as np
from minerva_knowledge import KnowledgeBase
from sympy import LeviCivita

I2, Z2 = np.eye(2), np.zeros((2, 2))
PAULI = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
# Dirac representation, upper indices, signature (+,-,-,-).
GAMMA = [np.block([[I2, Z2], [Z2, -I2]]), *(np.block([[Z2, s], [-s, Z2]]) for s in PAULI)]
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]


def test_the_stated_sign_holds_for_every_component(kb: KnowledgeBase) -> None:
    entry = kb.get("qft.gamma5_trace")
    assert entry is not None
    assert entry.statement_latex.endswith(r"= -4\mathrm{i}\,\epsilon^{\mu\nu\rho\sigma}")
    assert "ε^{0123} = +1" in entry.validity
    for m, n, r, s in product(range(4), repeat=4):
        trace = np.trace(GAMMA5 @ GAMMA[m] @ GAMMA[n] @ GAMMA[r] @ GAMMA[s])
        assert abs(trace - (-4j) * int(LeviCivita(m, n, r, s))) < 1e-12, (m, n, r, s)
