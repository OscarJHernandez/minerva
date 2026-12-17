# Lie algebra representations and character tables

Two additions to the `groups` tool group. Both run in the sandbox and show a result only if checks that share no code with the proposer agree. Wording is "checked exactly" or "checked numerically", never "proved".

## Character tables (`group_theory`, actions `character_table` and `decompose`)

For a finite group of order at most 720 with at most 40 conjugacy classes: classes with representatives and sizes, exact irreducible characters (integers, or cyclotomic values written as radicals when that reading is confirmed numerically), degrees, and Frobenius-Schur indicators (real, complex, quaternionic). The Burnside-Dixon eigenproblem is solved numerically and only proposes; the values are recovered exactly as cyclotomic integers. Deciding checks: row and column orthogonality (exact), the sum of squared degrees equals |G|, the number of irreps equals the number of classes, every degree divides |G|, the regular character, the number of linear characters against SymPy's derived subgroup, and each indicator against a direct count of solutions of g^2 = e. `decompose` splits the natural, regular, conjugation or coset permutation character, or character values the user gives per class, into irreps; non-integral or negative multiplicities mean "not a character". Q8 and D4 share a character table; their indicators differ (Q8 has a quaternionic 2-dimensional irrep).

## Lie algebras (`lie_algebra`)

Algebras: su(2) to su(6), so(5) to so(11) (not so(4)), sp(4) to sp(10), or a Dynkin type A, B, C, D of rank at most 5. Irreps are named by dimension (`3`, `3bar`), Dynkin labels, `fundamental`, `adjoint`, `vector`, `symN`, `antisymN`, or a spin (`j=3/2`) for su(2). A dimension shared by several irreps (the 15 of su(3)) is refused with the Dynkin labels; a bare integer for su(2) is a dimension, so write `j=1` for spin 1.

Normalisation, stated on the card: long roots have length squared 2, C2 = (lambda, lambda + 2 rho)/2 (for su(N): tr(T^a T^b) = delta/2 in the fundamental, C2(fund) = (N^2 - 1)/(2N)), T(R) = dim(R) C2(R) / dim(g).

Actions: `irrep` (Weyl dimension, C2, T, conjugate, N-ality for su(N), weights with multiplicities) and `tensor_product` (two or three factors, with multiplicities). Branching rules are not implemented.

Proposers: the Weyl dimension formula and Casimir, and the Klimyk (Racah-Speiser) rule for products. Checks that do not use them: Freudenthal's recursion gives each irrep's weight multiset, whose size must equal the Weyl dimension; the weights of the product (exact convolution of the factors') must equal the sum of the constituents' weights, which a wrong multiplicity cannot satisfy; the Weyl character formula (a sum over the Weyl group) at random torus points must give chi(product) = sum m chi(constituent); the Casimir must equal the one read from the weights (dim C2 = dim g T, T = sum m (mu, mu) / (2 rank)); and T of a product obeys d1 T2 + d2 T1 and the sum over the constituents. Wrong twins (a wrong multiplicity, a Casimir off by a factor 2) are in `packages/engine/tests/test_lie_algebra.py`.

Caps (`resource_limit`): factor dimension 3000, product dimension 20000, 2 million weight pairs. Exceptional algebras are `unsupported`.
