"""How an input was read, and why it could not be: typed records shared by every operation.

Nothing here holds a mathematical result. A `Normalization` says that a spelling was read as another
(`Xdot` as the velocity of `X`), so the reading is shown instead of silent; an `InputDiagnostic` says what
could not be read in a closed vocabulary (`InputCode`) plus the user's own names and the spellings that would
work, so code can act on it without parsing prose. `symbols` and `suggestions` are the user's names: they
belong in the user's own card and stored message, never in a log line (only the `code` is logged).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class InputCode(StrEnum):
    """Why an input could not be interpreted. Lower snake case: the code is also a log `reason_code`."""

    UNRECOGNIZED_DERIVATIVE = "unrecognized_derivative"
    AMBIGUOUS_DERIVATIVE = "ambiguous_derivative"
    MIXED_DERIVATIVE_SPELLINGS = "mixed_derivative_spellings"
    UNDECLARED_DEPENDENT = "undeclared_dependent"
    DECLARED_NAME_ABSENT = "declared_name_absent"
    ACCELERATION_IN_INPUT = "acceleration_in_input"
    TEXT_SYNTAX_IN_LATEX = "text_syntax_in_latex"
    LATEX_IN_TEXT = "latex_in_text"
    EQUATION_NOT_EXPRESSION = "equation_not_expression"
    UNKNOWN_COMMAND = "unknown_command"
    RESERVED_NAME = "reserved_name"
    UNBALANCED = "unbalanced"
    AMBIGUOUS_NOTATION = "ambiguous_notation"
    INPUT_TOO_LARGE = "input_too_large"
    LDA_SHAPE_MISMATCH = "lda_shape_mismatch"
    HYPOTHESIS_PREMISES = "hypothesis_premises_missing"
    HYPOTHESIS_INPUT = "hypothesis_input_invalid"
    LDA_INDEX_INVALID = "lda_index_invalid"
    LDA_PRIOR_INVALID = "lda_prior_invalid"
    SYNTAX = "syntax"
    # Text syntax with a product written by juxtaposition (`2M`, `m1 (x+1)`, `a b`) or square brackets used for
    # grouping: refused (never read as a product), with every spot and its explicit form (`textparse.py`).
    IMPLICIT_MULTIPLICATION = "implicit_multiplication"
    DEPENDENT_ARGUMENT_NOT_VARIABLE = "dependent_argument_not_variable"
    DERIVATIVE_OF_EXPRESSION = "derivative_of_expression"
    TOTAL_DERIVATIVE_REQUESTED = "total_derivative_requested"
    # `time_derivative` of an expression that is not a function of the motion as written (bare names such
    # as constants of motion a tool found earlier), and the refusals of a definition for such a name.
    NO_DYNAMIC_DEPENDENCE = "no_dynamic_dependence"
    UNSUPPORTED_DEFINITION = "unsupported_definition"
    AMBIGUOUS_CONSTANT = "ambiguous_constant"
    CONSTANT_NOT_VERIFIED = "constant_not_verified"
    # The discovery of conserved quantities supports at most `flow.MAX_COORDINATES` coordinates.
    TOO_MANY_COORDINATES = "too_many_coordinates"
    # The exploration problem collection is shown as the user asks (`agent/scope.py`): a hint only when the latest
    # message asks for one (one per message), the solution only when it is explicitly requested, references only
    # when asked about. The server decides; the model has no argument that raises a level or reveals anything.
    HINT_NOT_REQUESTED = "hint_not_requested"
    HINT_ALREADY_GIVEN = "hint_already_given"
    SOLUTION_NOT_REQUESTED = "solution_not_requested"
    REFERENCES_NOT_REQUESTED = "references_not_requested"
    # A numbered equation (`@eN`) of one kind sent where the tool reads the other: a relation where it reads an
    # expression, or an expression where it needs an equation. Refused, never rewritten or split.
    EQUATION_REFERENCE_NOT_EXPRESSION = "equation_reference_not_expression"
    EXPRESSION_REFERENCE_NOT_EQUATION = "expression_reference_not_equation"
    # The `time` symbol of a mechanics tool is also the name of a coordinate (or momentum): nothing is
    # renamed; the diagnostic lists free names (`notation/time_symbol.py`).
    TIME_SYMBOL_IS_COORDINATE = "time_symbol_is_coordinate"
    # `check_units` was given a quantity kind that is not in the table of kinds. Nothing is guessed: the two ways
    # out are a unit, or the name listed under `unknown` (to have its dimension found).
    UNKNOWN_QUANTITY_KIND = "unknown_quantity_kind"
    # Routh reduction holds the momentum of a cyclic coordinate `c` fixed as the symbol `p_{c}`; a Lagrangian
    # that already uses that name for something else is refused, never renamed (`routh.py`).
    MOMENTUM_SYMBOL_CLASH = "momentum_symbol_clash"
    # `effective_potential`: a restriction to a plane (`theta = pi/2`) is refused unless the restricted motion is
    # shown to solve the equation of the fixed coordinate (computation, never an assumption); and the
    # normalisation `g(v, v) = kappa` is the user's number, refused when it cannot be read as one.
    RESTRICTION_NOT_CONSISTENT = "restriction_not_consistent"
    NORMALISATION_UNREADABLE = "normalisation_unreadable"
    # `solve_recurrence`: the named sequence must appear in the recurrence only as subscripted terms
    # (`P_{m+1}`) of the named index; a condition must read `P_{k} = value` with an index free of it; a relation
    # in `given` must read `symbol = expression` (`recurrence.py`). Nothing is renamed or guessed.
    SEQUENCE_TERM_UNREADABLE = "sequence_term_unreadable"
    CONDITION_UNREADABLE = "condition_unreadable"
    # `matrix_calculus`: an inverse, transpose, trace or determinant written where the action cannot read one
    # (the product of letters `i n v` is never what was meant), a name the call did not declare (a matrix
    # declared in an earlier call is not remembered), a structure given to an action that ignores it, and
    # an inverse of a matrix nobody declared invertible. Each says which spelling or declaration to send.
    MATRIX_FUNCTION_UNSUPPORTED = "matrix_function_unsupported"
    UNDECLARED_MATRIX_NAME = "undeclared_matrix_name"
    MATRIX_STRUCTURE_UNSUPPORTED = "matrix_structure_unsupported"
    INVERTIBILITY_NOT_DECLARED = "invertibility_not_declared"
    # `matrix_calculus` spellings of other languages, never rewritten: index notation (`x_i`, `L_ii`, `sum_i`, `A[i, j]`),
    # an attribute other than `.T` (`X.shape`, `X.I`), `I` for the identity matrix (the size is the caller's: `eye(n)`),
    # and a sum whose terms were declared with different shapes (a vector is an n x 1 matrix).
    INDEX_NOTATION = "index_notation"
    MATRIX_ATTRIBUTE_UNSUPPORTED = "matrix_attribute_unsupported"
    IDENTITY_MATRIX_SIZE = "identity_matrix_size"
    MATRIX_SHAPES_DIFFER = "matrix_shapes_differ"
    # `matrix_calculus` `definitions`: a name defined as an expression of the declared matrices is refused (never
    # guessed) when it clashes with a declaration, is a reserved word, refers to itself, or does not read.
    MATRIX_DEFINITION_INVALID = "matrix_definition_invalid"
    # Notation that is real mathematics but is read by another operation, or by none yet: a finite sum or product
    # outside `sums`, a prime (`x'`), a Leibniz derivative (`\frac{dn}{dy}`) outside the tools that read it, and
    # a sum's own index declared in the assumptions. Nothing is rewritten; the diagnostic names the form or the tool.
    UNBRACED_DIGITS = "unbraced_digits"
    SUM_NOT_READ_HERE = "sum_not_read_here"
    PRIME_NOTATION = "prime_notation"
    DERIVATIVE_NOTATION_NOT_READ = "derivative_notation_not_read"
    BOUND_INDEX_DECLARED = "bound_index_declared"
    # Finite sums read with explicit instances (`indexed/`): a sum with no first and last index, a named density
    # (`N(x|mu, s^2)`) written in a form that is not the Gaussian density, and a sample mean `\\bar{x}` that was
    # declared but has no single sum range to be the mean over. Nothing is guessed in any of them.
    SUM_RANGE_MISSING = "sum_range_missing"
    NAMED_DENSITY_FORM = "named_density_form"
    SAMPLE_MEAN_RANGE = "sample_mean_range"
    # `check_inequality`: the domain of every symbol is the user's (an interval or a sign assumption); a symbol with
    # neither is a question, never defaulted, and a bound that is not a number is refused (`inequality_check.py`).
    INEQUALITY_DOMAIN_MISSING = "inequality_domain_missing"
    INEQUALITY_DOMAIN_UNREADABLE = "inequality_domain_unreadable"
    # An inequality that applies a name nobody defined (`E_{ij}(\\alpha, \\beta)`, `f(x)`): a statement about an unknown
    # function cannot be decided, and the letters are never read as a product.
    INEQUALITY_UNKNOWN_FUNCTION = "inequality_unknown_function"
    # `limit` takes the expression only: the variable and the point are separate arguments, never a `\\lim` in
    # the formula (`limit.py`).
    LIMIT_IN_EXPRESSION = "limit_in_expression"
    # An integral sign inside a formula: `integrate` takes the integrand alone, with the variable and the bounds as
    # their own arguments; `variation` reads a functional. Nothing is rewritten (`latexparse.py`).
    INTEGRAL_SIGN_NOT_READ_HERE = "integral_sign_not_read_here"
    # A subscript that computes an index (`a_{m+n}`, `a_{2m}` is a plain name): read as one name it would be a symbol
    # unrelated to `a_{m}`, so it is refused, never read; a recurrence in one index is `solve_recurrence`.
    INDEX_EXPRESSION_SUBSCRIPT = "index_expression_subscript"
    # A comma inside parentheses that are not the arguments of a known or declared function (`B(a, b)`): a letter
    # before `(` is a product, so the argument list is refused, never guessed to be a function call.
    ARGUMENT_LIST_NOT_READ = "argument_list_not_read"
    # A special function (`\\zeta(z)`, `zeta(s)`, `polylog(s, z)`, `\\operatorname{digamma}(z)` ...) outside
    # `complex_plane`, the one operation that reads them (`Builder(special_functions=True)`): elsewhere `\\zeta(z)`
    # would be the letter zeta times z, a verified answer about another expression, so it is refused.
    SPECIAL_FUNCTION_NOT_READ_HERE = "special_function_not_read_here"
    # `dirac_algebra` (`qft/`): a gamma-matrix expression is read from a closed list of spellings only; anything else
    # is refused with the spelling to use, a convention (signature, Clifford sign, epsilon sign) that the user must
    # choose is a question and never defaulted, an index written in the wrong position or used three times is
    # refused, and gamma5 outside four dimensions is a choice of scheme that Minerva never makes for the user.
    GAMMA_NOTATION_UNREAD = "gamma_notation_unread"
    CONVENTION_MISSING = "convention_missing"
    INDEX_POSITION = "index_position"
    GAMMA5_SCHEME = "gamma5_scheme"
    # `finite_domains` of `check_identity` / `check_inequality` (`finite_enumeration.py`): a variable's value list
    # that is not a short list of distinct exact numbers, more assignments than the cap, a table reference
    # `E_{uv}(a, b)` whose arguments are not integers or listed variables, and symbols left over after the
    # substitution that a sign decision cannot depend on. Nothing is guessed or defaulted.
    FINITE_DOMAIN_UNREADABLE = "finite_domain_unreadable"
    FINITE_DOMAIN_TOO_LARGE = "finite_domain_too_large"
    FINITE_TABLE_UNREADABLE = "finite_table_unreadable"
    FINITE_SYMBOLS_LEFT = "finite_symbols_left"
    # `check_identity` with `along` (a relation checked along the solutions of the user's ODE, `ode/relation.py`): a
    # target with no derivative operator or one that does not apply to a delimited expression, an unknown the ODE does
    # not contain, a system that has more unknowns than equations (or the reverse), an ODE that cannot be solved for
    # its highest derivatives, a partial derivative, or an ODE the reader cannot read. Each says what to send instead.
    ALONG_RELATION_UNREADABLE = "along_relation_unreadable"
    ALONG_OPERATOR_SCOPE = "along_operator_scope"
    ALONG_UNKNOWN_NOT_IN_ODE = "along_unknown_not_in_ode"
    ALONG_UNKNOWNS_EXCEED_EQUATIONS = "along_unknowns_exceed_equations"
    ALONG_EQUATIONS_EXCEED_UNKNOWNS = "along_equations_exceed_unknowns"
    ALONG_ODE_NOT_EXPLICIT = "along_ode_not_explicit"
    ALONG_PARTIAL_DERIVATIVE = "along_partial_derivative"
    ALONG_ODE_UNREADABLE = "along_ode_unreadable"
    # `integrate` (`improper.py`): an interior singularity that makes the ordinary integral diverge, with no kind stated, is
    # a question (principal value or not); a principal value is refused for a pole of order 2 or more (a Hadamard finite
    # part), for a singularity that is not a simple pole and at infinite ends (a symmetric limit, not an improper integral).
    IMPROPER_KIND_MISSING = "improper_kind_missing"
    PV_NOT_DEFINED_HIGHER_ORDER_POLE = "pv_not_defined_higher_order_pole"
    PV_NOT_SIMPLE_POLE = "pv_not_simple_pole"
    PV_AT_INFINITY_UNSUPPORTED = "pv_at_infinity_unsupported"
    # The typed tools of physics and probability (`wkb`, `quantum_operators`, `quantum_perturbation`,
    # `random_variable_transform`, `statistical_model`, `four_vectors`, `markov_chain`): a refusal of the input
    # carries a code, the field and the user's names, so two different mistakes are never one repeated failure
    # (`notation/refusals.py`). Undeclared names and missing arguments have dedicated codes.
    UNDECLARED_SYMBOL = "undeclared_symbol"
    MISSING_ARGUMENT = "missing_argument"
    # Historical diagnostics from before lowercase e was reserved.
    BARE_E_SYMBOL = "bare_e_symbol"
    INPUT_NOT_ACCEPTED = "input_not_accepted"


class NormalizationKind(StrEnum):
    """Fixed vocabulary for what was changed in reading an input; counts of these may be logged."""

    DERIVATIVE_SPELLING = "derivative_spelling"
    FUNCTION_APPLICATION = "function_application"
    DERIVATIVE_CALL = "derivative_call"
    TRANSPORT = "transport"
    ASSIGNMENT = "assignment"
    SHAPE = "shape"
    FORMAT = "format"
    # A declared name spelt otherwise in a LaTeX input (`x1` for `x_1`), read as the one symbol it can mean
    # (`notation.names.alias_in_latex`).
    DECLARED_NAME = "declared_name"
    # A declared name written as the LaTeX command or the Unicode letter (`\nu`, a Unicode Greek letter, `\theta_{1}`) where the
    # field holds a bare name: read as the name the parser gives that command (`nu`, `theta_1`), never another.
    NAME_SPELLING = "name_spelling"
    # `\operatorname{Re}(...)`, `\operatorname{Im}(...)`, `conjugate(...)` evaluated before the operation runs: written
    # out as an explicit expression when the symbols inside are declared real (`complex_parts.resolve`, checked).
    COMPLEX_PARTS = "complex_parts"
    # `m^T`, `(x - m)^\\top` of a declared matrix, read as `transpose(...)` in the gradient actions
    # (`matrix.transpose_notation`).
    TRANSPOSE_NOTATION = "transpose_notation"
    # A closed LaTeX reading of the matrix plain-text fields (`\Sigma^{-1}`, `x^\top A x`, `\operatorname{tr}(A B)`),
    # only for names declared in the call (`matrix.input_reading`).
    MATRIX_LATEX = "matrix_latex"
    # `I` for the identity matrix repaired to `eye(n)` when exactly one declared square size fits where it stands.
    IDENTITY_SYMBOL = "identity_symbol"
    # a name from `definitions` replaced by its expression, in parentheses, before checking (`matrix.definitions`).
    MATRIX_DEFINITION = "matrix_definition"
    # `\Phi(x)` written out as `1/2 + erf(x/sqrt 2)/2` when the user's own messages speak of a normal distribution
    # (`minerva_api.agent.normal_cdf`).
    NORMAL_CDF = "normal_cdf"


class Normalization(BaseModel):
    """One change made to read an input, shown to the user and the model (never silent)."""

    model_config = ConfigDict(frozen=True)

    kind: NormalizationKind
    source: str
    target: str
    note: str = ""

    def describe(self) -> str:
        text = f"read `{self.source}` as `{self.target}`"
        return f"{text} ({self.note})" if self.note else text


class InputDiagnostic(BaseModel):
    """Why an input could not be read: a closed code, the field, the user's names and the fixes."""

    code: InputCode
    field: str = ""
    symbols: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    # True when the spelling can be fixed and the call repeated; False when the input is understood
    # but needs a decision (ambiguous) or belongs to another operation.
    recoverable: bool = False


class InputReading(BaseModel):
    """How an input that was accepted was read."""

    format: Literal["latex", "text"] = "latex"
    normalizations: list[Normalization] = Field(default_factory=list)


class InputAware(BaseModel):
    """Mixin for reports of operations that read user mathematics."""

    diagnostic: InputDiagnostic | None = None
    reading: InputReading | None = None
