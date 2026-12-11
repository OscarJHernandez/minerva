"""A deliberately narrow, source-preserving rewrite of finite scalar exponential products."""

from __future__ import annotations

import re

import sympy as sp

from ..claims import split_equation
from ..errors import MinervaMathError, RangeNotProvable, UnsupportedInput
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from .instantiate import InstanceError, explicit, size_assignments
from .models import InstanceVerification, SumsInput, SumsResult


def _group(text: str, pos: int) -> tuple[str, int] | None:
    """Return a balanced brace group beginning at pos and the first following position."""
    if pos >= len(text) or text[pos] != "{":
        return None
    depth = 0
    for i in range(pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
    return None


def _exp_argument(text: str, pos: int) -> tuple[str, int] | None:
    tail = text[pos:].lstrip()
    pos += len(text[pos:]) - len(tail)
    if tail.startswith(r"\!"):
        pos += len(r"\!")
        tail = text[pos:].lstrip()
        pos += len(text[pos:]) - len(tail)
    tail = text[pos:]
    for opening, closing in ((r"\left[", r"\right]"), (r"\left(", r"\right)")):
        if tail.startswith(opening):
            start = pos + len(opening)
            depth = 1
            for token in re.finditer(re.escape(opening) + "|" + re.escape(closing), text[start:]):
                depth += 1 if token.group() == opening else -1
                if depth == 0:
                    return text[start : start + token.start()], start + token.end()
            return None
    if tail.startswith("{"):
        return _group(text, pos)
    return None


def _source_parts(source: str) -> tuple[str, str, str, str, str] | None:
    """Read only `prod_{i=a}^{b} frac{e^{f_i}}{c}` or `prod c e^{f_i}` source forms."""
    product = source.find(r"\prod")
    if product < 0:
        return None
    pos = product + len(r"\prod")
    while pos < len(source) and source[pos].isspace():
        pos += 1
    if pos >= len(source) or source[pos] != "_":
        return None
    lower_group = _group(source, pos + 1)
    if lower_group is None:
        return None
    lower_text, pos = lower_group
    if "=" not in lower_text:
        return None
    index, lower = (part.strip() for part in lower_text.split("=", 1))
    while pos < len(source) and source[pos].isspace():
        pos += 1
    if pos >= len(source) or source[pos] != "^":
        return None
    upper_group = _group(source, pos + 1)
    if upper_group is None:
        return None
    upper, pos = upper_group
    body = source[pos:].strip()

    exp_marker = r"\mathrm{e}"
    exp_kind = "e"
    exp_pos = body.find(exp_marker)
    if exp_pos < 0:
        exp_marker = r"\exp"
        exp_kind = "exp"
        exp_pos = body.find(exp_marker)
    if exp_pos < 0:
        return None
    tail_pos = exp_pos + len(exp_marker)
    if exp_kind == "e":
        tail = body[tail_pos:].lstrip()
        if not tail.startswith("^"):
            return None
        exponent_group = _group(tail, tail.index("^") + 1)
        if exponent_group is None:
            return None
        exponent, exponent_end = exponent_group
        after = tail[exponent_end:].strip()
    else:
        argument = _exp_argument(body, tail_pos)
        if argument is None:
            return None
        exponent, arg_end = argument
        after = body[arg_end:].strip()
    before = body[:exp_pos].strip()
    if body.startswith((r"\frac", r"\dfrac")):
        frac_marker = r"\dfrac" if body.startswith(r"\dfrac") else r"\frac"
        p = len(frac_marker)
        numerator = _group(body, p)
        if numerator is None:
            return None
        denominator = _group(body, numerator[1])
        if denominator is not None and not after and body[: denominator[1]].strip() == before:
            # A constant fraction preceding the exponential, rather than a fraction
            # whose numerator contains it. Keep a general ratio intact as a factor.
            if numerator[0].strip() == "1":
                return (
                    index,
                    lower,
                    upper,
                    exponent,
                    "denominator:" + denominator[0] + ":" + exp_kind,
                )
            return index, lower, upper, exponent, "numerator:" + before + ":" + exp_kind
        if denominator is None or denominator[1] != len(body):
            return None
        # Numerator must be exactly the selected exponential, no hidden prefactor.
        expected_exp = (
            exp_marker + "^{" + exponent + "}"
            if exp_kind == "e"
            else exp_marker + body[exp_pos + len(exp_marker) : arg_end]
        )
        if numerator[0].strip() != expected_exp:
            return None
        return index, lower, upper, exponent, "denominator:" + denominator[0] + ":" + exp_kind
    if after:
        return None
    if not before:
        return index, lower, upper, exponent, "none:" + exp_kind
    return index, lower, upper, exponent, "numerator:" + before + ":" + exp_kind


def _parse(text: str, data: SumsInput, limits: Limits) -> sp.Expr:
    return parse_expression(
        ExpressionInput(
            input=text,
            format=data.expression.format,
            assumptions=data.expression.assumptions,
        ),
        limits,
        allow_sums=True,
    )


def _product_parts(expr: sp.Expr) -> tuple[sp.Product, sp.Expr, sp.Expr, str] | None:
    products = list(expr.atoms(sp.Product))
    if len(products) != 1 or expr != products[0]:
        return None
    product = products[0]
    if len(product.limits) != 1 or product.function.is_commutative is not True:
        return None
    index, lower, upper = product.limits[0]
    if not index.is_Symbol or index in lower.free_symbols | upper.free_symbols:
        return None
    function = product.function
    numerator, denominator = sp.fraction(function)
    numerator_exps = [f for f in sp.Mul.make_args(numerator) if f.func == sp.exp]
    denominator_exps = [f for f in sp.Mul.make_args(denominator) if f.func == sp.exp]
    if len(numerator_exps) + len(denominator_exps) != 1:
        return None
    if numerator_exps:
        exponential = numerator_exps[0]
        exponent = exponential.args[0]
        residual_num, residual_den = sp.cancel(numerator / exponential), denominator
    else:
        exponential = denominator_exps[0]
        exponent = -exponential.args[0]
        residual_num, residual_den = numerator, sp.cancel(denominator / exponential)
    if (
        residual_num.has(index)
        or residual_den.has(index)
        or residual_num.has(sp.Product, sp.Sum)
        or residual_den.has(sp.Product, sp.Sum)
    ):
        return None
    if residual_num != 1 and residual_den != 1:
        return product, exponent, sp.cancel(residual_num / residual_den), "numerator"
    if residual_den != 1:
        scalar, orientation = residual_den, "denominator"
    elif residual_num != 1:
        scalar, orientation = residual_num, "numerator"
    else:
        scalar, orientation = sp.S.One, "none"
    return product, exponent, scalar, orientation


def _latex_count(lower: str, upper: str) -> str:
    if lower == "1":
        return upper
    if re.fullmatch(r"\d+", lower) and re.fullmatch(r"\d+", upper):
        return str(int(upper) - int(lower) + 1)
    return rf"\left({upper} - {lower} + 1\right)"


def _render(
    prefix: str,
    index: str,
    lower: str,
    upper: str,
    exponent: str,
    kind: str,
    *,
    group_summand: bool = False,
    negate_exponent: bool = False,
) -> str:
    term = rf"-\left({exponent}\right)" if negate_exponent else exponent
    if group_summand and not negate_exponent:
        term = rf"\left({term}\right)"
    sum_latex = rf"\sum_{{{index}={lower}}}^{{{upper}}} {term}"
    if kind.startswith("denominator:"):
        normalizer, exp_kind = kind[len("denominator:") :].rsplit(":", 1)
        constant = rf"\left({normalizer}\right)^{{-{_latex_count(lower, upper)}}}"
    elif kind.startswith("numerator:"):
        normalizer, exp_kind = kind[len("numerator:") :].rsplit(":", 1)
        constant = rf"\left({normalizer}\right)^{{{_latex_count(lower, upper)}}}"
    else:
        exp_kind = kind[len("none:") :]
        constant = ""
    exponential = (
        rf"\mathrm{{e}}^{{{sum_latex}}}" if exp_kind == "e" else rf"\exp\left({sum_latex}\right)"
    )
    result = f"{constant} {exponential}" if constant else exponential
    return f"{prefix}{result}" if prefix else result


def _verification(
    original: sp.Expr,
    candidate: sp.Expr,
    parts: tuple[sp.Product, sp.Expr, sp.Expr, str],
    *,
    expected_scalar: sp.Expr | None = None,
) -> InstanceVerification:
    """Check canonical AST structure, then exact rational probes on small explicit instances."""
    product, expected_exponent, scalar, orientation = parts
    if expected_scalar is not None:
        scalar = expected_scalar
    index, lower, upper = product.limits[0]
    candidate_numerator, candidate_denominator = sp.fraction(candidate)
    numerator_exps = [f for f in sp.Mul.make_args(candidate_numerator) if f.func == sp.exp]
    denominator_exps = [f for f in sp.Mul.make_args(candidate_denominator) if f.func == sp.exp]
    if len(numerator_exps) + len(denominator_exps) != 1:
        return InstanceVerification(
            method="exact structural comparison with the canonical finite-product rewrite",
            passed=False,
            note="the parsed output is not the expected constant power times exponential sum",
        )
    if numerator_exps:
        exponential = numerator_exps[0]
        actual_exponent = exponential.args[0]
        actual_coefficient = sp.cancel((candidate_numerator / exponential) / candidate_denominator)
    else:
        exponential = denominator_exps[0]
        actual_exponent = -exponential.args[0]
        actual_coefficient = sp.cancel(candidate_numerator / (candidate_denominator / exponential))
    count = upper - lower + 1
    expected_coefficient = scalar ** (-count if orientation == "denominator" else count)
    if orientation == "none":
        expected_coefficient = sp.S.One
    summation = actual_exponent if isinstance(actual_exponent, sp.Sum) else None
    structural_match = (
        summation is not None
        and len(summation.limits) == 1
        and summation.limits[0] == (index, lower, upper)
        and sp.simplify(summation.function - expected_exponent) == 0
        and sp.simplify(actual_coefficient - expected_coefficient) == 0
    )
    if not structural_match:
        return InstanceVerification(
            method="exact structural comparison with the canonical finite-product rewrite",
            passed=False,
            note="the parsed output does not match the canonical factor, bounds and exponent sum",
        )
    try:
        assignments = size_assignments(original, candidate)
        sizes: list[dict[str, int]] = []
        agreed = 0
        for assignment in assignments:
            left = explicit(original.subs(assignment))
            right = explicit(candidate.subs(assignment))
            symbols = sorted(
                left.free_symbols | right.free_symbols,
                key=lambda symbol: symbol.name,
            )
            values: dict[sp.Symbol, sp.Expr] = {}
            for position, symbol in enumerate(symbols):
                if symbol.is_integer:
                    values[symbol] = sp.Integer(position + 2)
                elif symbol.is_negative or symbol.is_nonpositive:
                    values[symbol] = -sp.Rational(1, position + 3)
                elif symbol.is_positive or symbol.is_nonnegative:
                    values[symbol] = sp.Rational(1, position + 3)
                else:
                    values[symbol] = sp.Rational(1, position + 3)
            difference = sp.simplify((left - right).subs(values))
            sizes.append({symbol.name: int(value) for symbol, value in assignment.items()})
            if difference == 0:
                agreed += 1
        return InstanceVerification(
            method=(
                "exact structural match to the canonical finite-product rewrite plus bounded "
                "rational checks of fully expanded expressions"
            ),
            sizes=sizes,
            instances_checked=len(assignments),
            instances_agreed=agreed,
            exact_zero_instances=0,
            general_symbolic_zero=None,
            passed=bool(assignments) and agreed == len(assignments),
            note=(
                "the parsed formula matches the canonical constant-power/exponential-sum form; "
                "rational probes are not symbolic zeros and cover only these explicit sizes, "
                "not arbitrary N"
            ),
        )
    except InstanceError as exc:
        return InstanceVerification(
            method="exact structural comparison with the canonical finite-product rewrite",
            passed=False,
            note=str(exc),
        )


def combine_exponentials(data: SumsInput, limits: Limits) -> SumsResult:
    source = data.expression.input
    pieces = split_equation(source)
    if data.expression.format != "latex" or (pieces is not None and len(pieces) != 2):
        return SumsResult(
            status=Status.UNSUPPORTED,
            action=data.action,
            reason="unsupported_form",
            message="select one LaTeX scalar equation with one finite product of scalar exponentials",
        )
    lhs, rhs = pieces if pieces is not None else ("", source.strip())
    prefix = ""
    if lhs:
        # The label may itself contain a subscript with an equals sign.
        eq_pos = source.index("=", source.index(lhs) + len(lhs))
        prefix = source[: eq_pos + 1]
    raw = _source_parts(rhs)
    if raw is None:
        return SumsResult(
            status=Status.UNSUPPORTED,
            action=data.action,
            reason="unsupported_form",
            input_latex=source,
            message="the product is outside the supported source-preserving scalar forms",
        )
    index_name, lower_text, upper_text, raw_exp, factor_spec = raw
    try:
        original = _parse(rhs, data, limits)
        parts = _product_parts(original)
        if parts is None:
            raise UnsupportedInput(
                "the expression must contain exactly one scalar finite exponential product"
            )
        product, exponent, scalar, orientation = parts
        if product.limits[0][0].name != re.sub(r"\\([A-Za-z]+)", r"\1", index_name):
            raise UnsupportedInput("the source index does not match the parsed product index")
        if orientation == "none":
            if not factor_spec.startswith("numerator:") and not factor_spec.startswith("none:"):
                raise UnsupportedInput("source and parsed prefactor differ")
        elif factor_spec.startswith("denominator:"):
            factor_source = factor_spec[len("denominator:") :].rsplit(":", 1)[0]
            declared = _parse(factor_source, data, limits)
            if sp.simplify(scalar - declared) != 0:
                raise UnsupportedInput("source and parsed normalizer differ")
        elif factor_spec.startswith("numerator:"):
            declared = _parse(factor_spec[len("numerator:") :].rsplit(":", 1)[0], data, limits)
            actual_factor = 1 / scalar if orientation == "denominator" else scalar
            if sp.simplify(actual_factor - declared) != 0:
                raise UnsupportedInput("source and parsed prefactor differ")
        else:
            raise UnsupportedInput("only a single scalar prefactor or denominator is supported")
        if not (product.limits[0][1].is_integer and product.limits[0][2].is_integer):
            raise RangeNotProvable("finite product bounds must be declared integer")
        if (
            product.limits[0][1].is_nonnegative is not True
            and product.limits[0][1].is_positive is not True
            and product.limits[0][1].is_number
            and product.limits[0][1] < 0
        ):
            raise UnsupportedInput("the lower bound must be nonnegative")
        count = sp.simplify(product.limits[0][2] - product.limits[0][1] + 1)
        if count.is_positive is not True:
            raise RangeNotProvable(
                "the declared finite product range must contain a positive number of terms"
            )

        literal = _render(
            prefix,
            index_name,
            lower_text,
            upper_text,
            raw_exp,
            factor_spec,
            group_summand=exponent.is_Add,
        )
        candidate_rhs_text = literal[len(prefix) :] if prefix else literal
        candidate_rhs = _parse(candidate_rhs_text, data, limits)
        candidate_parts = list(candidate_rhs.atoms(sp.Sum))
        if not candidate_parts:
            raise UnsupportedInput("the resulting exponential sum could not be parsed")
        verification = _verification(original, candidate_rhs, parts)
        if not verification.passed:
            return SumsResult(
                status=Status.NOT_VERIFIED,
                action=data.action,
                reason="verification_failed",
                input_latex=source,
                verification=verification,
                message="the proposed rewrite did not agree on explicit finite instances",
            )

        sign_comparison = "not_provided"
        corrected = None
        corrected_verification: InstanceVerification | None = None
        if data.comparison_latex:
            try:
                ref = _parse(data.comparison_latex, data, limits)
                ref_parts = _product_parts(ref)
                if ref_parts is None:
                    sign_comparison = "incomparable"
                else:
                    ref_product, ref_exp, ref_scalar, ref_orientation = ref_parts
                    same_bounds = (
                        product.limits[0][1:] == ref_product.limits[0][1:]
                        and product.limits[0][0].name == ref_product.limits[0][0].name
                    )
                    same_factor = (
                        orientation == ref_orientation and sp.factor(scalar / ref_scalar) == 1
                    )
                    if same_bounds and same_factor:
                        delta = sp.simplify(exponent - ref_exp)
                        total = sp.simplify(exponent + ref_exp)
                        if delta == 0:
                            sign_comparison = "same"
                        elif total == 0:
                            sign_comparison = "opposite"
                            corrected = _render(
                                prefix,
                                index_name,
                                lower_text,
                                upper_text,
                                raw_exp,
                                factor_spec,
                                negate_exponent=True,
                            )
                            corrected_rhs_text = corrected[len(prefix) :] if prefix else corrected
                            corrected_rhs = _parse(corrected_rhs_text, data, limits)
                            corrected_verification = _verification(
                                ref,
                                corrected_rhs,
                                ref_parts,
                                expected_scalar=scalar,
                            )
                            if not corrected_verification.passed:
                                return SumsResult(
                                    status=Status.NOT_VERIFIED,
                                    action=data.action,
                                    reason="verification_failed",
                                    input_latex=source,
                                    verification=verification,
                                    sign_comparison="opposite",
                                    corrected_verification=corrected_verification,
                                    message=(
                                        "the comparison established an opposite exponent, but the "
                                        "corrected formula failed its structural or finite-instance check"
                                    ),
                                )
                        else:
                            sign_comparison = "incomparable"
                    else:
                        sign_comparison = "incomparable"
            except MinervaMathError:
                sign_comparison = "incomparable"

        return SumsResult(
            status=Status.OK,
            action=data.action,
            input_latex=source,
            result_latex=literal,
            result_text=literal,
            verification=verification,
            sign_comparison=sign_comparison,
            corrected_result_latex=corrected,
            corrected_verification=corrected_verification,
            message=(
                "the finite exponential product was combined and checked on explicit instances"
                + (
                    "; its exponent is opposite to the trusted likelihood exponent"
                    if corrected
                    else ""
                )
            ),
        )
    except RangeNotProvable as exc:
        return SumsResult(
            status=Status.CONDITIONS_NOT_SATISFIED,
            action=data.action,
            reason="range_not_provable",
            input_latex=source,
            message=str(exc),
        )
    except UnsupportedInput as exc:
        return SumsResult(
            status=Status.UNSUPPORTED,
            action=data.action,
            reason="unsupported_form",
            input_latex=source,
            message=str(exc),
        )
    except MinervaMathError as exc:
        return SumsResult(
            status=Status.PARSE_ERROR,
            action=data.action,
            reason="parse_error",
            input_latex=source,
            message=str(exc),
        )
