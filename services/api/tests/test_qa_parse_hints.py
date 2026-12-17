"""What the model is told after the refusals the December tutor QA saw it give up on.

Each call is the one the model sent (anonymised to its notation). The tool still refuses it; the text for the model
now says what to send instead, and the refused input carries a closed code.
"""

import pytest
from minerva_api.agent.segments import normalize, split_segments
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


def test_an_integral_sent_to_integrate_names_its_arguments(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {
            "latex": r"\frac{\rho_1 \rho_2}{3\epsilon_0} \int_0^R z\,\pi(R^2-z^2)\,dz",
            "variable": "z",
            "assumptions": {"R": ["positive"], "epsilon_0": ["positive"]},
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert out.reason_code == "integral_sign_not_read_here"
    assert "integrand alone" in out.for_model


def test_a_derivative_identity_points_to_differentiate(ctx: ToolContext) -> None:
    out = execute(
        "check_identity",
        {
            "latex": r"\frac{d}{da}\left(\frac{1}{1+\exp(-a)}\right) = "
            r"\frac{1}{1+\exp(-a)}\left(1-\frac{1}{1+\exp(-a)}\right)",
            "assumptions": {"a": ["real"]},
        },
        ctx,
    )
    assert out.status == "unsupported"
    assert "call `differentiate` on the function itself" in out.for_model


def test_an_equation_sent_to_differentiate_says_send_the_right_side(ctx: ToolContext) -> None:
    out = execute(
        "differentiate",
        {
            "latex": r"E = -\frac{q^2}{8\pi\epsilon_0 r}",
            "variables": [{"name": "r", "order": 1}],
            "assumptions": {"epsilon_0": ["positive"], "q": ["positive"], "r": ["positive"]},
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert "send only the right side" in out.for_model


def test_declared_charge_cannot_silently_become_eulers_number(ctx: ToolContext) -> None:
    out = execute(
        "differentiate",
        {
            "latex": r"-\frac{e^2}{8\pi\epsilon_0 r}",
            "variables": [{"name": "r", "order": 1}],
            "assumptions": {"epsilon_0": ["positive"], "e": ["positive"], "r": ["positive"]},
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert "Euler" in out.for_model and "rename e to q" in out.for_model


def test_the_right_side_alone_is_differentiated(ctx: ToolContext) -> None:
    out = execute(
        "differentiate",
        {
            "latex": r"-\frac{q^2}{8\pi\epsilon_0 r}",
            "variables": [{"name": "r", "order": 1}],
            "assumptions": {"epsilon_0": ["positive"], "q": ["positive"], "r": ["positive"]},
        },
        ctx,
    )
    assert out.status == "ok", out.for_model[:300]
    assert "send only the right side" not in out.for_model


def test_pi_as_the_variable_of_integration_is_explained(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {
            "latex": r"\pi^{\alpha_1}(1-\pi)^{\alpha_2-1}",
            "variable": r"\pi",
            "lower": "0",
            "upper": "1",
            "assumptions": {"alpha_1": ["positive"], "alpha_2": ["positive"]},
        },
        ctx,
    )
    assert out.status != "ok"
    assert "never a variable of integration" in out.for_model


def test_a_beta_function_written_as_a_product_gets_the_spelling(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {
            "latex": r"\frac{p^{\alpha_1}(1-p)^{\alpha_2-1}}{B(\alpha_1,\alpha_2)}",
            "variable": "p",
            "lower": "0",
            "upper": "1",
            "assumptions": {"alpha_1": ["positive"], "alpha_2": ["positive"]},
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert out.reason_code == "argument_list_not_read"
    assert r"\operatorname{B}(a, b)" in out.for_model


def test_a_sequence_identity_with_computed_indices_is_explained(ctx: ToolContext) -> None:
    out = execute(
        "check_identity",
        {"latex": r"a_{m+n} + a_{m-n} = \tfrac{1}{2}(a_{2m} + a_{2n})"},
        ctx,
    )
    assert out.status == "parse_error"
    assert out.reason_code == "index_expression_subscript"
    assert "solve_recurrence" in out.for_model


@pytest.mark.parametrize(
    ("target", "verdict"),
    [(r"\operatorname{B}(a+1, b)", "confirmed"), (r"\operatorname{B}(a, b)", "differs")],
)
def test_a_claimed_value_of_an_ordinary_integral_is_judged_and_the_value_withheld(
    ctx: ToolContext, target: str, verdict: str
) -> None:
    """QA after PR 308: the target was dropped, and the model called an identity confirmed that no tool compared."""
    out = execute(
        "integrate",
        {
            "latex": r"p^{a}(1-p)^{b-1}",
            "variable": "p",
            "lower": "0",
            "upper": "1",
            "target": target,
            "assumptions": {"a": ["positive"], "b": ["positive"]},
        },
        ctx,
    )
    assert out.status == "ok"
    assert f"the user's value: {verdict}" in out.for_model
    assert "value=$" not in out.for_model and "hypergeometric" not in out.for_model.lower()
    assert out.card.data["claim_verdict"] == verdict and out.card.data["result_latex"] is None
    assert out.operation is None  # a claim check is not a verified closed form to link claims to


def test_plain_text_functions_in_a_vector_expression_get_the_latex_spelling(
    ctx: ToolContext,
) -> None:
    """QA after PR 310: `cos(theta)` in LaTeX was refused as "undeclared symbol(s): c, e, h, o, s"; the model resent
    it unchanged until the tool's failure limit. Now it gets the typed hint and the retry instruction."""
    out = execute(
        "vector_calculus",
        {"expression": r"\nabla (r^2 cos(theta))", "coordinates": "spherical"},
        ctx,
    )
    assert out.status == "parse_error"
    assert out.reason_code == "text_syntax_in_latex"
    assert r"\cos(" in out.for_model
    assert "undeclared" not in out.for_model


@pytest.mark.parametrize(
    "restated",
    [
        r"2r\cos\theta\,\hat{r} - r\sin\theta\,\hat{\theta}",  # the result alone
        r"\nabla(r^2\cos\theta) = 2r\cos\theta\,\hat{r} - r\sin\theta\,\hat{\theta}",  # the whole evaluation
        # QA after PR 312: a component written out as zero adds nothing
        r"2r\cos\theta\,\hat{r} - r\sin\theta\,\hat{\theta} + 0\,\hat{\phi}",
    ],
)
def test_a_reply_restating_the_spherical_gradient_is_marked_as_the_tools_result(
    ctx: ToolContext, restated: str
) -> None:
    """QA after PR 311: the card printed `+ - r\\sin`, so the model's `- r\\sin\\theta` was shown as not checked."""
    from minerva_api.agent.segments import normalize, split_segments

    out = execute(
        "vector_calculus",
        {"expression": r"\nabla (r^2 \cos(\theta))", "coordinates": "spherical"},
        ctx,
    )
    assert out.status == "ok"
    known = {normalize(k) for k in out.known_latex}
    marks = [s.status for s in split_segments(f"So ${restated}$.", known) if s.type != "text"]
    assert marks == ["from_tool"]


def test_a_different_gradient_is_not_marked_as_the_tools_result(ctx: ToolContext) -> None:
    """Wrong twin: a flipped sign stays unchecked."""
    from minerva_api.agent.segments import normalize, split_segments

    out = execute(
        "vector_calculus",
        {"expression": r"\nabla (r^2 \cos(\theta))", "coordinates": "spherical"},
        ctx,
    )
    known = {normalize(k) for k in out.known_latex}
    wrong = r"2r\cos\theta\,\hat{r} + r\sin\theta\,\hat{\theta}"
    marks = [s.status for s in split_segments(f"So ${wrong}$.", known) if s.type != "text"]
    assert marks == ["unchecked"]


@pytest.mark.parametrize(
    "wrong",
    [
        r"2r\cos\theta\,\hat{r} - r\sin\theta\,\hat{\theta} + 1\,\hat{\phi}",  # not a zero component
        r"2r\cos\theta\,\hat{r} + 0\,\hat{\theta}",  # a component written as zero that is not zero
    ],
)
def test_only_a_zero_component_is_dropped(ctx: ToolContext, wrong: str) -> None:
    """Wrong twins of the zero-component rule: a nonzero term, or a real component written as zero, stay unchecked."""
    from minerva_api.agent.segments import normalize, split_segments

    out = execute(
        "vector_calculus",
        {"expression": r"\nabla (r^2 \cos(\theta))", "coordinates": "spherical"},
        ctx,
    )
    known = {normalize(k) for k in out.known_latex}
    marks = [s.status for s in split_segments(f"So ${wrong}$.", known) if s.type != "text"]
    assert marks == ["unchecked"]


@pytest.mark.parametrize(
    ("tool", "prose"),
    [
        (r"\operatorname{tr}\left(A\right) = 0", r"\mathrm{tr}\,A = 0"),
        (r"\operatorname{tr}\left(A\right) = 0", r"\text{Tr}(A) = 0"),
        (r"\operatorname{tr}\left(A\right) = 0", r"\operatorname{tr} A = 0"),
        (r"\det\left(A\right) = -3", r"\det A = -3"),
        (r"\det\left(A\right) = -3", r"\mathrm{det}(A) = -3"),
    ],
)
def test_a_trace_or_determinant_an_identity_confirmed_is_marked_from_the_tool(
    tool: str, prose: str
) -> None:
    """QA after PR 313: `tr A = 0` stayed unchecked right after the identity check confirmed it."""
    [segment] = [s for s in split_segments(f"So ${prose}$.", {normalize(tool)}) if s.type != "text"]
    assert segment.status == "from_tool"


@pytest.mark.parametrize(
    "prose",
    [r"\mathrm{tr}\,A = 1", r"\det A = 3", r"\det AB = -3", r"\operatorname{tr}(AB) = 0"],
)
def test_a_different_trace_or_determinant_stays_unchecked(prose: str) -> None:
    known = {
        normalize(r"\operatorname{tr}\left(A\right) = 0"),
        normalize(r"\det\left(A\right) = -3"),
    }
    [segment] = [s for s in split_segments(f"So ${prose}$.", known) if s.type != "text"]
    assert segment.status != "from_tool"


def test_long_derivative_list_explains_mixed_partials_and_network_gradients(
    ctx: ToolContext,
) -> None:
    variables = [{"name": s} for s in "abcde"]
    out = execute("differentiate", {"latex": "a b c d e", "variables": variables}, ctx)
    assert out.status == "error" and "mixed partial" in out.for_model
    assert "neural_network" in out.for_model and "forward_backward" in out.for_model
    assert not out.known_latex
    valid = execute(
        "differentiate", {"latex": "x y", "variables": [{"name": "x"}, {"name": "y"}]}, ctx
    )
    assert valid.status == "ok" and valid.card.data["result_text"] == "1"
    assert "forward_backward" not in valid.for_model
