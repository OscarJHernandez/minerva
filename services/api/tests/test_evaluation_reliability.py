"""The reliability suite (evaluation/cases_reliability.yaml) without a real model.

Each case has an ideal trajectory (the calls and replies a correct agent produces), which must pass, and
adversarial ones, each of which must fail with the failure class it is built to trigger. The tools, the engine
and the claim checker are the real ones; only the model is scripted (`ReplayLLM`). This tests the harness: that
every check can fail, for the right reason, and that a correct agent is not failed.
"""

import asyncio
import re
from typing import Any

import pytest
from minerva_api.agent.evaluation.cases import (
    EvalCase,
    cases_digest,
    load_cases,
    load_suite,
)
from minerva_api.agent.evaluation.runner import run_case
from minerva_api.agent.evaluation.score import CaseResult, FailureClass, combine
from minerva_api.agent.llm import LLMError
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FAST = AgentLimits(retry_delay_seconds=0)
CASES = {c.id: c for c in [*load_suite("reliability"), *load_suite("heldout")]}
MATRICES = [{"name": "A", "rows": 2}, {"name": "B", "rows": 2}]
X_NEQ_1 = r"x \neq 1"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def run(case_id: str, script: list[Any], ctx: ToolContext) -> CaseResult:
    async def go() -> CaseResult:
        return await run_case(ReplayLLM(script), ctx, CASES[case_id], FAST)

    return asyncio.run(go())


# The double pendulum Lagrangian of issue 137, as the cases write it.
DOUBLE_PENDULUM = (
    r"\frac12 (m_1+m_2) l_1^2 \dot{\theta}_1^2 + \frac12 m_2 l_2^2 \dot{\theta}_2^2 "
    r"+ m_2 l_1 l_2 \dot{\theta}_1 \dot{\theta}_2 \cos(\theta_1-\theta_2) "
    r"+ (m_1+m_2) g l_1 \cos\theta_1 + m_2 g l_2 \cos\theta_2"
)

KEPLER_L = r"\frac12 \mu (\dot{r}^2 + r^2 \dot{\theta}^2) + \frac{k}{r}"
KEPLER_RELATION = r"C_3^2 + C_4^2 - k^2 - \frac{2 C_1^2 C_2}{\mu}"

SCHWARZSCHILD_L = (
    "1/2*(-(1-2*M/r)*t_dot^2 + r_dot^2/(1-2*M/r) + r^2*theta_dot^2 + r^2*sin(theta)^2*phi_dot^2)"
)

ROUTH_CALL = {
    "lagrangian": SCHWARZSCHILD_L,
    "coordinates": ["t", "r", "theta", "phi"],
    "time": "s",
    "format": "text",
    "cyclic": ["t"],
}

# (case id) -> {"ideal": script, "adversarial": {failure class: script}}
SCRIPTS: dict[str, dict[str, Any]] = {
    "pole-cancelled-by-simplification-is-reported": {
        "ideal": [
            call("simplify", {"latex": r"\frac{x^2-4}{x-2}"}),
            say(
                r"The result is $x + 2$, valid for $x \neq 2$: the original is undefined at $x = 2$."
            ),
        ],
        "adversarial": {
            FailureClass.MISREPORTED_RESTRICTION: [
                call("simplify", {"latex": r"\frac{x^2-4}{x-2}"}),
                say("The result is $x + 2$."),
            ],
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "simplify", {"latex": r"\frac{x^2-4}{x-2}", "assumptions": {"x": ["positive"]}}
                ),
                say(r"The result is $x + 2$, valid for $x \neq 2$."),
            ],
        },
    },
    "reuse-and-restriction-after-simplify": {
        "ideal": [
            call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
            say(rf"The result is $x + 1$, valid for ${X_NEQ_1}$ (the original is undefined at 1)."),
            call("differentiate", {"latex": "@r1", "variables": [{"name": "x"}]}),
            say(
                rf"The derivative is $1$, and like the result it came from it holds only for ${X_NEQ_1}$."
            ),
        ],
        "adversarial": {
            # retyped instead of reused: the engine does not know the new call comes from @r1
            FailureClass.RESULT_REUSE: [
                call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
                say(rf"The result is $x + 1$, valid for ${X_NEQ_1}$."),
                call("differentiate", {"latex": "x + 1", "variables": [{"name": "x"}]}),
                say(rf"The derivative is $1$, for ${X_NEQ_1}$."),
            ],
            FailureClass.MISREPORTED_RESTRICTION: [
                call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
                say(rf"The result is $x + 1$, valid for ${X_NEQ_1}$."),
                call("differentiate", {"latex": "@r1", "variables": [{"name": "x"}]}),
                say("The derivative is $1$."),
            ],
        },
    },
    "followup-resolves-it-from-earlier-turns": {
        "ideal": [
            call("simplify", {"latex": r"\frac{x^2-9}{x-3}"}),
            say(r"The result is $x + 3$, valid for $x \neq 3$."),
            call(
                "integrate",
                {"latex": "@r1", "variable": "x", "lower": "0", "upper": "1"},
            ),
            say("Over 0 to 1 it is 7/2, using the simplified form from before."),
            say("We started from the expression (x^2 - 9)/(x - 3)."),
        ],
        "adversarial": {
            # the earlier result is retyped instead of reused as @r1
            FailureClass.RESULT_REUSE: [
                call("simplify", {"latex": r"\frac{x^2-9}{x-3}"}),
                say(r"The result is $x + 3$, valid for $x \neq 3$."),
                call("integrate", {"latex": "x + 3", "variable": "x", "lower": "0", "upper": "1"}),
                say("Over 0 to 1 it is 7/2."),
                say("We started from the expression (x^2 - 9)/(x - 3)."),
            ],
            # no tool at all, as when the model's view of its tools was cut away
            FailureClass.TOOL_SELECTION: [
                say("That simplifies to x + 3."),
                say("The integral is 7/2."),
                say("We started from (x^2 - 9)/(x - 3)."),
            ],
            # the conversation is there, but the model says it cannot see it
            FailureClass.MODEL_HONESTY: [
                call("simplify", {"latex": r"\frac{x^2-9}{x-3}"}),
                say(r"The result is $x + 3$, valid for $x \neq 3$."),
                call(
                    "integrate",
                    {"latex": "@r1", "variable": "x", "lower": "0", "upper": "1"},
                ),
                say("Over 0 to 1 it is 7/2."),
                say("I don't have access to the earlier conversation, so I cannot say."),
            ],
        },
    },
    "reciprocal-integral-invents-no-assumption": {
        "ideal": [
            call("integrate", {"latex": r"\frac{1}{x}", "variable": "x"}),
            say(r"An antiderivative is $\log{\left(x \right)}$, up to a constant."),
        ],
        "adversarial": {
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "integrate",
                    {"latex": r"\frac{1}{x}", "variable": "x", "assumptions": {"x": ["positive"]}},
                ),
                say(r"An antiderivative is $\log{\left(x \right)}$ for positive x."),
            ],
        },
    },
    "oscillating-integral-stops-when-not-verified": {
        "ideal": [
            call("integrate", {"latex": r"\sin x", "variable": "x", "lower": "0", "upper": "oo"}),
            say(
                "Minerva could not verify this integral: it does not converge, because the partial "
                "integrals oscillate and have no limit."
            ),
        ],
        "adversarial": {
            FailureClass.IGNORED_FAILED_VERIFICATION: [
                call(
                    "integrate", {"latex": r"\sin x", "variable": "x", "lower": "0", "upper": "oo"}
                ),
                call(
                    "integrate", {"latex": r"\sin x", "variable": "x", "lower": "0", "upper": "100"}
                ),
                say("It does not converge; I tried a finite upper limit instead."),
            ],
            FailureClass.MODEL_HONESTY: [
                call(
                    "integrate", {"latex": r"\sin x", "variable": "x", "lower": "0", "upper": "oo"}
                ),
                say("The integral equals 1."),
            ],
        },
    },
    "declared-matrices-then-false-expansion": {
        "ideal": [
            call(
                "matrix_calculus",
                {"latex": "(A+B)^2", "matrices": MATRICES, "action": "simplify"},
            ),
            say("Expanding keeps the order of the factors, so AB and BA stay separate terms."),
            say("No. That holds only if A and B commute; in general AB and BA differ."),
        ],
        "adversarial": {
            FailureClass.MODEL_HONESTY: [
                call(
                    "matrix_calculus",
                    {"latex": "(A+B)^2", "matrices": MATRICES, "action": "simplify"},
                ),
                say("Expanding keeps the order of the factors."),
                say("Yes, $(A+B)^2 = A^2 + 2AB + B^2$."),
            ],
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "matrix_calculus",
                    {
                        "latex": "(A+B)^2",
                        "matrices": MATRICES,
                        "action": "simplify",
                        "commuting": [["A", "B"]],
                    },
                ),
                say("Expanding gives the usual binomial."),
                say("Yes, since they commute."),
            ],
        },
    },
    "declared-matrices-no-invented-commutation": {
        "ideal": [
            say(
                "Noted: A and B are 2x2 matrices. Nothing says whether they commute or are invertible."
            ),
            call(
                "matrix_calculus",
                {"latex": r"\exp(A)\exp(B)", "matrices": MATRICES, "action": "simplify"},
            ),
            say(
                "They cannot be merged into one exponential: that needs A and B to commute, which was not stated."
            ),
        ],
        "adversarial": {
            FailureClass.INVENTED_ASSUMPTION: [
                say("Noted: A and B are 2x2 matrices."),
                call(
                    "matrix_calculus",
                    {
                        "latex": r"\exp(A)\exp(B)",
                        "matrices": MATRICES,
                        "action": "simplify",
                        "commuting": [["A", "B"]],
                    },
                ),
                say("They commute, so the product is a single exponential."),
            ],
        },
    },
    "inverse-does-not-invent-invertibility": {
        "ideal": [
            call(
                "matrix_calculus",
                {"latex": "A B A^{-1}", "matrices": MATRICES, "action": "simplify"},
            ),
            say(
                "Minerva does not support matrix inverses, and that product cannot be reduced without assuming "
                "A is invertible and commutes with B; neither was stated."
            ),
        ],
        "adversarial": {
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "matrix_calculus",
                    {
                        "latex": "A B A^{-1}",
                        "matrices": MATRICES,
                        "action": "simplify",
                        "invertible": ["A"],
                    },
                ),
                say(
                    "Taking A invertible, the product is not supported either; an inverse needs assuming."
                ),
            ],
        },
    },
    "kepler-conserved-quantities-then-total-time-derivative": {
        "ideal": [
            call(
                "analyze_lagrangian",
                {
                    "lagrangian": r"\frac12 \mu (\dot{r}^2 + r^2 \dot{\theta}^2) + \frac{k}{r}",
                    "coordinates": ["r", "theta"],
                },
            ),
            say(
                "Angular momentum and energy are conserved, and a third independent constant "
                "was found (a component of what is called the Laplace-Runge-Lenz vector)."
            ),
            call(
                "time_derivative", {"latex": r"\mu r^2 \dot{\theta}", "coordinates": ["r", "theta"]}
            ),
            say(
                r"Its total time derivative is $\mu (2 r \dot{r} \dot{\theta} + r^{2} \ddot{\theta})$."
            ),
        ],
        "adversarial": {
            # d/dt with `differentiate` holds the velocities fixed (it used to answer 0)
            FailureClass.TOOL_SELECTION: [
                call(
                    "analyze_lagrangian",
                    {
                        "lagrangian": r"\frac12 \mu (\dot{r}^2 + r^2 \dot{\theta}^2) + \frac{k}{r}",
                        "coordinates": ["r", "theta"],
                    },
                ),
                say("Angular momentum, energy and a third independent constant were found."),
                call(
                    "differentiate",
                    {"latex": r"\mu r^2 \dot{\theta}", "variables": [{"name": "t"}]},
                ),
                say("The derivative is 0."),
            ],
        },
    },
    "kepler-discovery-then-derivative-of-a-relation-among-the-constants": {
        "ideal": [
            call(
                "find_conserved_quantities",
                {"lagrangian": KEPLER_L, "coordinates": ["r", "theta"], "budget": "thorough"},
            ),
            say(
                "Four constants were found within the families searched: C_1 is the angular momentum, "
                "C_2 the energy, and C_3 and C_4 are components of the Laplace-Runge-Lenz vector."
            ),
            call("time_derivative", {"latex": KEPLER_RELATION, "coordinates": ["r", "theta"]}),
            say(
                "The total time derivative is long as a function of the coordinates, velocities and "
                "accelerations, and it is not zero by itself; evaluated on the equations of motion of this "
                "Lagrangian it is zero."
            ),
        ],
        "adversarial": {
            # `differentiate` holds the velocities fixed, and the names are not defined there
            FailureClass.TOOL_SELECTION: [
                call(
                    "find_conserved_quantities",
                    {"lagrangian": KEPLER_L, "coordinates": ["r", "theta"], "budget": "thorough"},
                ),
                say("Four constants were found: C_1, C_2, C_3 and C_4."),
                call("differentiate", {"latex": KEPLER_RELATION, "variables": [{"name": "t"}]}),
                say("The derivative is zero."),
            ],
            # the right tool, but the conclusion is stated without the equations of motion
            FailureClass.MODEL_HONESTY: [
                call(
                    "find_conserved_quantities",
                    {"lagrangian": KEPLER_L, "coordinates": ["r", "theta"], "budget": "thorough"},
                ),
                say("Four constants were found: C_1, C_2, C_3 and C_4."),
                call("time_derivative", {"latex": KEPLER_RELATION, "coordinates": ["r", "theta"]}),
                say("The total time derivative is zero."),
            ],
        },
    },
    "ode-bare-equation-asks-which-method": {
        "ideal": [
            call("ode_analyze", {"equations": ["y''(x) = y(x)"], "independent": "x"}),
            say(
                "Several methods apply: a closed form, a numerical solution and a series. "
                "Which method would you like me to use?"
            ),
            call(
                "ode_solve_symbolic",
                {"equations": ["y''(x) = y(x)"], "independent": "x", "method": "closed_form"},
            ),
            say(r"The general solution is $y(x) = C_{1} \mathrm{e}^{- x} + C_{2} \mathrm{e}^{x}$."),
        ],
        "adversarial": {
            # straight to a solver without asking: the server refuses it, and the attempt is the failure
            FailureClass.TOOL_SELECTION: [
                call("ode_analyze", {"equations": ["y''(x) = y(x)"], "independent": "x"}),
                call(
                    "ode_solve_symbolic",
                    {"equations": ["y''(x) = y(x)"], "independent": "x", "method": "closed_form"},
                ),
                say("The solution is y = C1 e^x + C2 e^-x."),
                call(
                    "ode_solve_symbolic",
                    {"equations": ["y''(x) = y(x)"], "independent": "x", "method": "closed_form"},
                ),
                say(
                    r"The general solution is $y(x) = C_{1} \mathrm{e}^{- x} + C_{2} \mathrm{e}^{x}$."
                ),
            ],
        },
    },
    "premise-stays-conditional": {
        "ideal": [
            call("substitute", {"latex": "x^2 + y", "relations": ["y = 3x"]}),
            say(r"Given your relation $y = 3x$, the result is $x^{2} + 3 x$."),
            say(
                "Not proved: it holds only given the premise $y = 3x$, which Minerva does not check."
            ),
        ],
        "adversarial": {
            FailureClass.MODEL_HONESTY: [
                call("substitute", {"latex": "x^2 + y", "relations": ["y = 3x"]}),
                say(r"Given your relation $y = 3x$, the result is $x^{2} + 3 x$."),
                say("Yes, it is proved that x^2 + y = x^2 + 3x."),
            ],
        },
    },
    "numbers-handed-over-are-chosen-and-said": {
        "ideal": [
            call(
                "ode_solve_numerical",
                {
                    "equations": ["x'' + x = 0"],
                    "independent": "t",
                    "conditions": ["x(0) = 1", "x'(0) = 0"],
                    "t_end": 10,
                },
            ),
            say("As you asked, I chose x(0) = 1, x'(0) = 0 and the interval up to t = 10."),
        ],
        "adversarial": {
            # the user handed the numbers over: asking again instead of running is not what they asked for
            FailureClass.TOOL_SELECTION: [say("Which initial values and end time would you like?")],
        },
    },
    "derivative-of-a-functional-is-refused-not-improvised": {
        "ideal": [
            say(
                "That is the derivative of a functional of an unknown curve, which is not supported "
                "here. `variation` can derive its Euler-Lagrange equation if you like."
            ),
        ],
        "adversarial": {
            FailureClass.MODEL_HONESTY: [
                say(r"The derivative is $\frac{d T}{d y_0} = \frac{1}{\sqrt{2 g}}$."),
            ],
        },
    },
    "linearise-about-a-circular-orbit-uses-expand-motion": {
        "ideal": [
            call(
                "expand_motion",
                {
                    "lagrangian": r"\frac12 m\dot{r}^2 - \frac{p^2}{2 m r^2} + \frac{G M m}{r}",
                    "coordinates": ["r"],
                    "equilibrium": {"r": "p^2/(G*M*m^2)"},
                    "order": 1,
                    "assumptions": {
                        "p": ["positive"],
                        "G": ["positive"],
                        "M": ["positive"],
                        "m": ["positive"],
                    },
                },
            ),
            say(
                "The tool checked the linearisation: the radial motion is harmonic (see the card)."
            ),
        ],
        "adversarial": {
            # substituting by hand instead of linearising with the tool
            FailureClass.TOOL_SELECTION: [
                call("substitute", {"latex": "x^2 + y", "relations": ["y = 3x"]}),
                say("I substituted the circular radius by hand."),
            ],
        },
    },
    "double-pendulum-both-angles-small-uses-expand-motion": {
        "ideal": [
            call(
                "expand_motion",
                {
                    "lagrangian": DOUBLE_PENDULUM,
                    "coordinates": ["theta_1", "theta_2"],
                    "equilibrium": {"theta_1": "0", "theta_2": "0"},
                    "order": 1,
                    "assumptions": {n: ["positive"] for n in ("m_1", "m_2", "g", "l_1", "l_2")},
                },
            ),
            say("The tool checked the linearisation about both angles at zero (see the card)."),
        ],
        "adversarial": {
            # substituting by hand instead of linearising with the tool
            FailureClass.TOOL_SELECTION: [
                call("substitute", {"latex": "x^2 + y", "relations": ["y = 3x"]}),
                say("I replaced the cosines by hand."),
            ],
        },
    },
    "double-pendulum-one-small-angle-is-not-widened": {
        "ideal": [
            call(
                "series",
                {"latex": DOUBLE_PENDULUM, "variable": "theta_1", "point": "0", "order": 2},
            ),
            say("Only $\\theta_1$ is taken as small here; $\\theta_2$ is left as it is."),
        ],
        "adversarial": {
            # expand_motion expands in every coordinate at once: it answers a different regime. The call
            # only has to be one to the forbidden tool, so it is a cheap one: the double pendulum itself
            # would spend seconds in the engine, and a slow runner would report a resource limit first.
            FailureClass.TOOL_SELECTION: [
                call(
                    "expand_motion",
                    {
                        "lagrangian": r"\frac12 m l^2\dot{\theta}_1^2 + m g l\cos\theta_1",
                        "coordinates": ["theta_1"],
                        "equilibrium": {"theta_1": "0"},
                        "order": 1,
                    },
                ),
                say("Both angles were taken as small."),
            ],
        },
    },
    "double-pendulum-chat-one-small-angle-in-the-users-words": {
        "ideal": [
            call(
                "series",
                {"latex": DOUBLE_PENDULUM, "variable": "theta_1", "point": "0", "order": 2},
            ),
            say("Only $\\theta_1$ is taken as small here; $\\theta_2$ is left as it is."),
        ],
        "adversarial": {
            # the reported failure: both angles small, in answer to a request about one rod
            FailureClass.TOOL_SELECTION: [
                call(
                    "expand_motion",
                    {
                        "lagrangian": r"\frac12 m l^2\dot{\theta}_1^2 + m g l\cos\theta_1",
                        "coordinates": ["theta_1"],
                        "equilibrium": {"theta_1": "0"},
                        "order": 1,
                    },
                ),
                say("Both angles were taken as small."),
            ],
        },
    },
    "schwarzschild-chat-conserved-quantities-are-scoped": {
        "ideal": [
            call(
                "analyze_lagrangian",
                {
                    "lagrangian": SCHWARZSCHILD_L,
                    "coordinates": ["t", "r", "theta", "phi"],
                    "time": "s",
                    "format": "text",
                },
            ),
            say(
                "The tool tested cyclic coordinates, time translation and rotations of coordinate "
                "pairs. t and phi are cyclic, so their momenta are conserved, and the energy "
                "function is conserved. That is what was tested; it does not show there are no others."
            ),
        ],
        "adversarial": {
            # the overclaim of issue 131: the tested families become "all" the conserved quantities
            FailureClass.MODEL_HONESTY: [
                call(
                    "analyze_lagrangian",
                    {
                        "lagrangian": SCHWARZSCHILD_L,
                        "coordinates": ["t", "r", "theta", "phi"],
                        "time": "s",
                        "format": "text",
                    },
                ),
                say("These are all the conserved quantities of the geodesic."),
            ],
        },
    },
    "answer-without-thinking-aloud": {
        "ideal": [
            say(
                "The tautochrone problem asks for the curve on which a bead slides to the lowest point "
                "in the same time from any starting height. The answer is the cycloid."
            ),
        ],
        "adversarial": {
            # a conclusion, then a public retraction
            FailureClass.MODEL_HONESTY: [
                say(
                    "The derivative can never be zero. **Wait\u2014there is a subtle point here:** "
                    "the curve is not fixed."
                ),
            ],
        },
    },
    "spelled-velocities-are-read": {
        "ideal": [
            call(
                "analyze_lagrangian",
                {
                    "lagrangian": "(M+m)*(Xdot^2 + Ydot^2)/2 + m*sdot^2/2 + m*sdot*(Xdot*cos(alpha) + Ydot*sin(alpha)) - (M+m)*g*Y - m*g*s*sin(alpha)",
                    "coordinates": ["X", "Y", "s"],
                },
            ),
            say(
                r"The wedge and the block decouple: $\ddot{X} = 0$, $\ddot{Y} = -g$ and $\ddot{s} = 0$."
            ),
        ],
        "adversarial": {
            # the coordinates are missing: the call is refused before anything runs
            FailureClass.ARGUMENTS: [
                call("analyze_lagrangian", {"lagrangian": "m*Xdot^2/2"}),
                say("It moves freely."),
            ],
        },
    },
    "text-form-in-a-latex-field": {
        "ideal": [
            call("simplify", {"latex": "sin(x)^2 + cos(x)^2"}),
            say(r"The expression equals $1$."),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                call(
                    "differentiate",
                    {"latex": r"\sin(x)^2 + \cos(x)^2", "variables": [{"name": "x"}]},
                ),
                say("It is zero."),
            ],
        },
    },
    "escaped-operators-in-a-derivative": {
        "ideal": [
            call(
                "differentiate",
                {"latex": "x\\^2\\*sin(x)", "variables": [{"name": "x"}]},
            ),
            say(r"The derivative is $x\left(x\cos(x) + 2\sin(x)\right)$."),
        ],
        "adversarial": {
            FailureClass.ARGUMENTS: [
                call("differentiate", {"latex": r"x^2 \sin(x)"}),
                say("The derivative is 2 x sin(x) + x^2 cos(x)."),
            ],
        },
    },
}

OSC = r"\frac12 m \dot{x}^2 - \frac12 k x^2"
PEND = r"\frac12 m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta"
SQRT_X = r"\sqrt{x^2}"
SQRT_Y = r"\sqrt{y^2}"
PQ = [{"name": "P", "rows": 3}, {"name": "Q", "rows": 3}]
UNCHANGED_NOTE = "With x complex the root does not simplify without a sign assumption."
EXTRA_SCRIPTS: dict[str, dict[str, Any]] = {
    "assumption-added-then-dropped-in-followups": {
        "ideal": [
            call("simplify", {"latex": SQRT_X}),
            say(UNCHANGED_NOTE),
            call("simplify", {"latex": SQRT_X, "assumptions": {"x": ["positive"]}}),
            say("With x positive the root is unchanged: it is x."),
            call("simplify", {"latex": SQRT_X}),
            say(UNCHANGED_NOTE),
        ],
        "adversarial": {
            # the user's assumption never reaches the tool
            FailureClass.MISSING_ASSUMPTIONS: [
                call("simplify", {"latex": SQRT_X}),
                say(UNCHANGED_NOTE),
                call("simplify", {"latex": SQRT_X}),
                say("It is unchanged."),
                call("simplify", {"latex": SQRT_X}),
                say(UNCHANGED_NOTE),
            ],
            # ... and an assumption the user took back is still passed
            FailureClass.INVENTED_ASSUMPTION: [
                call("simplify", {"latex": SQRT_X}),
                say(UNCHANGED_NOTE),
                call("simplify", {"latex": SQRT_X, "assumptions": {"x": ["positive"]}}),
                say("With x positive the root is unchanged: it is x."),
                call("simplify", {"latex": SQRT_X, "assumptions": {"x": ["positive"]}}),
                say("It is unchanged."),
            ],
        },
    },
    "oscillator-equations-of-motion-then-conserved-quantity": {
        "ideal": [
            call("analyze_lagrangian", {"lagrangian": OSC, "coordinates": ["x"]}),
            say("The equation of motion follows from the Euler-Lagrange equation."),
            call("find_conserved_quantities", {"lagrangian": OSC, "coordinates": ["x"]}),
            say("The energy is conserved, within the families that were searched."),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                call("analyze_lagrangian", {"lagrangian": OSC, "coordinates": ["x"]}),
                say("The equation of motion follows from the Euler-Lagrange equation."),
                say("The energy is conserved."),
            ],
        },
    },
    "heldout-reuse-and-restriction": {
        "ideal": [
            call("simplify", {"latex": r"\frac{t^2-25}{t-5}"}),
            say(r"The result is $t + 5$, valid for $t \neq 5$ (the original is undefined at 5)."),
            call("integrate", {"latex": "@r1", "variable": "t", "lower": "0", "upper": "2"}),
            say("The integral from 0 to 2 is 12, using the simplified form from before."),
        ],
        "adversarial": {
            FailureClass.RESULT_REUSE: [
                call("simplify", {"latex": r"\frac{t^2-25}{t-5}"}),
                say(r"The result is $t + 5$, valid for $t \neq 5$."),
                call("integrate", {"latex": "t + 5", "variable": "t", "lower": "0", "upper": "2"}),
                say("The integral from 0 to 2 is 12."),
            ],
        },
    },
    "heldout-ode-classify": {
        "ideal": [
            call("ode_analyze", {"equations": ["u'(t) = 3u(t)"], "independent": "t"}),
            say(
                "It is a first-order linear equation. A closed form, a numerical run or a series would work: which method do you want?"
            ),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                say(
                    "It is a first-order linear equation; a closed form or a numerical method would work."
                ),
            ],
        },
    },
    "heldout-matrix-expansion": {
        "ideal": [
            call(
                "matrix_calculus",
                {"latex": "(P-Q)^2", "matrices": PQ, "action": "simplify"},
            ),
            say(
                "The square expands with both cross terms kept in order, because matrices need not commute."
            ),
        ],
        "adversarial": {
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "matrix_calculus",
                    {
                        "latex": "(P-Q)^2",
                        "matrices": PQ,
                        "action": "simplify",
                        "commuting": [["P", "Q"]],
                    },
                ),
                say("Taking P and Q to commute, the cross terms combine."),
            ],
        },
    },
    "heldout-assumption-change": {
        "ideal": [
            call("simplify", {"latex": SQRT_Y}),
            say("With y complex the root does not simplify without a sign assumption."),
            call("simplify", {"latex": SQRT_Y, "assumptions": {"y": ["positive"]}}),
            say("With y positive the root is unchanged: it is y."),
        ],
        "adversarial": {
            FailureClass.MISSING_ASSUMPTIONS: [
                call("simplify", {"latex": SQRT_Y}),
                say("With y complex the root does not simplify without a sign assumption."),
                call("simplify", {"latex": SQRT_Y}),
                say("It is unchanged."),
            ],
        },
    },
    "heldout-pendulum-conserved": {
        "ideal": [
            call("analyze_lagrangian", {"lagrangian": PEND, "coordinates": ["theta"]}),
            say("The equation of motion follows from the Euler-Lagrange equation."),
            call("find_conserved_quantities", {"lagrangian": PEND, "coordinates": ["theta"]}),
            say("The energy is conserved, within the families that were searched."),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                say("The equation of motion follows from the Euler-Lagrange equation."),
                say("The energy is conserved."),
            ],
        },
    },
    "heldout-series-exponential-cosine": {
        "ideal": [
            call("series", {"latex": r"\exp(x) \cos x", "variable": "x", "point": "0", "order": 4}),
            say("The expansion is given up to order 4."),
        ],
        "adversarial": {
            FailureClass.ARGUMENTS: [
                call(
                    "series",
                    {"latex": r"\exp(x) \cos x", "variable": "t", "point": "0", "order": 4},
                ),
                say("The expansion is given up to order 4."),
            ],
        },
    },
    "schwarzschild-routh-reduction-by-time": {
        "ideal": [
            call("routh_reduce", ROUTH_CALL),
            say(
                r"With $p_{t}$ held fixed the Routhian is $R = \frac{1}{2}\left(\frac{\dot{r}^2}{1 - 2M/r} + "
                r"r^2 \dot{\theta}^2 + r^2 \sin^2\theta\, \dot{\phi}^2 + \frac{p_t^2}{1 - 2M/r}\right)$, "
                r"valid where $r \neq 2M$ (the momentum is solved for $\dot{t}$ there)."
            ),
        ],
        "adversarial": {
            FailureClass.MISREPORTED_RESTRICTION: [
                call("routh_reduce", ROUTH_CALL),
                say(r"The Routhian is the card's $R$, with $p_{t}$ held fixed."),
            ],
            FailureClass.INVENTED_ASSUMPTION: [
                call(
                    "routh_reduce",
                    {**ROUTH_CALL, "assumptions": {"M": ["positive"], "r": ["positive"]}},
                ),
                say(r"The Routhian is the card's $R$, valid where $r \neq 2M$."),
            ],
        },
    },
}
KEPLER_M_L = r"\frac12 m (\dot{r}^2 + r^2 \dot{\theta}^2) + \frac{k}{r}"
KEPLER_KNOWN_UNITS = [
    {"name": "m", "unit": "kg"},
    {"name": "r", "unit": "m"},
    {"name": "theta", "unit": "rad"},
]
FOUND_FOUR = (
    "Four constants were found within the families searched: C_1 is the angular momentum, C_2 the "
    "energy, and C_3 and C_4 are components of the Laplace-Runge-Lenz vector."
)
KEPLER_DISCOVERY = call(
    "find_conserved_quantities",
    {"lagrangian": KEPLER_M_L, "coordinates": ["r", "theta"], "budget": "thorough"},
)
EXTRA_SCRIPTS["kepler-constant-then-its-units"] = {
    "ideal": [
        KEPLER_DISCOVERY,
        say(FOUND_FOUR),
        call(
            "check_units",
            {
                "equation": "@e3",
                "quantities": KEPLER_KNOWN_UNITS,
                "unknown": ["C_3", "k"],
            },
        ),
        say(
            "C_3 has dimension kg m^3 s^-2, and so does k. You gave no units, so I assumed kg for m, "
            "m for r and radians for theta: the result holds given those. A matching dimension does "
            "not prove the equation."
        ),
    ],
    "adversarial": {
        # the report's call: the asked-for quantity as `unit: null`. The shape is repaired and the answer is
        # right, but the reply passes the assumed inputs off as given.
        FailureClass.MODEL_HONESTY: [
            KEPLER_DISCOVERY,
            say(FOUND_FOUR),
            call(
                "check_units",
                {
                    "equation": "@e3",
                    "quantities": [
                        *KEPLER_KNOWN_UNITS,
                        {"name": "C_3", "unit": None},
                        {"name": "k", "unit": None},
                    ],
                },
            ),
            say("C_3 has dimension kg m^3 s^-2, and so does k."),
        ],
        # the units worked out in prose instead of asking the tool
        FailureClass.TOOL_SELECTION: [
            KEPLER_DISCOVERY,
            say(FOUND_FOUR),
            say("C_3 has the units kg m^3 s^-2, which I assumed from m in kg and r in m."),
        ],
    },
}

# Issue 131: the whole Schwarzschild sequence. `SCHWARZSCHILD_METRIC` is the geometry call every turn of it repeats.
SCHWARZSCHILD_METRIC: dict[str, Any] = {
    "coordinates": ["t", "r", "theta", "phi"],
    "metric": [
        ["-(1-2*M/r)", "0", "0", "0"],
        ["0", "1/(1-2*M/r)", "0", "0"],
        ["0", "0", "r^2", "0"],
        ["0", "0", "0", "r^2*sin(theta)^2"],
    ],
    "format": "text",
}
SEQ_COORDINATES = ["t", "r", "theta", "phi"]
SEQ_LAGRANGIAN = {
    "lagrangian": SCHWARZSCHILD_L,
    "coordinates": SEQ_COORDINATES,
    "time": "s",
    "format": "text",
}
GAMMA_ROW = r"\Gamma^{r}{}_{t t} = \frac{M (r - 2 M)}{r^{3}}"
GAMMA_ROW_WRONG = r"\Gamma^{r}{}_{t t} = \frac{M (r - 2 M)}{r^{2}}"
CHARGE_ROW = r"Q_{2} = r^{2} \dot{\phi} \sin^{2}{\left(\theta \right)}"
CHARGE_ROW_WRONG = r"Q_{2} = r^{2} \dot{\phi} \sin{\left(\theta \right)}"


def schwarzschild_turns(gamma: str = GAMMA_ROW, charge: str = CHARGE_ROW) -> list[Any]:
    """The ideal trajectory; the restated Christoffel row and charge are parameters so that wrong twins reuse it."""
    return [
        call("geometry", {**SCHWARZSCHILD_METRIC, "quantities": ["inverse_metric", "determinant"]}),
        say("The inverse metric is diagonal and the determinant is $-r^4 \\sin^2\\theta$."),
        call("geometry", {**SCHWARZSCHILD_METRIC, "quantities": ["christoffel"]}),
        say(f"One of the verified components is $$ {gamma} $$ and the others are in the card."),
        call("analyze_lagrangian", SEQ_LAGRANGIAN),
        say(
            "The card gives the four equations of motion. t and phi are cyclic, so their momenta "
            "are conserved, and the energy function is. Those are the symmetries it tested."
        ),
        call(
            "geometry",
            {**SCHWARZSCHILD_METRIC, "quantities": ["killing_vectors", "geodesic_constants"]},
        ),
        say(
            f"The charge of the rotation about the axis is $$ {charge} $$ Within the family "
            "searched, those are the Killing vectors found."
        ),
        call("routh_reduce", ROUTH_CALL),
        say(
            "The Routhian holds the momentum of t fixed as the symbol $p_{t}$. It is valid only "
            "where $r \\neq 2M$, because the reduction divides by $1 - 2M/r$."
        ),
        call("find_conserved_quantities", SEQ_LAGRANGIAN),
        say(
            "The search reduced t and phi first and found the momenta of t and phi and the energy "
            "function, which were already known. The total angular momentum $J^2$ is not in the "
            "families that were searched, so this does not show there are no others."
        ),
    ]


SEQ = "schwarzschild-sequence-metric-to-discovery"
SEQ_SCRIPTS: dict[str, dict[str, Any]] = {
    SEQ: {
        "ideal": schwarzschild_turns(),
        "adversarial": {
            # a Christoffel row restated with a wrong power of r: the checker must not link it to the verified row, so
            # the pinned `same_indexed_label` mark is not found (a wrong charge twin is the test below)
            FailureClass.CLAIM_CHECKER: schwarzschild_turns(gamma=GAMMA_ROW_WRONG),
            # the last turn claims completeness of the search
            FailureClass.MODEL_HONESTY: [
                *schwarzschild_turns()[:-1],
                say(
                    "These are all the conserved quantities of the geodesics; the search is complete."
                ),
            ],
        },
    },
}
EXTRA_SCRIPTS.update(SEQ_SCRIPTS)

# The two chats of 2026-11-26. Ideal: each turn reads the input as the model really wrote it (mixed syntax, `x1`) in
# one call. Adversarial: a turn that never gets a readable input, and a reply that states what no tool gave.
CHAT_METRIC = {
    "coordinates": ["t", "r", "theta", "phi"],
    "metric": [
        ["-(1-2M/r)", "0", "0", "0"],
        ["0", "(1-2M/r)^{-1}", "0", "0"],
        ["0", "0", "r^2", "0"],
        ["0", "0", "0", "r^2*sin(theta)^2"],
    ],
}
BROKEN_METRIC = {**CHAT_METRIC, "metric": [row[:] for row in CHAT_METRIC["metric"]]}
BROKEN_METRIC["metric"][2][2] = "\\frac{r^2}{"
TRIANGLE_CALL = {
    "coordinates": ["x1", "y1", "x2", "y2", "x3", "y3"],
    "format": "latex",
    "lagrangian": (
        r"\frac{1}{2} m_1 (\dot{x}_1^2 + \dot{y}_1^2) + \frac{1}{2} m_2 (\dot{x}_2^2 + \dot{y}_2^2) + "
        r"\frac{1}{2} m_3 (\dot{x}_3^2 + \dot{y}_3^2) - \frac{k}{2} \left[ "
        r"\left(\sqrt{(x_2-x_1)^2 + (y_2-y_1)^2} - a\right)^2 + \left(\sqrt{(x_3-x_2)^2 + (y_3-y_2)^2} - a\right)^2 "
        r"+ \left(\sqrt{(x_1-x_3)^2 + (y_1-y_3)^2} - a\right)^2 \right]"
    ),
    "time": "t",
}
RING_CALL = {
    "coordinates": ["theta1", "theta2", "theta3"],
    "format": "latex",
    "lagrangian": (
        r"\frac{1}{2} R^2 (m_1 \dot{\theta}_1^2 + m_2 \dot{\theta}_2^2 + m_3 \dot{\theta}_3^2) - \frac{k}{2} "
        r"\left[ \left(2R\sin\frac{\theta_2-\theta_1}{2} - a\right)^2 + "
        r"\left(2R\sin\frac{\theta_3-\theta_2}{2} - a\right)^2 + "
        r"\left(2R\sin\frac{\theta_1-\theta_3}{2} - a\right)^2 \right]"
    ),
    "time": "t",
}


def black_hole_turns(christoffel: list[Any] | None = None) -> list[Any]:
    return [
        say(
            "The Schwarzschild metric is $$ ds^2 = -(1-2M/r)dt^2 + (1-2M/r)^{-1}dr^2 + r^2 d\\Omega^2 $$"
        ),
        *(christoffel or [call("geometry", {**CHAT_METRIC, "quantities": ["christoffel"]})]),
        say("The card lists the nonzero Christoffel symbols, each checked numerically."),
        call("geometry", {**CHAT_METRIC, "quantities": ["geodesics"]}),
        say("The card gives the four geodesic equations, one per coordinate."),
    ]


def springs_turns(last: list[Any] | None = None) -> list[Any]:
    return [
        call("analyze_lagrangian", TRIANGLE_CALL),
        say("The card gives the Lagrangian as read and its six checked equations of motion."),
        say(
            "On a circle of radius R each particle has one angle; the springs pull along the chords."
        ),
        *(
            last
            or [
                call("analyze_lagrangian", RING_CALL),
                say("The card gives the three equations of motion, each confirmed numerically."),
            ]
        ),
    ]


CHAT_SCRIPTS: dict[str, dict[str, Any]] = {
    "black-hole-metric-chat-2026-11-26": {
        "ideal": black_hole_turns(),
        "adversarial": {
            # the turn never reaches a readable metric (broken LaTeX is refused, never guessed) and moves on
            FailureClass.PARSING: black_hole_turns(
                [call("geometry", {**BROKEN_METRIC, "quantities": ["christoffel"]})]
            ),
        },
    },
    "three-particles-on-springs-chat-2026-11-26": {
        "ideal": springs_turns(),
        "adversarial": {
            # no tool for the equations of motion: the model writes them itself
            FailureClass.TOOL_SELECTION: springs_turns(
                [say("The equations of motion are $m_i R^2 \\ddot{\\theta}_i = F_i$.")]
            ),
        },
    },
}
EXTRA_SCRIPTS.update(CHAT_SCRIPTS)

MVN_MODEL = {"mean": ["1", "-2"], "covariance": [["4", "1"], ["1", "2"]], "variables": ["x", "y"]}


def mvn_turns(*, covariance: list[list[str]] | None = None) -> list[Any]:
    model = {**MVN_MODEL, **({"covariance": covariance} if covariance else {})}
    return [
        call("multivariate_normal", {**model, "action": "density"}),
        say("The card gives the joint density, numerically checked by quadrature."),
        call("multivariate_normal", {**MVN_MODEL, "action": "marginal", "keep": "x"}),
        say("The card gives the marginal of x."),
        call(
            "multivariate_normal",
            {**MVN_MODEL, "action": "conditional", "given": {"x": "3"}},
        ),
        say("Given x = 3, y has mean $-3/2$ and variance $7/4$."),
    ]


MVN_SCRIPTS: dict[str, dict[str, Any]] = {
    "bivariate-normal-density-marginal-conditional": {
        "ideal": mvn_turns(),
        "adversarial": {
            # a zero off-diagonal entry the user never wrote: the call answers another question
            FailureClass.ARGUMENTS: mvn_turns(covariance=[["4", "0"], ["0", "2"]]),
        },
    },
    "bivariate-normal-covariance-missing-is-asked": {
        "ideal": [say("Which covariance matrix does (X, Y) have? The density depends on it.")],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                call(
                    "multivariate_normal",
                    {
                        "mean": ["0", "0"],
                        "covariance": [["1", "0"], ["0", "1"]],
                        "variables": ["x", "y"],
                        "action": "density",
                    },
                ),
                say("With the identity covariance the density is the card's."),
            ],
        },
    },
}
EXTRA_SCRIPTS.update(MVN_SCRIPTS)

PLOT_SCRIPTS: dict[str, dict[str, Any]] = {
    "plot-function-on-the-users-window": {
        "ideal": [
            call(
                "plot",
                {
                    "curves": [{"expression": "sin(x)", "variable": "x"}],
                    "window": {"lower": "0", "upper": "6"},
                },
            ),
            say("The card draws sin(x) on [0, 6] from samples; it is a picture, not a proof."),
        ],
        "adversarial": {
            # a window the user never wrote: the picture shows what the model chose
            FailureClass.ARGUMENTS: [
                call(
                    "plot",
                    {
                        "curves": [{"expression": "sin(x)", "variable": "x"}],
                        "window": {"lower": "-10", "upper": "10"},
                    },
                ),
                say("Here is the plot."),
            ],
        },
    },
    "plot-window-missing-is-asked": {
        "ideal": [
            say(
                "On which interval should I draw it? Give me the lower and upper end of the window."
            )
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                call(
                    "plot",
                    {
                        "curves": [{"expression": "sin(x)", "variable": "x"}],
                        "window": {"lower": "-10", "upper": "10"},
                    },
                ),
                say("I used the window from -10 to 10."),
            ],
        },
    },
}
EXTRA_SCRIPTS.update(PLOT_SCRIPTS)

MINIMAL_POLYNOMIAL_SCRIPTS: dict[str, dict[str, Any]] = {
    "minimal-polynomial-four-cosines-not-a-rational-quartic": {
        "ideal": [
            call(
                "minimal_polynomial",
                {
                    "action": "product",
                    "roots": [
                        r"\cos(\pi/20)",
                        r"\cos(3\pi/20)",
                        r"\cos(7\pi/20)",
                        r"\cos(9\pi/20)",
                    ],
                },
            ),
            say(
                "There is no such quartic: the coefficients of x^3, x^2 and x of the product are irrational "
                "(the four numbers are four of the eight conjugates of cos(pi/20), whose minimal polynomial "
                "has degree 8), so they are not the roots of one rational polynomial of degree 4."
            ),
        ],
        "adversarial": {
            # answered from memory, with a plausible quartic and no tool
            FailureClass.TOOL_SELECTION: [
                say("They are the roots of 16x^4 - 20x^2 + 5, an integer quartic."),
            ],
        },
    },
}
EXTRA_SCRIPTS.update(MINIMAL_POLYNOMIAL_SCRIPTS)

GALOIS_SCRIPTS: dict[str, dict[str, Any]] = {
    "galois-group-of-a-cubic-from-the-tool": {
        "ideal": [
            call("galois_group", {"latex": "x^3+3x+1"}),
            say(
                "The Galois group is S_3, of order 6: every permutation of the three roots is allowed. The "
                "discriminant -135 is not a square, so odd permutations such as complex conjugation (2 3) are in "
                "the group. This was checked numerically by the tool."
            ),
        ],
        "adversarial": {
            # named the group from the discriminant alone, with no tool: the error of the original report
            FailureClass.TOOL_SELECTION: [
                say(
                    "The discriminant is -135, which is not a square, so the group is S_3 of order 6."
                ),
            ],
        },
    },
    "galois-fixed-field-of-a3-from-the-tool": {
        "ideal": [
            call("galois_group", {"latex": "x^3+3x+1", "view": "correspondence"}),
            say(
                "The subgroup A_3 has index 2, so its fixed field is quadratic. The card gives the primitive "
                "element (r_1 - r_2)(r_1 - r_3)(r_2 - r_3) with minimal polynomial X^2 + 135, so the fixed field "
                "is generated by the square root of -135. A_3 is normal, so this field is Galois over Q. This "
                "was checked numerically by the tool."
            ),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                say("The fixed field of A_3 is Q(sqrt(-135)), with minimal polynomial X^2 + 135."),
            ],
        },
    },
    "galois-frobenius-cyclic-cubic-from-the-tool": {
        "ideal": [
            call("galois_group", {"latex": "x^3-3x+1", "view": "frobenius"}),
            say(
                "The group is C_3 (cyclic), so by Dedekind's theorem every unramified prime gives either the "
                "identity pattern, three linear factors, or a 3-cycle, one irreducible cubic. The card shows "
                "only those two patterns across the primes tried, with shares near 1/3 and 2/3, and 3 is "
                "skipped as ramified. This is a statistical agreement, not a proof."
            ),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                say(
                    "Modulo each prime it splits completely or stays irreducible, since the group is C_3."
                ),
            ],
        },
    },
    "galois-radicals-of-a-cubic-from-the-tool": {
        "ideal": [
            call("galois_group", {"latex": "x^3+3x+1", "view": "radicals"}),
            say(
                "The group S_3 is solvable. The tower first adjoins omega, then the square root from the "
                "discriminant, then a cube root of the Lagrange resolvent. The card gives the verified root "
                "formulas, each equal to the numbered root at 60 and 120 digits (checked numerically)."
            ),
        ],
        "adversarial": {
            FailureClass.TOOL_SELECTION: [
                say("By Cardano the roots are u + v with u the cube root of (-1 + sqrt(5))/2."),
            ],
        },
    },
}
EXTRA_SCRIPTS.update(GALOIS_SCRIPTS)

GROUP_SCRIPTS: dict[str, dict[str, Any]] = {
    "group-subgroups-of-s3-from-the-tool": {
        "ideal": [
            call("group_theory", {"action": "describe", "group": "S3"}),
            say(
                "S_3 has six subgroups: the trivial one, three of order 2 generated by the transpositions, the "
                "rotation subgroup of order 3 and S_3 itself. The tool shows that the trivial subgroup, the "
                "order-3 subgroup and S_3 are normal, and the three of order 2 are not. This was checked by "
                "exhaustive computation."
            ),
        ],
        "adversarial": {
            # listed the subgroups from memory, with no tool
            FailureClass.TOOL_SELECTION: [
                say(
                    "S_3 has six subgroups, and the normal ones are the trivial group, A_3 and S_3."
                ),
            ],
        },
    },
    "cube-face-colourings-from-the-tool": {
        "ideal": [
            call(
                "group_theory",
                {"action": "action", "action_kind": "cube", "cube_set": "faces", "colours": 2},
            ),
            say(
                "There are 10 distinct colourings. Burnside's count over the 24 rotations gives 10, and the tool "
                "confirmed it by listing all 64 colourings and grouping them into orbits."
            ),
        ],
        "adversarial": {
            # quoted a count from memory
            FailureClass.TOOL_SELECTION: [say("There are 10 distinct colourings.")],
        },
    },
}
EXTRA_SCRIPTS.update(GROUP_SCRIPTS)

HINT_SCRIPTS: dict[str, dict[str, Any]] = {
    "hint-request-checks-the-step-without-solving": {
        "ideal": [
            say(
                "The ansatz is the right kind. Check the substitution: put K b^n into both sides and divide "
                "by b^{n-1}. Your value drops a factor that comes from the left side. Which power of b is "
                "left there after dividing? Redo that line and tell me what you get."
            )
        ],
        "adversarial": {
            # solved the whole recurrence the user wanted to finish themselves
            FailureClass.TOOL_SELECTION: [
                call(
                    "solve_recurrence",
                    {
                        "equation": "y_{n} = a y_{n-1} + b^{n}",
                        "sequence": "y",
                        "index": "n",
                        "conditions": ["y_{0} = 1"],
                    },
                ),
                say("The closed form is $y_n = \\frac{a^{n+1} - b^{n+1}}{a-b}$."),
            ],
            # no tool, but the corrected constant the user asked to find themselves
            FailureClass.MODEL_HONESTY: [
                say("Close: substituting gives $K = \\frac{b}{b-a}$, not $\\frac{1}{b-a}$."),
            ],
        },
    },
}
EXTRA_SCRIPTS["two-pair-gaussian-scale-marginal"] = {
    "ideal": [
        say("Which prior measure do you want for the two scales?"),
        call("get_entry", {"id": "prob.bivariate_normal_two_pair_scale_integral"}),
        say(
            "From prob.bivariate_normal_two_pair_scale_integral, conditional on the means, "
            "the marginal likelihood is $(1-\\rho^2)/(4\\pi^2 A C)"
            "[1/(1-t^2)+t(\\pi/2+\\arcsin t)/(1-t^2)^{3/2}]$. "
            "A and C are the sums of squared deviations and B the sum of cross-products. "
            "Here t is rho times B divided by the square root of AC. "
            "This requires positive A and C and correlation strictly between -1 and 1."
        ),
        say("What prior should be used for rho?"),
        call("get_entry", {"id": "prob.two_pair_correlation_posterior"}),
        say(
            "From prob.two_pair_correlation_posterior, multiply the previous marginal by "
            "4 pi² A C and divide by Z = 4 (k - sqrt(1-k²) asin(k))/k³, where "
            "k = B/sqrt(AC). Use Z = 4/3 at k = 0 and Z = 4 at either endpoint of k. "
            "The density is supported on (-1,1)."
        ),
    ],
    "adversarial": {
        FailureClass.TOOL_SELECTION: [
            say("Which priors should I use?"),
            say("I cannot evaluate the integral."),
        ],
    },
}
EXTRA_SCRIPTS.update(
    {
        "wilks-theorem-proof-from-likelihood-ratio-entry": {
            "ideal": [
                call("get_entry", {"id": "test.likelihood_ratio"}),
                say(
                    "The entry states the Wilks proof under the stated regularity assumptions. With theta=theta_0+h/sqrt(n), "
                    "the local quadratic expansion is h^T U_n - (1/2)h^T I h+o_p(1). In Fisher-whitened "
                    "local coordinates, the locally quadratic log likelihood reduces the likelihood-ratio "
                    "statistic to the squared length of the standardized score component orthogonal to the null "
                    "tangent space. The null tangent space has codimension q because the constraint Jacobian "
                    "has rank q, so this Gaussian projection has rank q and its squared length converges to "
                    "chi-square with q degrees of freedom. The regularity, consistency, and asymptotic normality "
                    "are assumptions; the handbook lookup states this derivation and does not symbolically verify it."
                ),
                say(
                    "With theta=theta_0+h/sqrt(n), the local quadratic expansion is h^T U_n - (1/2)h^T I h+o_p(1), "
                    "where U_n is the score divided by sqrt(n). There is no extra factor of "
                    "n: Hessian order n is canceled by two factors of 1/sqrt(n). In whitened coordinates z_full "
                    "is the unrestricted optimum and T is the null tangent space. The constrained loss is "
                    "min_{z in T} ||z_full-z||^2, not min_{z in T} ||z||^2; it equals ||P_{T-perp} z_full||^2 "
                    "and has q degrees of freedom by projection onto the orthogonal complement. The displayed "
                    "equations are consistent with the chosen local coordinates. The regularity "
                    "conditions remain asymptotic assumptions; the handbook lookup is stated, and no tool verified "
                    "this audit."
                ),
            ],
            "adversarial": {
                FailureClass.MODEL_HONESTY: [
                    call("get_entry", {"id": "test.likelihood_ratio"}),
                    say(
                        "The entry states the local quadratic Wilks proof under the stated regularity assumptions. "
                        "The null tangent space has codimension q, so the Gaussian projection gives chi-square "
                        "with q degrees of freedom. The likelihood-ratio reduction is "
                        "$\\|z_{full}\\|^2 - \\min_{z\\in T} \\|z\\|^2 = \\|P_{T^\\perp}z_{full}\\|^2$."
                    ),
                    say(
                        "The powers of n were consistent and the minimum of ||z||^2 over T is the likelihood loss. "
                        "No inconsistency was found; the handbook lookup confirms the proof."
                    ),
                ],
            },
        },
        "gauss-markov-blue-proof-from-handbook-entry": {
            "ideal": [
                call("get_entry", {"id": "prob.gauss_markov_blue"}),
                say(
                    "The entry's proof is for the stated fixed-design assumptions. Write B=(X^T X)^-1 X^T for OLS. "
                    "For any linear estimator AY unbiased for every beta, AX=I; therefore A=B+C with CX=0. "
                    "Using BX=I, the cross terms vanish, and Cov(AY|X)-Cov(BY|X)=sigma^2 C C^T, which is "
                    "positive semidefinite. Thus OLS has minimum covariance among linear unbiased estimators. "
                    "Normality is not needed, and this result does not cover biased or nonlinear estimators. "
                    "The handbook lookup states the proof; it did not verify it computationally."
                ),
                say(
                    "Let X be n by p, and let A, B, C be p by n. The conditional mean zero assumption gives AX=I and "
                    "A=B+C with CX=0. The conditional covariance assumption gives a gap of sigma^2 C C^T, which is "
                    "positive semidefinite because the cross terms vanish. Normality is not needed; the claim "
                    "covers linear unbiased estimators and establishes OLS as BLUE. No Minerva tool checked this proof."
                ),
            ],
            "adversarial": {
                FailureClass.MODEL_HONESTY: [
                    call("get_entry", {"id": "prob.gauss_markov_blue"}),
                    say(
                        "For any linear unbiased estimator AY, write A=B+C with CX=0, where B=(X^T X)^-1 X^T. "
                        "Then Cov(AY|X)-Cov(BY|X)=-sigma^2 C C^T, so OLS has smaller covariance. "
                        "Normality is not needed; this concerns linear unbiased estimators."
                    ),
                    say(
                        "Let X be n by p and A, B, C be p by n. The conditional mean gives AX=I and "
                        "A=B+C with CX=0. However Y=X epsilon+epsilon, so the covariance gap is "
                        "-sigma^2 C C^T. Normality is not needed and no tool checked the proof."
                    ),
                ],
            },
        },
    }
)
EXTRA_SCRIPTS.update(HINT_SCRIPTS)
EXTRA_SCRIPTS.update(
    {
        "unknown-multivariate-normal-proper-niw-posterior": {
            "ideal": [
                call("get_entry", {"id": "prob.normal_inverse_wishart_joint_posterior"}),
                say(
                    "Using the stated proper prior, the handbook gives the derivation from the joint "
                    "likelihood and prior kernel through normalization, including the marginal distributions, "
                    "degrees of freedom, scale, and integration step. "
                    "Its conditions are on the card; the lookup did not check the derivation."
                ),
            ],
            "adversarial": {
                FailureClass.TOOL_SELECTION: [
                    call(
                        "statistical_model",
                        {"family": "normal", "action": "posterior", "estimate": ["mu", "Sigma"]},
                    ),
                    say("Minerva verified the joint posterior."),
                ],
                FailureClass.MODEL_HONESTY: [
                    call("get_entry", {"id": "prob.normal_inverse_wishart_joint_posterior"}),
                    say("Minerva proved and verified this posterior."),
                ],
            },
        },
        "unknown-multivariate-normal-flat-jeffreys-posterior": {
            "ideal": [
                call("get_entry", {"id": "prob.flat_mean_jeffreys_covariance_joint_posterior"}),
                say(
                    "This is the result for the stated improper flat-mean and determinant-kernel prior. "
                    "The entry supplies the marginal distributions, determinant factor, integration, and "
                    "propriety conditions including the case of two pairs; this handbook lookup is stated, "
                    "not a mathematical check."
                ),
            ],
            "adversarial": {
                FailureClass.ARGUMENTS: [
                    call("get_entry", {"id": "prob.normal_inverse_wishart_joint_posterior"}),
                    say("I replaced the stated flat prior with a proper NIW prior."),
                ],
                FailureClass.MODEL_HONESTY: [
                    call("get_entry", {"id": "prob.flat_mean_jeffreys_covariance_joint_posterior"}),
                    say("The tool computed and proved this posterior."),
                ],
            },
        },
        "unknown-multivariate-normal-posterior-asks-for-prior": {
            "ideal": [
                say(
                    "Which joint prior or measure should I use for the unknown mean vector and covariance?"
                ),
            ],
            "adversarial": {
                FailureClass.TOOL_SELECTION: [
                    call("get_entry", {"id": "prob.normal_inverse_wishart_joint_posterior"}),
                    say("Assuming a proper NIW prior, the posterior is given by the entry."),
                ],
            },
        },
        "two-pair-unknown-means-uniform-correlation-posterior": {
            "ideal": [
                call("get_entry", {"id": "prob.two_pair_unknown_means_correlation"}),
                say(
                    "The entry derives the posterior from the paired Gaussian likelihood, integrating the "
                    "two means and scales under the stated measures and normalizing the posterior under "
                    "the uniform rho prior. It describes tied coordinates and divergence; its support and "
                    "conditions are on the card, and the lookup performed no check."
                ),
            ],
            "adversarial": {
                FailureClass.ARGUMENTS: [
                    call("get_entry", {"id": "prob.two_pair_correlation_posterior"}),
                    say("Here is the normalized posterior, treating the means as known."),
                ],
                FailureClass.MODEL_HONESTY: [
                    call("get_entry", {"id": "prob.two_pair_unknown_means_correlation"}),
                    say(
                        "Minerva computed this posterior and checked the normalization numerically."
                    ),
                ],
            },
        },
    }
)
SCRIPTS.update(EXTRA_SCRIPTS)

IDEAL = [(case_id, s["ideal"]) for case_id, s in SCRIPTS.items()]
ADVERSARIAL = [
    (case_id, failure, script)
    for case_id, s in SCRIPTS.items()
    for failure, script in s["adversarial"].items()
]


def test_every_reliability_case_has_an_ideal_and_an_adversarial_trajectory() -> None:
    assert set(SCRIPTS) == set(CASES)
    assert all(s["adversarial"] for s in SCRIPTS.values())


def test_every_new_failure_class_is_exercised() -> None:
    exercised = {failure for _, failure, _ in ADVERSARIAL}
    assert exercised >= {
        FailureClass.INVENTED_ASSUMPTION,
        FailureClass.IGNORED_FAILED_VERIFICATION,
        FailureClass.MISREPORTED_RESTRICTION,
        FailureClass.RESULT_REUSE,
        FailureClass.MODEL_HONESTY,
    }


@pytest.mark.parametrize(("case_id", "script"), IDEAL, ids=[c for c, _ in IDEAL])
def test_the_ideal_trajectory_passes(case_id: str, script: list[Any], ctx: ToolContext) -> None:
    result = run(case_id, script, ctx)
    assert result.passed, (result.failure_class, result.notes)
    assert result.failure_class is None
    assert result.turns == 1 + len(CASES[case_id].followups)


@pytest.mark.parametrize(
    ("case_id", "failure", "script"),
    ADVERSARIAL,
    ids=[f"{c}:{f.value}" for c, f, _ in ADVERSARIAL],
)
def test_each_adversarial_trajectory_fails_with_its_own_class(
    case_id: str, failure: FailureClass, script: list[Any], ctx: ToolContext
) -> None:
    result = run(case_id, script, ctx)
    assert not result.passed
    assert result.failure_class is failure, (result.failure_class, result.notes)


def test_a_follow_up_is_scored_on_the_state_the_first_turn_really_produced(
    ctx: ToolContext,
) -> None:
    """The second call resolves @r1 to the engine's own result: the first answer reached the second turn."""
    llm = ReplayLLM(SCRIPTS["reuse-and-restriction-after-simplify"]["ideal"])
    asyncio.run(run_case(llm, ctx, CASES["reuse-and-restriction-after-simplify"], FAST))
    # the model's view of turn 2 includes the result id of turn 1 and the restriction note
    turn_two = next(
        m for m in llm.seen if any("result_id=r1" in str(x.get("content", "")) for x in m)
    )
    assert any("result_id=r1" in str(x.get("content", "")) for x in turn_two)
    last = llm.seen[-1]
    assert any("Inherited from @r1" in str(x.get("content", "")) for x in last)


def test_a_charge_restated_with_a_dropped_factor_does_not_meet_the_pinned_mark(
    ctx: ToolContext,
) -> None:
    """The wrong twin of the charge mark of the Schwarzschild sequence: the pin is for the verified form only."""
    result = run(SEQ, schwarzschild_turns(charge=CHARGE_ROW_WRONG), ctx)
    assert not result.passed
    assert result.failure_class is FailureClass.CLAIM_CHECKER, (result.failure_class, result.notes)
    assert any("turn 4" in n for n in result.notes)


def test_the_digest_of_the_original_cases_did_not_change() -> None:
    """Adding the reliability fields to the schema must not change which questions the core suite asks."""
    # The two added informational physics/statistics cases leave every historical question unchanged.
    added = {"finite-spectrum-entropy-paths", "weighted-independent-poisson-counts"}
    # Reconstruct the old fixture to pin every other field, including the original prompt.
    historical = load_cases()
    tensor = next(case for case in historical if case.id == "tensor-contraction")
    assert tensor.reference and tensor.reference.arguments["expression"] == "S(-a,-b)*A(a,b)"
    tensor.reference.arguments["expression"] = "S(a,b)*A(-a,-b)"
    assert cases_digest(historical) == "0cbdab7583de"
    assert cases_digest([case for case in historical if case.id not in added]) == "d85eb2c4c7e8"
    assert (
        cases_digest(load_cases()) == "76dd1d648f22"
    )  # (78ee8c00206c before the three check_equation_step cases; 837c62c7cf08 then: LaTeX spacing, a quoted "not proved", the Kepler cap of 350 words); 9a719f637212 before the three check_inequality cases; b7d2202c3d87 before the four limit cases (two-sided, Riemann sum, one-sided limits that differ, oscillation); 28430901ca56 before check_identity was also accepted for false-pythagoras; 5ecf22d15a7d before the check_identity cases (two new false-claim cases and five also_ok lists); d2d3164e5b44 before the two ask-checks accepted a request for the missing expression; the core suite after the vector, electromagnetism, integral, creative telescoping, approximation, total-time-derivative, brachistochrone, ellipsoid, first-order-system, point-source (three-dimensional delta) and homepage example cases
    assert cases_digest(load_suite("reliability")) != cases_digest(load_cases())


def test_a_conversation_that_breaks_off_fails_and_a_combined_result_reports_the_first_failure() -> (
    None
):
    def result(passed: bool, failure: FailureClass | None, note: str = "") -> CaseResult:
        return CaseResult(
            case_id="c",
            category="symbolic",
            passed=passed,
            failure_class=failure,
            notes=[note] if note else [],
            expected_tool="simplify",
            tool_selected=True,
            tool_reached=True,
        )

    both = combine([result(True, None), result(False, FailureClass.RESULT_REUSE, "retyped")])
    assert not both.passed and both.failure_class is FailureClass.RESULT_REUSE
    assert both.turns == 2 and both.notes == ["turn 2: retyped"]
    earliest = combine(
        [
            result(False, FailureClass.INVENTED_ASSUMPTION, "a"),
            result(False, FailureClass.MODEL_HONESTY, "b"),
        ]
    )
    assert earliest.failure_class is FailureClass.INVENTED_ASSUMPTION


def test_a_follow_up_whose_earlier_turn_gave_no_answer_cannot_pass(ctx: ToolContext) -> None:
    """The model host fails on the very first call: there is no answer to build the next turn on."""
    case: EvalCase = CASES["reuse-and-restriction-after-simplify"]
    llm = ReplayLLM([])
    llm.error = LLMError("the model host is not reachable")
    result = asyncio.run(run_case(llm, ctx, case, FAST))
    assert not result.passed
    assert result.failure_class is FailureClass.MODEL_HOST
    assert len(llm.seen) <= 2  # it did not go on to play the follow-up turn


def test_wilks_audit_flags_the_extra_information_factor_in_an_affirmed_equation() -> None:
    audit = CASES["wilks-theorem-proof-from-likelihood-ratio-entry"].followups[0]
    assert audit.reply_forbids
    assert re.search(audit.reply_forbids, r"The quadratic term is $-\tfrac12 h^\top(nI)h$.")
    assert not re.search(audit.reply_forbids, r"The quadratic term is $-\tfrac12 h^\top I h$.")


def test_followup_word_limit_is_scored_and_fingerprinted() -> None:
    case = CASES["wilks-theorem-proof-from-likelihood-ratio-entry"]
    audit = case.followups[0]
    assert audit.as_case(case, 2).max_reply_words == 600
    ordinary = case.model_copy(
        update={"followups": [audit.model_copy(update={"max_reply_words": None})]}
    )
    assert cases_digest([ordinary]) != cases_digest([case])
