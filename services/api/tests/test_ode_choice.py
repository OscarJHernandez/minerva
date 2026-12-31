"""ODE: the assistant lists the applicable methods and asks which to run, unless the user named one."""

from __future__ import annotations

import pytest
from minerva_api.agent.choice import asks_for_the_closed_form, names_a_method


@pytest.mark.parametrize(
    "text",
    [
        "y''(x) = y(x).",
        "Solve this ODE: $y' = y$",
        "solve y'' + y = 0",
        "Can you help with this differential equation?",
        "what is the solution",  # "the solution" names no method
    ],
)
def test_a_bare_equation_or_a_plain_solve_names_no_method(text: str) -> None:
    assert not names_a_method(text)


@pytest.mark.parametrize(
    "text",
    [
        "Find the closed form of this ODE",
        "closed-form solution please",
        "solve it exactly",
        "Solve this ODE numerically, y(0)=1",
        "give me the power series",
        "Taylor expansion about 0",
        "do a perturbation expansion in epsilon",
        "draw the phase plane",
        "find the equilibria and their stability",
        "Give the general solution",
        "use Runge-Kutta",
    ],
)
def test_naming_a_method_is_recognised(text: str) -> None:
    assert names_a_method(text)


@pytest.mark.parametrize("text", ["the first one", "2", "option 3", "2.", "let's do the last one"])
def test_a_pick_by_position_counts_only_as_a_reply_to_a_list(text: str) -> None:
    assert not names_a_method(text)
    assert names_a_method(text, replying=True)


def test_a_number_inside_a_sentence_is_not_a_pick() -> None:
    assert not names_a_method("y(0)=2 and y'(0)=1", replying=True)


@pytest.mark.parametrize(
    "text",
    ["Solve Laplace's equation on a disc", "Is this equation separable?", "variation in the data"],
)
def test_a_similar_word_is_not_a_method(text: str) -> None:
    assert not names_a_method(text)


@pytest.mark.parametrize(
    "text",
    [
        "Solve $y' = -2y$ with $y(0) = 3$",
        "Solve $y'' + 4y = \\sin x$, $y(0)=0$, $y'(0)=1$.",
        r"Find the solution of $\ddot{x} + \omega^2 x = 0$ with $x(0)=A$ and $\dot{x}(0)=0$",
        r"Determine the motion if $v\left(0\right) = v_0$",
        r"Solve $y^{\prime\prime} = y$, $y^{\prime}(0) = 1$",
        "Solve N' = r N where N(t_0) = N_0",
        r"Solve $\ddot\theta = -\theta$ with $\theta(0) = 1$ and $\dot{\theta}(0) = 0$",
        "Solve the system with $y_1(0) = 1$, $y_2(0) = 0$",
    ],
)
def test_an_initial_value_problem_to_solve_asks_for_the_closed_form(text: str) -> None:
    assert asks_for_the_closed_form(text)


@pytest.mark.parametrize(
    "text",
    [
        "Solve $y' = y$",  # no initial value: the menu stays
        "$y' = y$, $y(0) = 1$",  # nothing is asked
        "Which method would solve $y' = y$, $y(0) = 1$?",
        "How should I solve $y' = y^2$ with $y(0) = 1$?",
        "Find $y(x)$ where it crosses 2",
        "Solve $f(x) = 0$",
        # A value of a known function is not an initial value.
        "Solve $y' = y$; recall that $\\sin(0) = 0$",
        "Solve y' = y using exp(0) = 1",
        "Solve $y' = y$, noting $\\ln(1) = 0$",
        # Whether there is a solution is another question than what it is.
        "Determine whether $y' = \\sqrt{y}$, $y(0) = 0$ has a unique solution",
        "Find out if solutions exist for $y' = y^2$, $y(0) = 1$",
    ],
)
def test_anything_less_still_gets_the_list_of_methods(text: str) -> None:
    assert not asks_for_the_closed_form(text)


@pytest.mark.parametrize(
    "text",
    [
        "Solve $y' = x y$ by separation of variables",
        "Separate variables and integrate",
        "Use an integrating factor on $y' + 2y = x$",
        "Can you solve it with an integrating factor?",
        "solve it with the Laplace transform",
        "Solve by variation of parameters",
        "use variation of constants",
        "I tried undetermined coefficients",
        "What does the characteristic equation give?",
        "It is not linear. Use separation of variables.",
    ],
)
def test_a_textbook_way_opens_the_closed_form_and_nothing_else(text: str) -> None:
    assert asks_for_the_closed_form(text)
    assert not names_a_method(text)  # a numerical run or a series still waits for the user


@pytest.mark.parametrize(
    "text",
    [
        "Solve $y' = y$ but do not use separation of variables",
        "Solve it without an integrating factor",
        "Don\u2019t use the Laplace transform",
        "Anything but variation of parameters, please",
        "Is $y' = x y$ separable or linear?",
        "Does an integrating factor exist?",
        "Which methods apply: separation of variables or an integrating factor?",
        "What is the best way, Laplace or undetermined coefficients?",
    ],
)
def test_a_textbook_way_that_is_ruled_out_or_asked_about_is_no_choice(text: str) -> None:
    assert not asks_for_the_closed_form(text)


# --- numbers: the user hands the choice to the assistant --------------------------------------
from minerva_api.agent.choice import delegates_numbers, delegation_active, numbers_in  # noqa: E402


@pytest.mark.parametrize(
    "text",
    [
        "Yes just choose something reasonable here",
        "you choose",
        "Pick reasonable values please",
        "use your example",
        "use those values",
        "whatever you like",
        "I don't mind, up to you",
        "choose some sensible numbers",
        "Go with your suggested values",
    ],
)
def test_a_user_who_hands_the_numbers_over_is_recognised(text: str) -> None:
    assert delegates_numbers(text)


@pytest.mark.parametrize(
    "text",
    [
        "Which values are reasonable?",
        "What numbers should I choose?",
        "how do I pick values for a pendulum?",
        "I want to solve this numerically",
        "choose the first method",
        "G=1, M=1, m=1",
        "Yes",
        "try again",
    ],
)
def test_a_question_or_a_plain_message_is_not_a_hand_over(text: str) -> None:
    assert not delegates_numbers(text)


def test_numbers_in_a_text_skip_digits_inside_names() -> None:
    assert numbers_in("y1(0)=1, r_0 = 0.5, k=1e-3, 3/4, x^2, -2") == [
        0.0,
        1.0,
        0.5,
        0.001,
        0.75,
        -2.0,
    ]


def test_a_hand_over_lasts_two_more_messages_and_ends_when_the_user_gives_numbers() -> None:
    assert delegation_active(["choose something reasonable"])
    assert delegation_active(["choose something reasonable", "try again"])
    assert delegation_active(["choose something reasonable", "try again", "go on"])
    assert not delegation_active(["choose something reasonable", "a", "b", "c"])
    assert not delegation_active(["choose something reasonable", "ok", "k = 2"])
    assert not delegation_active(["ok", "x"])
    assert not delegation_active([])


@pytest.mark.parametrize(
    "text",
    [
        "A volume holds a charge $q_0$ at $t=0$. Derive $q(t)$.",
        "Find $y(x)$ for $y' = -y$, $y(0) = 1$",
        "determine N(t)",
        r"Obtain an expression for $\theta(t)$, please",
    ],
)
def test_asking_for_the_function_itself_names_the_closed_form(text: str) -> None:
    assert names_a_method(text)


@pytest.mark.parametrize(
    "text",
    [
        "Solve $y' = y$ for $y(x)$",
        "Find $y(0)$",  # a value, which a numerical run gives as well
        "Find $y(x) = 0$ crossings",
        "How does $q(t)$ behave?",
    ],
)
def test_a_function_that_is_only_mentioned_names_no_method(text: str) -> None:
    assert not names_a_method(text)


def test_the_unbraced_bounds_of_an_integral_are_numbers_the_user_wrote() -> None:
    assert 0.0 in numbers_in(r"$\int_0^1(\frac{1}{2}\dot x^2)\,dt$")
    assert set(numbers_in(r"\int_0^\infty f")) == {0.0}
    assert set(numbers_in(r"\int_{0}^2 f")) == {0.0, 2.0}
    assert set(numbers_in(r"\int_a^3 f")) == {3.0}
    assert numbers_in(r"x_0^2 + y_1") == []
