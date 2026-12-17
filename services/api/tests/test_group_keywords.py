"""Tool-group keywords load a group for its own topic and not for a word that merely looks like it.

A group costs prompt tokens and offers tools, so a keyword that fires on a probability, machine
learning, algorithms or trigonometry question makes the model slower and more likely to pick a wrong
tool. Each group has sentences that must load it and realistic sentences that must not. The model can
still load any group with `load_tools`; these tests are only about the automatic route.
"""

from __future__ import annotations

import pytest
from minerva_api.agent.tools import TOOLS
from minerva_api.agent.toolsets import groups_in_text

MUST_LOAD: dict[str, list[str]] = {
    "geometry": [
        "Compute the Christoffel symbols of the metric tensor for the 2-sphere",
        "Find the Riemann curvature of this line element: ds^2 = dr^2 + r^2 dtheta^2",
        "Here g_{tt} = -(1 - 2M/r); what is the Ricci tensor?",
        "Is the Schwarzschild metric a vacuum solution?",
        "Find the geodesics of the flat metric in polar coordinates",
        "Canonicalize this tensor expression using its index symmetries",
        "Expand $\\nabla_\\mu V^\\nu$ with the covariant derivative",
    ],
    "variation": [
        "Find the Euler-Lagrange equation of this functional",
        "Use the calculus of variations to find the shortest curve between two points",
        "Compute the first variation of the action integral",
        "Minimize the functional $\\int_0^1 y'^2 dx$ with fixed ends",
        "State the principle of least action for a free particle",
        "Solve the brachistochrone problem",
    ],
    "statistics": [
        "Find the maximum likelihood estimator for an exponential sample",
        "What is the variance of a binomial random variable?",
        "Compute these variances",
        "Compute these covariances",
        "Find the covariance of X and Y",
        "Compute the expectation of the sum of two dice",
        "Derive the posterior for a Bernoulli likelihood with a beta prior",
        "Give the Fisher information of a Poisson sample",
        "Derive Wilks' theorem from first principles",
        "Prove the Gauss-Markov theorem for OLS",
        "Evaluate the finite sum $\\sum_{k=1}^{n} k^2$",
        "Sum of the first n squares",
        r"Simplify $\prod_{i=1}^{N} A \exp(-x_i^2)$",
        r"Collect $\prod_{i=0}^{N} A e^{b_i + c_i}$",
        "Collect Product(A*exp(sin(x[i])), (i, 1, n))",
        "Let X and Y have a multivariate normal distribution",
    ],
    "units": [
        "Check the units of this equation",
        "Do a dimensional analysis of the pendulum period",
        "What are the SI units of pressure?",
        "Is the expression dimensionless?",
        "Give the units of force in this formula, in newtons",
        "Use the Buckingham pi theorem here",
    ],
    "statmech": [
        "Compute the partition function of a two level system",
        "Derive the Helmholtz free energy of the Ising chain",
        "What is the heat capacity from the canonical ensemble?",
        "Find the Boltzmann distribution of a harmonic oscillator",
        "What is the entropy of an ideal gas?",
        "Use the Fermi-Dirac occupation to find the density of states",
    ],
    "approximation": [
        "Approximate $e^x$ near 0 with a Pade approximant",
        "Give the Taylor expansion of sin x about 0",
        "Find the asymptotic expansion for large x",
        "Fit a Chebyshev polynomial on [0, 1] to within a tolerance of 1e-6",
        "Compute the limit of $\\sin x / x$ as x goes to 0",
        "Give the Fourier series of a square wave",
        "Give the power series expansion of the integrand",
    ],
    "plot": [
        "plot sin(x) on [0, 6]",
        "Graph the function y = x^2",
        "sketch the curve y = 1/x",
        "draw the density of a normal",
        "graph it",
    ],
    "identity": [
        "Is it true that $\\sin^2 x + \\cos^2 x = 1$?",
        "Confirm that this identity holds",
        "Does $\\log(ab) = \\log a + \\log b$ hold?",
        "Is this equal to $2\\sin x \\cos x$?",
        "For all real x, is this expression nonnegative?",
    ],
    "matrix": [
        "Compute $\\nabla_w$ of the logistic loss with an L2 penalty in w",
        "Give $\\nabla_{\\theta} L(\\theta)$ for the squared error",
        "Let A and B be 2x2 matrices that do not commute",
        "Find the Hessian of this function",
        "Check the overlap of these Dirac spinors",
    ],
    "numeric": [
        "Use the numeric tool to check the linear density",
        "Use a tool to check the density ratio in this model",
    ],
    "vector": [
        "Compute the divergence of this vector field",
        "What is the gradient of $r^2$ in spherical coordinates?",
        "Take the curl of the electric field",
        "Check the nested cross-product with these vectors",
        "Use the dot\u2011product tool on these vectors",
    ],
}

MUST_NOT_LOAD: dict[str, list[str]] = {
    "geometry": [
        "Which evaluation metric should I use for an imbalanced classifier, F1 or accuracy?",
        "Is accuracy a good metric here, or should I report AUC?",
        "Approximate the sum of a geometric series",
        "What is the common ratio of a geometric progression?",
        "Reshape a PyTorch tensor of shape (3, 4) into a vector",
        "Explain manifold learning with t-SNE",
        "Find the angle in a right triangle with sides 3, 4 and 5",
        "Compute $\\nabla_w$ of the logistic loss with an L2 penalty in w",
        "Give $\\nabla_{\\theta} L(\\theta)$ for the cross-entropy loss",
    ],
    "variation": [
        "Find an algorithm that maximizes the number of non-overlapping intervals",
        "Minimize the loss function of a neural network with SGD",
        "Maximise the expected reward of a bandit policy",
        "Choose an action in a reinforcement learning environment",
        "Find the maximum value of $\\sin x + \\cos x$",
        "Minimize the cost of a knapsack of weight 10",
        "Compare functional programming with object oriented design",
        "What is the coefficient of variation of this sample?",
        "Use variation of parameters for this linear equation",
    ],
    "statistics": [
        "Check infinitesimal rotational invariance for the central potential",
        "Simplify $\\prod_{k=1}^{n} \\cos(k\\theta)$ using a product-to-sum identity",
        "Evaluate $\\prod_{k=1}^{n} (1 + \\frac{1}{k})$",
        "Show that $\\prod_{k=1}^{n-1} \\sin(k\\pi/n) = n / 2^{n-1}$",
        "Prove that $\\sin 3x = 3\\sin x - 4\\sin^3 x$",
        "The sum of the angles of a triangle is 180 degrees",
    ],
    "units": [
        "What is the unit of the learning rate in SGD?",
        "Assume unit variance for each feature",
        "Explain the unit normal distribution",
        "How many parameters does this layer have?",
        "Use Newton's method to find a root of $x^3 - 2$",
        "A unit vector in the direction of (3, 4)",
        "What is the dimension of the embedding vector in a transformer?",
        "Reduce the dimension of the data with PCA",
        "Is the unit circle compact?",
    ],
    "statmech": [
        "The entropy of a fair coin and the cross-entropy loss in classification",
        "Why does an ensemble of random forests reduce variance?",
        "Explain the free energy principle in variational inference",
        "How does a Boltzmann machine learn?",
        "What is the Shannon entropy of this distribution of letters?",
        "Use an ensemble of three models and average their predictions",
        "Compute the information entropy of a loaded die",
    ],
    "approximation": [
        "State the law of large numbers and the central limit theorem",
        "How does the expansion of a hash table work, amortised?",
        "The algorithm hit its time limit after 3 seconds",
        "Explain the universal approximation theorem for neural networks",
        "Use approximate nearest neighbour search for the embeddings",
        "Expand the product $(x + 1)(x + 2)$",
        "What tolerance does the unit test allow?",
    ],
    "plot": [
        "Draw the graph of a decision tree and explain how pruning works",
        "Find the shortest path in a weighted graph",
        "Explain graph theory basics and graph coloring",
        "What is a graph neural network?",
        "The plot twist of the novel",
    ],
    "identity": [
        "For every x in the array, the algorithm runs in O(n log n) time",
        "For all elements in the list, apply the function",
        "Sort the array in place",
    ],
    "vector": [
        "Run gradient descent with a learning rate of 0.1",
        "Why does gradient boosting overfit?",
        "Apply gradient clipping to the loss",
    ],
}

CASES = [(g, s) for g, ss in MUST_LOAD.items() for s in ss]
NEGATIVES = [(g, s) for g, ss in MUST_NOT_LOAD.items() for s in ss]


@pytest.mark.parametrize(("group", "text"), CASES)
def test_the_group_loads_for_its_own_topic(group: str, text: str) -> None:
    assert group in groups_in_text(text), text


@pytest.mark.parametrize(("group", "text"), NEGATIVES)
def test_the_group_stays_out_of_unrelated_questions(group: str, text: str) -> None:
    assert group not in groups_in_text(text), text


def test_differentiate_points_a_vector_gradient_at_matrix_calculus() -> None:
    text = TOOLS["differentiate"].description
    assert "matrix_calculus" in text and "gradient/jacobian/hessian" in text


QA_1216_LOADS = [
    ("qft", "Compute the C0 triangle with three massive propagators"),
    ("qft", "Evaluate the triangle integral at these invariants"),
    ("qft", "Now the QED vertex correction at q^2 = 0"),
    ("qft", "Show that F2(0) = alpha/(2 pi)"),
    ("qft", "Derive the anomalous magnetic moment"),
    ("quantum", "Energy levels of an infinite square well of width L"),
    ("quantum", "Quantize a particle in a box with the Bohr-Sommerfeld rule"),
    ("quantum", "A potential with a hard wall at x = 0"),
]


@pytest.mark.parametrize(("group", "text"), QA_1216_LOADS)
def test_phrases_from_the_qa_run_of_2026_12_16_load_their_group(group: str, text: str) -> None:
    assert group in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Prove the triangle inequality for a norm",
        "How does a hash table with a stack of boxes work?",
        "Find the area of a triangle with a hard problem on its sides",
    ],
)
def test_the_new_qft_and_quantum_phrases_do_not_fire_on_unrelated_questions(text: str) -> None:
    assert not {"qft", "quantum"} & set(groups_in_text(text))


QA_1216_SUITE_LOADS = [
    ("statmech", "Solve the 1D Ising model with a transfer matrix"),
    ("statmech", "Find the chemical potential of an ideal Fermi gas"),
    ("statmech", "What is the Fermi energy at density n?"),
    ("statmech", "Derive the Sommerfeld expansion of mu(T)"),
    ("statmech", "Expand in the fugacity for a Bose gas"),
    ("quantum_fields", "Count the symmetry factors of the lambda^2 diagrams"),
    ("quantum_fields", "Draw the Feynman diagrams at order lambda^2"),
    ("groups", "Give the character table of Q8"),
    ("groups", "Decompose into irreducible representations"),
    ("qft", "Find the counterterms of phi^4 theory"),
    ("qft", "Compute the electron self-energy at one loop"),
]


@pytest.mark.parametrize(("group", "text"), QA_1216_SUITE_LOADS)
def test_phrases_from_the_qa_suite_of_2026_12_16_load_their_group(group: str, text: str) -> None:
    assert group in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is the chemical formula of water?",
        "Light a candle wick",
        "Renormalise the weights of the network",
    ],
)
def test_the_new_suite_phrases_do_not_overreach(text: str) -> None:
    assert not {"statmech", "groups"} & set(groups_in_text(text))


@pytest.mark.parametrize(
    ("group", "text"),
    [
        ("stochastic", "Apply Itô's lemma to f(t, W_t) = W_t^2"),
        ("stochastic", "Convert this Itô SDE to Stratonovich form"),
        ("stochastic", "What is the Stratonovich integral of W dW?"),
        ("quantum_fields", "Evaluate the Fresnel integral of exp(i x^2/2 + i J x)"),
        ("quantum_fields", "An oscillatory Gaussian integral with an indefinite kernel"),
    ],
)
def test_stochastic_calculus_and_fresnel_phrases_load_their_groups(group: str, text: str) -> None:
    assert group in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Itoh and Ito wrote a paper on the Hubbard model",
        "Sort the list of fresh fruit by price",
        "Find the roots of the polynomial x^2 - 5x + 6",
    ],
)
def test_stochastic_and_fresnel_keywords_do_not_fire_on_unrelated_text(text: str) -> None:
    assert not {"stochastic", "quantum_fields"} & set(groups_in_text(text))
