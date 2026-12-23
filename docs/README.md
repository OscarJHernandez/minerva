# Minerva documentation

## Work through a problem

- **Chat.** Give Minerva a Lagrangian and ask what stays constant. Inspect the quantities it found, their checks, and which ones are independent. [Worked Kepler example](capabilities.md#kepler-problem-from-the-lagrangian-alone)
- **Workbench.** Enter `(x^2-1)/(x-1)` and choose **Simplify**. The result is `x + 1`, with the original restriction `x ≠ 1`. [See the steps and checks](capabilities.md#cancelling-a-factor-keeps-its-restriction)
- **Handbook.** Look up an identity, check its validity conditions, and cite the entry. [How to read a handbook entry](capabilities.md#citable-handbook)

The [capability catalog](capabilities.md) lists supported problems, which interface to use, and limits. Its examples are generated from the [capability definitions](capabilities.yaml) by running the engine.

## Set up Minerva

[Local quickstart](../README.md#run-locally) · [Ollama setup and troubleshooting](self-hosting.md) · [Optional cloud models](openrouter-setup.md) · [Develop without Docker](../CONTRIBUTING.md#setup)

## Explore the mathematics

| Topic | Guides | Benchmarks |
| --- | --- | --- |
| Algebra and identities | [Step-by-step equations](equation-steps.md) | [Transformations](transformations-benchmark.md), [handbook retrieval](handbook-benchmark.md), [matrices](matrix-benchmark.md) |
| Calculus | [Integration strategies](integration-strategies.md), [parameter integrals](creative-telescoping.md), [differential equations](ode.md) | [Integration](integration-strategies-benchmark.md), [creative telescoping](creative-telescoping-benchmark.md) |
| Mechanics and geometry | [Conserved quantities](conserved-quantities.md), [effective potentials](effective-potential.md), [variational calculus](variational-calculus.md), [trying a path](trajectories.md) | [Invariants](invariant-benchmark.md), [geometry](geometry-benchmark.md), [variations](variational-benchmark.md) |
| Statistics and thermodynamics | [Multivariate normal models](multivariate-normal.md), [statistical mechanics](statistical-mechanics.md) | [Statistical derivations](statistics-benchmark.md), [statistical mechanics](statmech-benchmark.md) |

## Understand the checks

- [How a question reaches the engine and becomes a result card](architecture.md) · [Dependencies and what each does](architecture.md#dependencies)
- [How verification is tested](verification-testing.md) · [Independent reference problems](reference-benchmark.md) · [Verification results](verification-report.md) · [Known defects](verification-defects.md)
- [Chat reliability](reliability/overview.md) · [Model evaluations](model-evaluation.md) · [Traces and troubleshooting](observability.md)

## Contribute

[Contributor guide](../CONTRIBUTING.md) · [Architecture](architecture.md) · [Roadmap](roadmap.md) · [Handbook outline](handbook-outline.md) · [Working with coding agents](agentic-development.md) · [Licensing](licensing.md) · [Security and publication](security-publication.md)
