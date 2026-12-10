"""Chat access to Minerva's checked finite-corpus LDA calculations."""

from __future__ import annotations

from minerva_engine.field_report import FieldToolReport, FieldToolRow
from minerva_engine.stats.lda import LdaInput, LdaResult

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def _vector(values: list[str]) -> str:
    entries = []
    for value in values:
        numerator, slash, denominator = value.partition("/")
        entries.append(rf"\frac{{{numerator}}}{{{denominator}}}" if slash else value)
    return r"\left(" + r",\;".join(entries) + r"\right)"


def _posterior_rows(result: LdaResult) -> list[FieldToolRow]:
    rows = []
    for kind, parameters, means in (
        ("Document", result.document_topic_parameters, result.document_topic_means),
        ("Topic", result.topic_word_parameters, result.topic_word_means),
    ):
        for index, (parameter, mean) in enumerate(zip(parameters, means, strict=True)):
            rows.append(
                FieldToolRow(
                    label=f"{kind} {index} posterior",
                    latex=(
                        r"\begin{aligned}"
                        rf"\text{{Parameters}}&={_vector(parameter)}\\"
                        rf"\text{{Mean}}&={_vector(mean)}"
                        r"\end{aligned}"
                    ),
                )
            )
    return rows


def run_lda_collapsed(args: LdaInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.lda_collapsed(args)
    rows = _posterior_rows(result)
    conditions: list[str] = []
    if result.status == "ok":
        rows.append(
            FieldToolRow(
                label="Supplied prior concentrations",
                latex=(
                    r"\begin{aligned}"
                    rf"\alpha&={_vector(list(map(str, args.alpha)))}\\"
                    rf"\beta&={_vector(list(map(str, args.beta)))}"
                    r"\end{aligned}"
                ),
            )
        )
        conditions = [
            f"The supplied corpus has {len(args.words)} documents and {sum(map(len, args.words))} tokens. "
            "Its topic assignments are fixed for the Dirichlet updates.",
            "Document rows follow topic ID order. Topic rows follow word ID order. IDs start at zero.",
        ]
        if result.next_word_probabilities:
            rows.insert(
                0,
                FieldToolRow(
                    label=f"Next-word probabilities for document {result.predicted_document}",
                    latex=_vector(result.next_word_probabilities),
                ),
            )
        if result.held_out_topic_probabilities:
            rows[:0] = [
                FieldToolRow(
                    label="Held-out topic probabilities",
                    latex=_vector(result.held_out_topic_probabilities),
                ),
                FieldToolRow(
                    label="Held-out topic weights before normalization",
                    latex=_vector(result.held_out_topic_weights),
                ),
            ]
            conditions.append(
                f"The conditional holds out document {args.document}, token {args.token}, and uses its observed word."
            )
    output = _output(
        "lda_collapsed",
        "Latent Dirichlet allocation",
        FieldToolReport(
            status=result.status,
            message=result.message,
            rows=rows,
            checks=list(result.verification),
            conditions=conditions,
            duration_ms=round(result.duration_ms),
            diagnostic=result.diagnostic,
        ),
    )
    output.card.data["result"] = result.model_dump(mode="json")
    if result.reason:
        output.for_model += f"\nreason={result.reason}"
    return output
