"""Names of the handbook's statistical test derivations, including standard abbreviations."""

import re
import unicodedata
from collections.abc import Mapping

TEST_TITLES = {
    "z_test": "Z-test",
    "student_t": "Student's t-test",
    "welch_t": "Welch's t-test",
    "paired_t": "Paired t-test",
    "f_test": "F-test",
    "chi_squared": "Chi-squared test",
    "anova": "ANOVA",
    "ancova": "ANCOVA",
    "mann_whitney": "Mann-Whitney U test",
    "wilcoxon": "Wilcoxon signed-rank test",
    "kruskal_wallis": "Kruskal-Wallis test",
    "friedman": "Friedman test",
    "fisher_exact": "Fisher's exact test",
    "mcnemar": "McNemar's test",
    "binomial": "Binomial test",
    "shapiro_wilk": "Shapiro-Wilk test",
    "kolmogorov_smirnov": "Kolmogorov-Smirnov test",
    "anderson_darling": "Anderson-Darling test",
    "levene": "Levene's test",
    "bartlett": "Bartlett's test",
    "pearson": "Pearson correlation test",
    "spearman": "Spearman correlation test",
    "likelihood_ratio": "Likelihood ratio test",
    "wald": "Wald test",
    "permutation": "Permutation test",
    "breusch_pagan": "Breusch-Pagan test",
    "ljung_box": "Ljung-Box test",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").replace("'s", "")
    return " ".join(re.sub(r"[-\u2010\u2011\u2013\u2014]", " ", text).split())


_NAMES = {_normalize(title): key for key, title in TEST_TITLES.items()}
_NAMES.update(
    {
        "chi square test": "chi_squared",
        "analysis of variance": "anova",
        "analysis of covariance": "ancova",
        "one way anova": "anova",
    }
)


_THEOREMS = {
    "wilks theorem": "test.likelihood_ratio",
    "wilks' theorem": "test.likelihood_ratio",
    "gauss markov": "prob.gauss_markov_blue",
    "gauss markov theorem": "prob.gauss_markov_blue",
}


def derivation_entry(text: str) -> str | None:
    """Identify a requested reference. Its card supplies the hypotheses and scope."""
    query = _normalize(text).strip().rstrip(".?!")
    match = re.fullmatch(
        r"(?:please )?(derive|prove) (?:the |an? )?(.+?)(?: from first principles)?", query
    )
    if match:
        title = match[2]
        if title in _THEOREMS:
            return _THEOREMS[title]
        if match[1] == "derive" and title in _NAMES:
            return f"test.{_NAMES[title]}"
    # A proof can name the defining BLUE property instead of the theorem. Only an
    # affirmative proof request identifies this entry; a mention in another problem does not.
    if re.search(
        r"(?:^|[.!?] )(?:please )?(?:prove|show) (?:that )?(?:the )?"
        r"(?:ols|ordinary least squares)(?: estimator)? is "
        r"(?:blue|(?:the )?best linear unbiased estimator)"
        r"(?=[.!?]|$| among (?:all )?(?:linear unbiased estimators|estimators linear in y and unbiased)\b)",
        query,
    ):
        return "prob.gauss_markov_blue"
    return None


def theorem_audit_entry(
    text: str, previous_calls: tuple[tuple[str, Mapping[str, object]], ...]
) -> str | None:
    """Reopen the single theorem behind a request to audit the previous derivation."""
    query = _normalize(text)
    if not re.match(r"(?:please )?audit\b", query) or not re.search(
        r"\b(?:previous|preceding) (?:answer|reply|derivation|proof)\b", query
    ):
        return None
    if any(
        tool not in {"load_tools", "search_handbook", "get_entry"} for tool, _ in previous_calls
    ):
        return None
    entries = {
        entry_id
        for tool, args in previous_calls
        if tool == "get_entry" and isinstance(entry_id := args.get("id"), str)
    }
    if len(entries) != 1:
        return None
    entry_id = entries.pop()
    return entry_id if entry_id in _THEOREMS.values() else None
