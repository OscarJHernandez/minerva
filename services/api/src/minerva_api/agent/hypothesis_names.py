"""Names of the handbook's statistical test derivations, including standard abbreviations."""

import re
import unicodedata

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


def derivation_name(text: str) -> str | None:
    query = _normalize(text).strip().rstrip(".?!")
    match = re.fullmatch(
        r"(?:please )?derive (?:the |an? )?(.+?)(?: from first principles)?", query
    )
    return _NAMES.get(match[1]) if match else None
