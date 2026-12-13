"""TimeQA's official EM/F1, plus abstention, confidence intervals and a paired significance test.

``normalize_answer``, ``compute_exact``, ``compute_f1`` and the max-over-targets rule are copied unchanged from
``utils.py`` in https://github.com/wenhuchen/Time-Sensitive-QA (BSD-3-Clause, (c) the TimeQA authors), so every
number here is the benchmark's own metric. An unanswerable question has the single target ``""``: only an empty
prediction scores on it.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Sequence


# ---- official TimeQA metric (verbatim logic) -----------------------------------------------------------------


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(re.compile(r"\b(a|an|the)\b", re.UNICODE), " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def get_tokens(s: str) -> list[str]:
    if not s:
        return []
    return normalize_answer(s).split()


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def score_one(prediction: str, targets: Sequence[str]) -> tuple[int, float]:
    """Official per-question score: the max over gold targets."""
    assert isinstance(targets, (list, tuple)) and targets, targets
    return max(compute_exact(a, prediction) for a in targets), max(compute_f1(a, prediction) for a in targets)


# ---- extras ---------------------------------------------------------------------------------------------------


def is_unanswerable(targets: Sequence[str]) -> bool:
    return all(normalize_answer(t) == "" for t in targets)


def bootstrap_ci(values: Sequence[float], iters: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, in the same units as ``values``."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def mcnemar(a: Sequence[int], b: Sequence[int]) -> dict[str, float]:
    """Exact two-sided McNemar test on paired 0/1 outcomes. Returns the discordant counts and the p-value."""
    assert len(a) == len(b)
    b_only = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    a_only = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    # two-sided exact binomial with p = 0.5, computed in log space for large n
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(log_terms)
    p = 2 * math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, p)}


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)
