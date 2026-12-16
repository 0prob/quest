"""Scoring and selection of candidate questions.

score = novelty * w1 + leverage * w2 + uncertainty_reduction * w3

- novelty: 1.0 minus max textual similarity to any previously seen question
- leverage: heuristic weight per strategy (some angles tend to surface bigger
  factors) plus a bump if it targets a high-importance factor's open thread
- uncertainty_reduction: inverse of average confidence of related factors —
  prioritize questions that poke at shaky/unknown territory
"""
from __future__ import annotations

import difflib
import re

from .models import Question, SubjectState

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "to", "for", "on", "with",
    "by", "from", "that", "this", "it", "its", "as", "at", "into", "about",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "would", "could", "should", "can", "will", "exist", "context",
})

_WORD_RE = re.compile(r"[a-z0-9]+")

STRATEGY_LEVERAGE = {
    "causal": 0.9,
    "systems": 0.85,
    "structural": 0.7,
    "stakeholder": 0.75,
    "adversarial": 0.8,
    "epistemic": 0.7,
    "teleological": 0.65,
    "comparative": 0.6,
    "temporal": 0.6,
    "5w1h": 0.55,
    "factor_followup": 0.75,
    "factor_thread": 0.85,
}

WEIGHTS = {"novelty": 0.4, "leverage": 0.35, "uncertainty": 0.25}


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def tokenize(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def text_similarity(norm_a: str, norm_b: str) -> float:
    """Blend content-token Jaccard similarity with character sequence similarity."""
    if norm_a == norm_b:
        return 1.0
    ta, tb = tokenize(norm_a), tokenize(norm_b)
    seq = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
    if ta and tb:
        jaccard = len(ta & tb) / len(ta | tb)
        return 0.65 * jaccard + 0.35 * seq
    return seq


def novelty_score(text: str, seen_texts: set[str]) -> float:
    if not seen_texts:
        return 1.0
    norm = normalize(text)
    best = 0.0
    for s in seen_texts:
        best = max(best, text_similarity(norm, s))
    return max(0.0, 1.0 - best)


def score_question(q: Question, state: SubjectState) -> float:
    q.novelty = novelty_score(q.text, state.seen_texts)
    base_leverage = STRATEGY_LEVERAGE.get(q.strategy, 0.6)
    # uncertainty & leverage bump: if tied to a factor, use inverse confidence and importance bump
    if q.parent_id and q.parent_id in state.factors:
        factor = state.factors[q.parent_id]
        q.leverage = min(1.0, base_leverage + 0.15 * factor.importance)
        q.uncertainty = 1.0 - factor.confidence
    else:
        q.leverage = base_leverage
        q.uncertainty = 0.5
    q.score = (
        WEIGHTS["novelty"] * q.novelty
        + WEIGHTS["leverage"] * q.leverage
        + WEIGHTS["uncertainty"] * q.uncertainty
    )
    return q.score


def select_top(questions: list[Question], state: SubjectState, k: int) -> list[Question]:
    if k <= 0:
        return []
    for q in questions:
        score_question(q, state)
    pool = [q for q in questions]
    batch_seen = set(state.seen_texts)
    strategy_counts: dict[str, int] = {}
    selected: list[Question] = []

    while pool and len(selected) < k:
        # Penalize repeating the same strategy within a single batch so each round
        # maintains breadth across strategies rather than monopolizing one.
        pool.sort(
            key=lambda q: q.score - 0.08 * strategy_counts.get(q.strategy, 0),
            reverse=True,
        )
        q = pool.pop(0)
        nov = novelty_score(q.text, batch_seen)
        if nov < 0.15:
            q.status = "duplicate"
            continue
        q.novelty = nov
        selected.append(q)
        batch_seen.add(normalize(q.text))
        strategy_counts[q.strategy] = strategy_counts.get(q.strategy, 0) + 1
    return selected
