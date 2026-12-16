"""The iterate-and-optimize loop.

Each round:
  1. Drain pending questions (when LLM is available) and/or generate candidate
     questions (round 0: full angle sweep; later rounds: follow-ups from
     unresolved/high-importance factors, plus any base angles not yet covered).
  2. Score candidates (novelty / leverage / uncertainty-reduction) and
     select the top-K.
  3. Answer them concurrently (LLM if available, else leave pending for manual input)
     with context from the existing factor graph and working synthesis.
  4. Extract factors and confidence updates from each answer; merge into the
     factor graph and link co-occurring factors.
  5. Record covered angles on answered questions + seen question texts, and
     update the working synthesis + contradictions.
  6. Persist state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import difflib
import time

from . import llm, scoring, storage, strategies
from .models import VALID_FACTOR_KINDS, Factor, Question, SubjectState, next_id


def _dedup_factor(state: SubjectState, name: str) -> Factor | None:
    norm = " ".join(name.lower().split())
    norm_tokens = scoring.tokenize(norm)
    for f in state.factors.values():
        existing_norm = " ".join(f.name.lower().split())
        if norm == existing_norm:
            return f
        existing_tokens = scoring.tokenize(existing_norm)
        if norm_tokens and existing_tokens and (len(norm_tokens) > 1 or len(existing_tokens) > 1):
            jaccard = len(norm_tokens & existing_tokens) / len(norm_tokens | existing_tokens)
            if jaccard >= 0.75:
                return f
        if len(norm) >= 8 and len(existing_norm) >= 8:
            if difflib.SequenceMatcher(None, norm, existing_norm).ratio() > 0.88:
                return f
    return None


def _clamp01(value, default: float = 0.5) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, num))


def merge_factor(state: SubjectState, name: str, kind: str, description: str,
                 confidence: float, importance: float, source_qid: str,
                 open_threads: list[str] | None = None) -> Factor:
    norm_kind = kind if kind in VALID_FACTOR_KINDS else "unknown"
    conf = _clamp01(confidence, 0.5)
    imp = _clamp01(importance, 0.5)
    clean_threads = [t.strip() for t in (open_threads or []) if isinstance(t, str) and t.strip()]

    existing = _dedup_factor(state, name)
    if existing:
        existing.confidence = max(existing.confidence, conf)
        existing.importance = max(existing.importance, imp)
        if not existing.description and description:
            existing.description = description
        for t in clean_threads:
            if t not in existing.open_threads:
                existing.open_threads.append(t)
        return existing
    f = Factor(
        id=next_id("f"), name=name, kind=norm_kind, description=description,
        confidence=conf, importance=imp,
        source_question_id=source_qid, open_threads=clean_threads,
    )
    state.factors[f.id] = f
    return f


_merge_factor = merge_factor


ANSWER_SYSTEM = (
    "You are a rigorous research analyst. Given a subject, a goal, a specific "
    "question, and any already-established factors/synthesis, answer thoroughly and "
    "precisely, prioritizing correctness and specificity over hedging. Extract "
    "discrete factors (causes, mechanisms, actors, constraints, consequences, "
    "analogies, unknowns) and report confidence adjustments if evidence strengthens "
    "or weakens an existing factor."
)

SYNTHESIS_SYSTEM = (
    "You are a rigorous research synthesizer. Given a subject, goal, and the "
    "discovered factors, distill a concise, high-signal working synthesis and list "
    "any unresolved contradictions or key gaps."
)


def _build_context_block(state: SubjectState | None, question: Question) -> str:
    if state is None:
        return ""
    lines: list[str] = []
    if state.synthesis:
        lines.append(f"Current working synthesis:\n{state.synthesis}")
    if question.parent_id and question.parent_id in state.factors:
        pf = state.factors[question.parent_id]
        lines.append(
            f"Target factor [{pf.id}] {pf.name} ({pf.kind}, conf={pf.confidence:.2f}, "
            f"imp={pf.importance:.2f}): {pf.description}"
        )
    if state.factors:
        top = sorted(state.factors.values(), key=lambda f: f.importance, reverse=True)[:15]
        lines.append("Known factors so far:")
        for f in top:
            lines.append(f"- [{f.id}] {f.name} ({f.kind}, conf={f.confidence:.2f}, imp={f.importance:.2f})")
    return "\n".join(lines)


def _answer_with_context(
    subject: str, goal: str, question: Question, context_block: str = ""
) -> tuple[str, list[dict], list[dict]]:
    ctx = f"\n\n{context_block}" if context_block else ""
    user = (
        f"Subject: {subject}\nGoal: {goal}\nQuestion ({question.strategy}/{question.angle}): "
        f"{question.text}{ctx}\n\n"
        "Return JSON: {\"answer\": str, "
        "\"factors\": [{\"name\": str, \"kind\": "
        "\"causal|structural|actor|constraint|consequence|analogy|unknown\", "
        "\"description\": str, \"confidence\": float(0-1), \"importance\": float(0-1), "
        "\"open_threads\": [str, ...]}], "
        "\"factor_updates\": [{\"id\": str, \"confidence_delta\": float(-0.5 to 0.5), \"reason\": str}]}. "
        "open_threads are specific unanswered follow-up questions worth pursuing. Extract 1-5 factors; "
        "factor_updates is optional and only for existing factor IDs whose confidence should change."
    )
    result = llm.complete_json(ANSWER_SYSTEM, user)
    if not isinstance(result, dict):
        raise llm.LLMUnavailable("Expected JSON object from LLM")
    answer = result.get("answer", "")
    if not isinstance(answer, str):
        answer = str(answer)
    raw_factors = result.get("factors", [])
    factors = [f for f in raw_factors if isinstance(f, dict)] if isinstance(raw_factors, list) else []
    raw_updates = result.get("factor_updates", [])
    updates = [u for u in raw_updates if isinstance(u, dict)] if isinstance(raw_updates, list) else []
    return answer, factors, updates


def answer_and_extract(
    subject: str, goal: str, question: Question, state: SubjectState | None = None
) -> tuple[str, list[dict]]:
    """Returns (answer_text, factors) where factors is a list of dicts.
    Raises llm.LLMUnavailable if no API key/provider is configured.
    """
    ctx = _build_context_block(state, question)
    answer, factors, _ = _answer_with_context(subject, goal, question, ctx)
    return answer, factors


def synthesize(state: SubjectState) -> str:
    """Distill discovered factors into state.synthesis and state.contradictions."""
    if not state.factors:
        return state.synthesis
    top = sorted(state.factors.values(), key=lambda f: f.importance, reverse=True)[:25]
    factor_lines = [
        f"- [{f.id}] {f.name} ({f.kind}, imp={f.importance:.2f}, conf={f.confidence:.2f}): {f.description}"
        for f in top
    ]
    prev = f"Previous synthesis:\n{state.synthesis}\n\n" if state.synthesis else ""
    user = (
        f"Subject: {state.subject}\nGoal: {state.goal}\n{prev}"
        f"Discovered factors:\n" + "\n".join(factor_lines) + "\n\n"
        "Return JSON: {\"synthesis\": str (2-4 concise sentences), "
        "\"contradictions\": [str, ...] (unresolved tensions or key gaps)}."
    )
    result = llm.complete_json(SYNTHESIS_SYSTEM, user, max_tokens=900)
    if not isinstance(result, dict):
        raise llm.LLMUnavailable("Expected JSON object from synthesis")
    syn = result.get("synthesis", "")
    if isinstance(syn, str) and syn.strip():
        state.synthesis = syn.strip()
    contras = result.get("contradictions", [])
    if isinstance(contras, list):
        state.contradictions = [c.strip() for c in contras if isinstance(c, str) and c.strip()]
    return state.synthesis


def generate_round(state: SubjectState, batch_size: int = 12) -> list[Question]:
    if batch_size <= 0:
        return []
    candidates: list[Question] = []
    pending_angles = {
        f"{q.strategy}:{q.angle}" for q in state.questions.values() if q.status == "pending"
    }

    if state.round == 0 and not state.questions:
        for strat, angle, text in strategies.generate_round0(state.subject):
            candidates.append(Question(
                id=next_id("q"), text=text, strategy=strat, angle=angle, depth=0,
            ))
    else:
        # Deepen: follow-ups from the highest-importance, lowest-confidence factors.
        ranked_factors = sorted(
            state.factors.values(),
            key=lambda f: f.importance * (1.0 - f.confidence),
            reverse=True,
        )
        for f in ranked_factors[:8]:
            for strat, angle, text in strategies.generate_from_factor(state.subject, f):
                if strat == "factor_followup" and f"{f.id}:{angle}" in state.asked_factor_angles:
                    continue
                candidates.append(Question(
                    id=next_id("q"), text=text, strategy=strat, angle=angle,
                    depth=1, parent_id=f.id,
                ))
        # Also fill in any base angles never answered or currently pending.
        for strat, angle in strategies.uncovered_angles(state):
            if f"{strat}:{angle}" in pending_angles:
                continue
            template = strategies.ALL_STRATEGIES[strat][angle]
            candidates.append(Question(
                id=next_id("q"), text=strategies.format_template(template, subject=state.subject),
                strategy=strat, angle=angle, depth=0,
            ))

    selected = scoring.select_top(candidates, state, batch_size)
    for q in selected:
        state.questions[q.id] = q
        state.seen_texts.add(scoring.normalize(q.text))
        if q.strategy == "factor_followup" and q.parent_id:
            state.asked_factor_angles.add(f"{q.parent_id}:{q.angle}")
        if q.strategy == "factor_thread" and q.parent_id and q.parent_id in state.factors:
            parent_factor = state.factors[q.parent_id]
            if q.text in parent_factor.open_threads:
                parent_factor.open_threads.remove(q.text)
    return selected


def _link_cooccurring_factors(state: SubjectState, factor_ids: list[str]) -> None:
    for fid in factor_ids:
        factor = state.factors.get(fid)
        if not factor:
            continue
        for other_id in factor_ids:
            if other_id != fid and other_id not in factor.related_factor_ids:
                factor.related_factor_ids.append(other_id)


def _apply_factor_updates(state: SubjectState, updates: list[dict]) -> None:
    for upd in updates:
        fid = upd.get("id")
        if not isinstance(fid, str) or fid not in state.factors:
            continue
        factor = state.factors[fid]
        if "confidence_delta" in upd:
            try:
                delta = max(-0.5, min(0.5, float(upd["confidence_delta"])))
                factor.confidence = _clamp01(factor.confidence + delta, factor.confidence)
            except (TypeError, ValueError):
                pass
        elif "confidence" in upd:
            factor.confidence = _clamp01(upd["confidence"], factor.confidence)


def run_round(
    state: SubjectState,
    batch_size: int = 12,
    auto_answer: bool = True,
    max_workers: int = 4,
) -> dict:
    answered, failed = 0, 0
    if auto_answer and llm.available():
        pending = [q for q in state.questions.values() if q.status == "pending"][:batch_size]
        remaining = max(0, batch_size - len(pending))
        newly_selected = generate_round(state, batch_size=remaining) if remaining > 0 else []
        to_answer = pending + newly_selected

        if to_answer:
            contexts = {q.id: _build_context_block(state, q) for q in to_answer}

            def _worker(q: Question) -> tuple[str, list[dict], list[dict]]:
                return _answer_with_context(state.subject, state.goal, q, contexts[q.id])

            results: dict[str, tuple[str, list[dict], list[dict]] | Exception] = {}
            workers = max(1, min(max_workers, len(to_answer)))
            if workers == 1:
                for q in to_answer:
                    try:
                        results[q.id] = _worker(q)
                    except llm.LLMUnavailable as e:
                        results[q.id] = e
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {pool.submit(_worker, q): q for q in to_answer}
                    for fut, q in future_map.items():
                        try:
                            results[q.id] = fut.result()
                        except llm.LLMUnavailable as e:
                            results[q.id] = e

            for q in to_answer:
                res = results[q.id]
                if isinstance(res, Exception):
                    q.status = "pending"
                    state.log.append(f"round {state.round}: LLM error on {q.id}: {res}")
                    failed += 1
                    continue
                answer, factors, updates = res
                q.answer = answer
                q.status = "answered"
                q.answered_at = time.time()
                state.covered_angles.add(f"{q.strategy}:{q.angle}")
                for fd in factors:
                    factor = merge_factor(
                        state,
                        str(fd.get("name") or "unnamed"),
                        str(fd.get("kind") or "unknown"),
                        str(fd.get("description") or ""),
                        fd.get("confidence", 0.5),
                        fd.get("importance", 0.5),
                        q.id,
                        fd.get("open_threads"),
                    )
                    if factor.id not in q.factors_found:
                        q.factors_found.append(factor.id)
                _link_cooccurring_factors(state, q.factors_found)
                _apply_factor_updates(state, updates)
                answered += 1

            if answered > 0:
                try:
                    synthesize(state)
                except llm.LLMUnavailable as e:
                    state.log.append(f"round {state.round}: synthesis error: {e}")

        selected_count = len(to_answer)
    else:
        selected = generate_round(state, batch_size=batch_size)
        selected_count = len(selected)

    state.round += 1
    storage.save(state)
    return {"selected": selected_count, "answered": answered, "failed": failed}


def coverage_report(state: SubjectState) -> dict:
    total_base_angles = sum(len(a) for a in strategies.ALL_STRATEGIES.values())
    covered = len({c for c in state.covered_angles if not c.startswith("factor_")})
    answered = sum(1 for q in state.questions.values() if q.status == "answered")
    pending = sum(1 for q in state.questions.values() if q.status == "pending")
    avg_confidence = (
        sum(f.confidence for f in state.factors.values()) / len(state.factors)
        if state.factors else 0.0
    )
    top_factors = sorted(state.factors.values(), key=lambda f: f.importance, reverse=True)[:10]
    open_threads = sum(len(f.open_threads) for f in state.factors.values())
    return {
        "round": state.round,
        "base_angle_coverage": f"{covered}/{total_base_angles}",
        "questions_total": len(state.questions),
        "questions_answered": answered,
        "questions_pending": pending,
        "factors_discovered": len(state.factors),
        "avg_factor_confidence": round(avg_confidence, 2),
        "open_threads_remaining": open_threads,
        "top_factors": [(f.name, round(f.importance, 2), round(f.confidence, 2)) for f in top_factors],
        "synthesis": state.synthesis,
        "contradictions": state.contradictions,
    }
