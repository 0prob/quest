"""Question-generation strategies.

Each strategy is a family of "angles" — lenses that, applied to a subject
(and later, to discovered factors), try to surface a different slice of the
causal/structural/contextual space around it. The goal is breadth first
(circumnavigate every angle) then depth (follow each factor's open threads).
"""
from __future__ import annotations

from .models import Factor, SubjectState

# ---- Round-0 strategies: applied directly to the subject, not yet to factors ----

FIVE_W1H = {
    "who": "Who or what created, causes, maintains, benefits from, or is harmed by {subject}?",
    "what": "What exactly is {subject}, precisely defined, and what is it commonly confused with?",
    "when": "When did {subject} originate, and what has changed about it over time?",
    "where": "Where (geographically, institutionally, in what context) does {subject} occur or apply?",
    "why": "Why does {subject} exist — what need, pressure, or force produced it?",
    "how": "How does {subject} actually work, mechanically or procedurally, step by step?",
}

CAUSAL = {
    "immediate_cause": "What is the most immediate, proximate cause of {subject}?",
    "root_cause": "What is the deepest root cause or precondition that made {subject} possible?",
    "necessary_conditions": "What conditions are strictly necessary for {subject} to exist or occur?",
    "sufficient_conditions": "What combination of conditions would be sufficient to guarantee {subject}?",
    "downstream_effects": "What does {subject} cause or enable, directly and indirectly?",
    "feedback_loops": "What feedback loops (reinforcing or balancing) does {subject} participate in?",
    "counterfactual": "What would be different if {subject} did not exist, or had never happened?",
}

STRUCTURAL = {
    "components": "What are the constituent parts or subsystems of {subject}?",
    "boundaries": "Where are the boundaries of {subject} — what is included vs excluded, and by whom?",
    "hierarchy": "What is {subject} a part of (a larger system), and what is it composed of (smaller parts)?",
    "classification": "What category or taxonomy does {subject} belong to, and what are its nearest neighbors?",
    "invariants": "What must remain true/constant for {subject} to still count as itself?",
    "failure_modes": "How does {subject} break, fail, or stop functioning?",
}

STAKEHOLDER = {
    "beneficiaries": "Who benefits from {subject}, and how much power do they have over it?",
    "victims": "Who is harmed, excluded, or disadvantaged by {subject}?",
    "gatekeepers": "Who controls, regulates, or has authority over {subject}?",
    "competitors": "What competes with, opposes, or could replace {subject}?",
    "dependents": "What depends on {subject} continuing to exist as it is?",
    "incentives": "What incentives do the key actors around {subject} actually face?",
}

TEMPORAL = {
    "origin": "What specific historical sequence of events led to {subject}?",
    "evolution": "How has {subject} changed across distinct eras, and why did each transition happen?",
    "trajectory": "What is {subject} trending toward, and what would extrapolation predict?",
    "cycles": "Does {subject} follow any cyclical, seasonal, or recurring pattern?",
    "irreversibility": "What aspects of {subject} are reversible vs irreversible once they occur?",
}

SYSTEMS = {
    "inputs_outputs": "What flows into {subject} (inputs/resources) and what flows out (outputs/effects)?",
    "constraints": "What hard constraints (physical, legal, economic, biological) bound {subject}?",
    "equilibria": "What stable states or equilibria does {subject} tend toward or resist?",
    "second_order": "What second-order or unintended consequences has {subject} produced?",
    "externalities": "What costs or benefits of {subject} fall on parties outside its immediate scope?",
    "scale_effects": "How does {subject} behave differently at small scale vs large scale?",
}

COMPARATIVE = {
    "analogues": "What other phenomena are structurally analogous to {subject}, in unrelated domains?",
    "contrast_case": "What is the clearest counterexample or opposite of {subject}?",
    "near_miss": "What almost happened instead of {subject} — what nearby alternative was foreclosed?",
    "cross_culture": "How does {subject} differ across cultures, disciplines, or institutional contexts?",
}

EPISTEMIC = {
    "consensus": "What do experts agree on about {subject}, and what do they still dispute?",
    "measurement": "How is {subject} measured or operationalized, and what does that measurement miss?",
    "evidence_quality": "What is the strongest evidence for the standard account of {subject}, and how strong is it really?",
    "blind_spots": "What is systematically underexamined or taboo about {subject}?",
    "definitional_disputes": "Where do different sources define {subject} incompatibly?",
}

ADVERSARIAL = {
    "steelman_skeptic": "What is the strongest argument that the standard account of {subject} is wrong or incomplete?",
    "motivated_reasoning": "Whose interests are served by the popular narrative about {subject}?",
    "failure_forecast": "Under what conditions would {subject} stop existing or become obsolete?",
    "worst_case": "What is the worst plausible interpretation or outcome connected to {subject}?",
}

TELEOLOGICAL = {
    "function": "What function or purpose does {subject} serve for the system(s) it's embedded in?",
    "goal_conflict": "What goals does {subject} serve that are in tension with each other?",
    "design_vs_emergence": "Was {subject} deliberately designed, or did it emerge without a designer — and how do you know?",
}

ALL_STRATEGIES = {
    "5w1h": FIVE_W1H,
    "causal": CAUSAL,
    "structural": STRUCTURAL,
    "stakeholder": STAKEHOLDER,
    "temporal": TEMPORAL,
    "systems": SYSTEMS,
    "comparative": COMPARATIVE,
    "epistemic": EPISTEMIC,
    "adversarial": ADVERSARIAL,
    "teleological": TELEOLOGICAL,
}


def format_template(template: str, subject: str, factor: str | None = None) -> str:
    """Safely substitute {subject} and optional {factor} without failing on braces in values."""
    text = template.replace("{subject}", subject)
    if factor is not None:
        text = text.replace("{factor}", factor)
    return text


def generate_round0(subject: str) -> list[tuple[str, str, str]]:
    """Return (strategy, angle, question_text) triples covering every base angle."""
    out = []
    for strategy, angles in ALL_STRATEGIES.items():
        for angle, template in angles.items():
            out.append((strategy, angle, format_template(template, subject=subject)))
    return out


# ---- Deepening: generate follow-up questions from a discovered factor ----

FACTOR_FOLLOWUPS = [
    ("factor_cause", "What causes or produces {factor} in the context of {subject}?"),
    ("factor_effect", "What does {factor} cause, enable, or lead to, in the context of {subject}?"),
    ("factor_mechanism", "Through what precise mechanism does {factor} connect to {subject}?"),
    ("factor_alternative", "What could exist instead of {factor}, and why doesn't it?"),
    ("factor_evidence", "What is the actual evidence that {factor} is true or accurate, regarding {subject}?"),
    ("factor_stakeholder", "Who has an interest in {factor} being seen a certain way?"),
    ("factor_limit", "Under what conditions does {factor} stop applying to {subject}?"),
]


def generate_from_factor(subject: str, factor: Factor) -> list[tuple[str, str, str]]:
    out = []
    for angle, template in FACTOR_FOLLOWUPS:
        out.append(("factor_followup", angle, format_template(template, subject=subject, factor=factor.name)))
    for thread in factor.open_threads:
        out.append(("factor_thread", "open_thread", thread))
    return out


def uncovered_angles(state: SubjectState) -> list[tuple[str, str]]:
    all_pairs = [(s, a) for s, angles in ALL_STRATEGIES.items() for a in angles]
    return [p for p in all_pairs if f"{p[0]}:{p[1]}" not in state.covered_angles]
