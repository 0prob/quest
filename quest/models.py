"""Data model for the question-driven research engine."""
from __future__ import annotations

import itertools
import time
import uuid
from dataclasses import dataclass, field, asdict, fields
from typing import Optional

_id_counter = itertools.count(1)

VALID_FACTOR_KINDS = (
    "causal",
    "structural",
    "actor",
    "constraint",
    "consequence",
    "analogy",
    "unknown",
)


def next_id(prefix: str) -> str:
    return f"{prefix}{next(_id_counter)}_{uuid.uuid4().hex[:6]}"


@dataclass
class Question:
    id: str
    text: str
    strategy: str          # which generation strategy produced it (e.g. "5w1h", "causal_chain")
    angle: str              # the specific angle/dimension within the strategy
    parent_id: Optional[str] = None   # question or finding that spawned this one
    depth: int = 0
    status: str = "pending"  # pending | answered | pruned | duplicate
    novelty: float = 0.0
    leverage: float = 0.0
    uncertainty: float = 0.0
    score: float = 0.0
    answer: Optional[str] = None
    factors_found: list[str] = field(default_factory=list)  # factor ids surfaced by answering this
    created_at: float = field(default_factory=time.time)
    answered_at: Optional[float] = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class Factor:
    """A discrete piece of knowledge: an entity, cause, mechanism, constraint, actor, etc.
    connected to the subject's existence or behavior."""
    id: str
    name: str
    kind: str               # causal | structural | actor | constraint | consequence | analogy | unknown
    description: str
    confidence: float = 0.5      # how well-established this factor is
    importance: float = 0.5      # estimated leverage/centrality
    source_question_id: Optional[str] = None
    related_factor_ids: list[str] = field(default_factory=list)
    open_threads: list[str] = field(default_factory=list)  # follow-up angles not yet asked
    created_at: float = field(default_factory=time.time)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class SubjectState:
    subject: str
    goal: str
    round: int = 0
    questions: dict[str, Question] = field(default_factory=dict)
    factors: dict[str, Factor] = field(default_factory=dict)
    covered_angles: set[str] = field(default_factory=set)   # strategy:angle pairs already answered
    asked_factor_angles: set[str] = field(default_factory=set)  # factor_id:angle pairs already generated
    seen_texts: set[str] = field(default_factory=set)        # normalized question text, for dedup
    synthesis: str = ""
    contradictions: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "subject": self.subject,
            "goal": self.goal,
            "round": self.round,
            "questions": {k: v.to_dict() for k, v in self.questions.items()},
            "factors": {k: v.to_dict() for k, v in self.factors.items()},
            "covered_angles": sorted(self.covered_angles),
            "asked_factor_angles": sorted(self.asked_factor_angles),
            "seen_texts": sorted(self.seen_texts),
            "synthesis": self.synthesis,
            "contradictions": self.contradictions,
            "log": self.log,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(subject=d["subject"], goal=d["goal"], round=d.get("round", 0))
        s.questions = {k: Question.from_dict(v) for k, v in d.get("questions", {}).items()}
        s.factors = {k: Factor.from_dict(v) for k, v in d.get("factors", {}).items()}
        s.covered_angles = set(d.get("covered_angles", []))
        s.asked_factor_angles = set(d.get("asked_factor_angles", []))
        s.seen_texts = set(d.get("seen_texts", []))
        s.synthesis = d.get("synthesis", "")
        s.contradictions = d.get("contradictions", [])
        s.log = d.get("log", [])
        return s
