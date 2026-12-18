"""JSON persistence for a SubjectState."""
from __future__ import annotations

import json
import os
import tempfile

from .models import SubjectState


def path_for(slug: str, root: str = "runs") -> str:
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{slug}.json")


def slugify(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in text).strip("-")[:60] or "subject"


def save(state: SubjectState, root: str = "runs") -> str:
    p = path_for(slugify(state.subject), root)
    fd, tmp_path = tempfile.mkstemp(dir=root, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state.to_dict(), f, indent=2)
        os.replace(tmp_path, p)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return p


def load(slug: str, root: str = "runs") -> SubjectState | None:
    p = os.path.join(root, f"{slug}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        data = json.load(f)
    if not isinstance(data, dict) or "subject" not in data or "goal" not in data:
        return None
    return SubjectState.from_dict(data)


def load_or_create(subject: str, goal: str, root: str = "runs") -> SubjectState:
    slug = slugify(subject)
    existing = load(slug, root)
    if existing:
        return existing
    return SubjectState(subject=subject, goal=goal)


def list_runs(root: str = "runs") -> list[str]:
    if not os.path.isdir(root):
        return []
    return sorted(
        f[:-5] for f in os.listdir(root)
        if f.endswith(".json") and not f.startswith(".tmp_") and f != "suite-summary.json"
    )


def delete(slug: str, root: str = "runs") -> bool:
    p = os.path.join(root, f"{slug}.json")
    if os.path.exists(p):
        os.unlink(p)
        return True
    return False
