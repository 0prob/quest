#!/usr/bin/env python3
"""Systematically initialize and run quest across the diagnostic and high-value topic suites.

Usage:
    python3 scripts/run_suite.py --group all --rounds 3 --batch 8
    python3 scripts/run_suite.py --group diagnostic --rounds 4 --batch 10
    python3 scripts/run_suite.py --subject bronze-age-collapse --rounds 3
    python3 scripts/run_suite.py --dry-run
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import time
from dataclasses import dataclass

# Ensure repo root is importable when invoked as `python3 scripts/run_suite.py`
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from quest import engine, llm, storage  # noqa: E402


@dataclass(frozen=True)
class TopicSpec:
    group: str  # "diagnostic" | "high-value"
    subject: str
    goal: str


TOPICS: list[TopicSpec] = [
    # Set 1: Diagnostic & optimization test cases
    TopicSpec(
        group="diagnostic",
        subject="Bronze Age Collapse",
        goal="Separate well-evidenced causal mechanisms from speculative narratives and identify feedback loops between them.",
    ),
    TopicSpec(
        group="diagnostic",
        subject="Software project deadline misses",
        goal="Map organizational, psychological, and technical drivers of schedule slippage.",
    ),
    TopicSpec(
        group="diagnostic",
        subject="U.S. healthcare administrative overhead",
        goal="Identify the actors, regulatory constraints, and equilibrium incentives maintaining current costs.",
    ),
    TopicSpec(
        group="diagnostic",
        subject="LLM reasoning definitions and criteria",
        goal="Clarify competing definitions, benchmarks, and failure modes across cognitive science and ML.",
    ),
    TopicSpec(
        group="diagnostic",
        subject="Grid-scale long-duration energy storage scarcity",
        goal="Compare thermodynamic, materials, market-design, and permitting bottlenecks.",
    ),
    # Set 2: High-value cross-disciplinary & under-clarified use-cases
    TopicSpec(
        group="high-value",
        subject="Immune systems vs distributed cybersecurity",
        goal="Extract structural analogies and disanalogies between adaptive biological immunity and zero-trust/anomaly-detection architectures.",
    ),
    TopicSpec(
        group="high-value",
        subject="Mycorrhizal networks vs supply chain resilience",
        goal="Compare resource-routing, redundancy, and single-point-of-failure trade-offs in biological vs industrial networks.",
    ),
    TopicSpec(
        group="high-value",
        subject="Aviation CRM vs surgical and software incident response",
        goal="Understand why checklist and blameless-postmortem cultures transfer well in some institutions and fail in others.",
    ),
    TopicSpec(
        group="high-value",
        subject="Urban transit geometry vs biological vascular scaling",
        goal="Identify universal scaling laws and bottlenecks in how cities and organisms distribute energy, people, and waste.",
    ),
    TopicSpec(
        group="high-value",
        subject="Reproducibility and incentive failure in biomedical research",
        goal="Map why p-hacking, reagent variability, and grant-review conservatism persist despite widespread awareness.",
    ),
    TopicSpec(
        group="high-value",
        subject="Technical debt as an economic and organizational phenomenon",
        goal="Determine when technical debt is rational capital allocation vs unpriced organizational externality.",
    ),
    TopicSpec(
        group="high-value",
        subject="The last mile of scientific discovery to industrial deployment",
        goal="Trace why lab breakthroughs stall in the 10-20 year valley of death.",
    ),
    TopicSpec(
        group="high-value",
        subject="Attention and epistemic quality in online communities",
        goal="Identify structural mechanics that cause niche high-signal forums to degrade as they scale, and rare counterexamples.",
    ),
]


def run_topic(
    spec: TopicSpec,
    rounds: int,
    batch_size: int,
    question_workers: int,
    runs_dir: str = "runs",
) -> dict:
    t0 = time.monotonic()
    slug = storage.slugify(spec.subject)
    state = storage.load_or_create(spec.subject, spec.goal, root=runs_dir)
    llm_ok = llm.available()

    round_results = []
    # In offline mode, run at most 1 round to seed pending questions without spinning empty rounds.
    target_rounds = rounds if llm_ok else min(1, rounds)
    for _ in range(target_rounds):
        orig_save = storage.save
        if runs_dir != "runs":
            storage.save = lambda s, root=runs_dir: orig_save(s, root=runs_dir)
        try:
            res = engine.run_round(state, batch_size=batch_size, max_workers=question_workers)
        finally:
            storage.save = orig_save
        round_results.append(res)
        if res["selected"] == 0:
            break
        if llm_ok and res["answered"] == 0 and res["failed"] > 0:
            break

    report = engine.coverage_report(state)
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "group": spec.group,
        "slug": slug,
        "subject": spec.subject,
        "elapsed_s": elapsed,
        "rounds_executed": len(round_results),
        "report": report,
    }


def write_summary(results: list[dict], runs_dir: str) -> tuple[str, str]:
    os.makedirs(runs_dir, exist_ok=True)
    json_path = os.path.join(runs_dir, "suite-summary.json")
    md_path = os.path.join(runs_dir, "suite-summary.md")

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Quest Suite Summary",
        "",
        "| Group | Subject | Round | Coverage | Answered / Total | Factors | Avg Conf | Open Threads | Contradictions | Time (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        r = item["report"]
        lines.append(
            f"| {item['group']} | {item['subject']} | {r['round']} | {r['base_angle_coverage']} | "
            f"{r['questions_answered']} / {r['questions_total']} | {r['factors_discovered']} | "
            f"{r['avg_factor_confidence']} | {r['open_threads_remaining']} | "
            f"{len(r.get('contradictions', []))} | {item['elapsed_s']} |"
        )
    lines.append("")
    for item in results:
        r = item["report"]
        if r.get("synthesis") or r.get("contradictions"):
            lines.append(f"## {item['subject']}")
            if r.get("synthesis"):
                lines.append(r["synthesis"])
            if r.get("contradictions"):
                lines.append("")
                lines.append("**Contradictions / Gaps:**")
                for c in r["contradictions"]:
                    lines.append(f"- {c}")
            lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run quest systematically over diagnostic and high-value topics.")
    parser.add_argument("--group", choices=["all", "diagnostic", "high-value"], default="all")
    parser.add_argument("--subject", help="Run only the topic matching this slug or substring")
    parser.add_argument("--rounds", type=int, default=3, help="Rounds per topic when LLM is available")
    parser.add_argument("--batch", type=int, default=8, help="Questions per round")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent LLM workers per round")
    parser.add_argument("--topic-workers", type=int, default=1, help="Concurrent topics (use >1 carefully for rate limits)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--dry-run", action="store_true", help="List selected topics and exit")
    args = parser.parse_args(argv)

    if args.rounds <= 0 or args.batch <= 0 or args.workers <= 0 or args.topic_workers <= 0:
        parser.error("--rounds, --batch, --workers, and --topic-workers must be positive integers")

    selected = [t for t in TOPICS if args.group == "all" or t.group == args.group]
    if args.subject:
        needle = args.subject.lower()
        selected = [
            t for t in selected
            if needle in storage.slugify(t.subject) or needle in t.subject.lower()
        ]

    if not selected:
        print("No matching topics found.", file=sys.stderr)
        return 1

    if args.dry_run:
        for t in selected:
            print(f"[{t.group}] {storage.slugify(t.subject)}: {t.subject}")
        return 0

    if not llm.available():
        print(
            "Note: no LLM API key detected — running 1 offline round per topic to seed pending questions.",
            file=sys.stderr,
        )

    results: list[dict] = []
    if args.topic_workers == 1:
        for idx, spec in enumerate(selected, 1):
            print(f"[{idx}/{len(selected)}] Running '{spec.subject}'...", flush=True)
            res = run_topic(spec, args.rounds, args.batch, args.workers, runs_dir=args.runs_dir)
            r = res["report"]
            print(
                f"    done in {res['elapsed_s']}s | cov={r['base_angle_coverage']} "
                f"answered={r['questions_answered']}/{r['questions_total']} factors={r['factors_discovered']}",
                flush=True,
            )
            results.append(res)
    else:
        with ThreadPoolExecutor(max_workers=args.topic_workers) as pool:
            futs = {
                pool.submit(run_topic, spec, args.rounds, args.batch, args.workers, args.runs_dir): spec
                for spec in selected
            }
            for fut in as_completed(futs):
                res = fut.result()
                r = res["report"]
                print(
                    f"[done] '{res['subject']}' in {res['elapsed_s']}s | cov={r['base_angle_coverage']} "
                    f"answered={r['questions_answered']}/{r['questions_total']} factors={r['factors_discovered']}",
                    flush=True,
                )
                results.append(res)
        order = {t.subject: i for i, t in enumerate(selected)}
        results.sort(key=lambda item: order.get(item["subject"], 0))

    md_path, json_path = write_summary(results, args.runs_dir)
    print(f"\nSummary written to {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
