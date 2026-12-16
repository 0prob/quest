"""CLI for the quest engine.

    python -m quest new "subject" --goal "..."
    python -m quest run "subject" --rounds 5 --batch 12
    python -m quest status "subject"
    python -m quest report "subject"
    python -m quest questions "subject" [--pending]
    python -m quest answer "subject" <question_id> --text "..."
"""
from __future__ import annotations

import argparse
import sys
import time
import webbrowser

from . import engine, llm, storage, web
from .models import VALID_FACTOR_KINDS


def cmd_new(args):
    state = storage.load_or_create(args.subject, args.goal or "understand this subject comprehensively")
    storage.save(state)
    print(f"initialized: {args.subject} -> runs/{storage.slugify(args.subject)}.json")


def cmd_run(args):
    if args.rounds <= 0 or args.batch <= 0:
        print("--rounds and --batch must be positive integers", file=sys.stderr)
        sys.exit(1)
    state = storage.load_or_create(args.subject, args.goal or "understand this subject comprehensively")
    if not llm.available():
        print("warning: no LLM API key set (ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY) — "
              "questions will be generated but not auto-answered.",
              file=sys.stderr)
    for _ in range(args.rounds):
        result = engine.run_round(state, batch_size=args.batch)
        print(f"round {state.round}: selected={result['selected']} "
              f"answered={result['answered']} failed={result['failed']}")
        if result["selected"] == 0 or (result["answered"] == 0 and not llm.available()):
            break
    report = engine.coverage_report(state)
    _print_report(report)


def cmd_status(args):
    state = storage.load(storage.slugify(args.subject))
    if not state:
        print("no such subject; run `new` first", file=sys.stderr)
        sys.exit(1)
    _print_report(engine.coverage_report(state))


def cmd_report(args):
    state = storage.load(storage.slugify(args.subject))
    if not state:
        print("no such subject; run `new` first", file=sys.stderr)
        sys.exit(1)
    report = engine.coverage_report(state)
    _print_report(report)
    print("\n--- top factors ---")
    ranked = sorted(state.factors.values(), key=lambda f: f.importance, reverse=True)
    for f in ranked:
        print(f"[{f.kind}] {f.name} (importance={f.importance:.2f}, confidence={f.confidence:.2f})")
        print(f"    {f.description}")
        if f.open_threads:
            print(f"    open threads: {'; '.join(f.open_threads)}")


def cmd_questions(args):
    state = storage.load(storage.slugify(args.subject))
    if not state:
        print("no such subject; run `new` first", file=sys.stderr)
        sys.exit(1)
    for q in state.questions.values():
        if args.pending and q.status != "pending":
            continue
        print(f"{q.id}\t[{q.status}]\t({q.strategy}/{q.angle})\t{q.text}")
        if q.answer:
            print(f"    -> {q.answer[:300]}")


def cmd_answer(args):
    state = storage.load(storage.slugify(args.subject))
    if not state or args.question_id not in state.questions:
        print("unknown subject or question id", file=sys.stderr)
        sys.exit(1)
    q = state.questions[args.question_id]
    q.answer = args.text
    q.status = "answered"
    q.answered_at = time.time()
    state.covered_angles.add(f"{q.strategy}:{q.angle}")
    if args.factor:
        f = engine.merge_factor(
            state, args.factor, args.factor_kind, args.text, 0.6, 0.6, q.id
        )
        if f.id not in q.factors_found:
            q.factors_found.append(f.id)
    storage.save(state)
    print(f"recorded answer for {q.id}")


def cmd_ui(args):
    server = web.create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"quest UI running at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()


def _print_report(report: dict):
    print(f"round: {report['round']}")
    print(f"base angle coverage: {report['base_angle_coverage']}")
    print(f"questions: {report['questions_total']} total, "
          f"{report['questions_answered']} answered, {report['questions_pending']} pending")
    print(f"factors discovered: {report['factors_discovered']} "
          f"(avg confidence {report['avg_factor_confidence']})")
    print(f"open threads remaining: {report['open_threads_remaining']}")
    if report["top_factors"]:
        print("top factors:")
        for name, imp, conf in report["top_factors"]:
            print(f"  - {name} (importance={imp}, confidence={conf})")
    if report.get("synthesis"):
        print(f"synthesis: {report['synthesis']}")
    if report.get("contradictions"):
        print("contradictions:")
        for c in report["contradictions"]:
            print(f"  - {c}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="quest")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="initialize a subject")
    p_new.add_argument("subject")
    p_new.add_argument("--goal")
    p_new.set_defaults(func=cmd_new)

    p_run = sub.add_parser("run", help="run N rounds of generate->score->answer->extract")
    p_run.add_argument("subject")
    p_run.add_argument("--goal")
    p_run.add_argument("--rounds", type=int, default=1)
    p_run.add_argument("--batch", type=int, default=12)
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="quick coverage summary")
    p_status.add_argument("subject")
    p_status.set_defaults(func=cmd_status)

    p_report = sub.add_parser("report", help="full report incl. all factors")
    p_report.add_argument("subject")
    p_report.set_defaults(func=cmd_report)

    p_questions = sub.add_parser("questions", help="list questions")
    p_questions.add_argument("subject")
    p_questions.add_argument("--pending", action="store_true")
    p_questions.set_defaults(func=cmd_questions)

    p_answer = sub.add_parser("answer", help="manually record an answer (offline mode)")
    p_answer.add_argument("subject")
    p_answer.add_argument("question_id")
    p_answer.add_argument("--text", required=True)
    p_answer.add_argument("--factor")
    p_answer.add_argument("--factor-kind", default="unknown", choices=VALID_FACTOR_KINDS)
    p_answer.set_defaults(func=cmd_answer)

    p_ui = sub.add_parser("ui", help="launch the local web UI")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8420)
    p_ui.add_argument("--open", action="store_true", help="open browser automatically")
    p_ui.set_defaults(func=cmd_ui)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
