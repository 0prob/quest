from __future__ import annotations

import json
import os
import urllib.error
from unittest.mock import patch

import pytest

from quest import cli, engine, llm, scoring, storage, strategies
from quest.models import Factor, Question, SubjectState, next_id


def test_next_id_unique():
    ids = {next_id("q") for _ in range(200)}
    assert len(ids) == 200
    assert all(i.startswith("q") for i in ids)


def test_models_roundtrip_and_unknown_fields():
    q = Question(id="q1", text="Why?", strategy="5w1h", angle="why")
    f = Factor(id="f1", name="Caffeine", kind="causal", description="Stimulant")
    s = SubjectState(subject="coffee", goal="learn", round=1, questions={"q1": q}, factors={"f1": f})
    raw = s.to_dict()
    raw["questions"]["q1"]["extra_future_field"] = 123
    raw["factors"]["f1"]["extra_future_field"] = "abc"
    loaded = SubjectState.from_dict(raw)
    assert loaded.subject == "coffee"
    assert loaded.questions["q1"].text == "Why?"
    assert loaded.factors["f1"].name == "Caffeine"


def test_storage_atomic_save_and_load(tmp_path):
    root = str(tmp_path / "runs")
    # load on missing root should not create directory
    assert storage.load("missing", root=root) is None
    assert not (tmp_path / "runs").exists()

    state = SubjectState(subject="Test Subject!", goal="test")
    path = storage.save(state, root=root)
    assert path.endswith("test-subject.json")
    loaded = storage.load("test-subject", root=root)
    assert loaded is not None
    assert loaded.subject == "Test Subject!"


def test_strategies_handles_braces():
    qs = strategies.generate_round0("{json} & {braces}")
    assert len(qs) > 40
    assert all("{subject}" not in text for _, _, text in qs)

    f = Factor(id="f1", name="{factor}", kind="structural", description="desc", open_threads=["Thread 1?"])
    fqs = strategies.generate_from_factor("{sub}", f)
    assert len(fqs) == len(strategies.FACTOR_FOLLOWUPS) + 1
    assert fqs[-1] == ("factor_thread", "open_thread", "Thread 1?")


def test_scoring_factor_leverage_bump_and_intra_batch_dedup():
    f = Factor(id="f1", name="Key Factor", kind="causal", description="d", confidence=0.2, importance=0.8)
    state = SubjectState(subject="s", goal="g", factors={"f1": f})
    q_factor = Question(id="q1", text="What causes Key Factor?", strategy="factor_followup", angle="factor_cause", parent_id="f1")
    q_base = Question(id="q2", text="What is the origin of s?", strategy="temporal", angle="origin")

    s_factor = scoring.score_question(q_factor, state)
    s_base = scoring.score_question(q_base, state)
    assert q_factor.leverage > scoring.STRATEGY_LEVERAGE["factor_followup"]
    assert q_factor.uncertainty == pytest.approx(0.8)
    assert s_factor > s_base

    # Intra-batch deduplication: near-identical questions shouldn't both be selected
    q_dup = Question(id="q3", text="What causes Key Factor?!", strategy="factor_followup", angle="factor_cause", parent_id="f1")
    selected = scoring.select_top([q_factor, q_dup, q_base], state, k=3)
    assert len(selected) == 2
    assert q_dup.status == "duplicate"


def test_run_round_respects_batch_size_and_consumes_open_threads(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "save", lambda state, root="runs": str(tmp_path / "s.json"))
    monkeypatch.setattr(llm, "available", lambda: False)

    state = SubjectState(subject="quantum computing", goal="understand")
    res0 = engine.run_round(state, batch_size=5)
    assert res0["selected"] == 5
    assert state.round == 1
    assert len(state.questions) == 5

    # Add a factor with an open thread and run round 1
    f = Factor(
        id="f1",
        name="Decoherence",
        kind="constraint",
        description="Limits coherence time",
        confidence=0.1,
        importance=0.95,
        open_threads=["How does error correction mitigate decoherence?"],
    )
    state.factors[f.id] = f
    res1 = engine.run_round(state, batch_size=8)
    assert res1["selected"] == 8
    # The open thread should have been selected and consumed from f.open_threads
    assert "How does error correction mitigate decoherence?" not in f.open_threads


def test_run_round_with_mocked_llm_links_factors_and_handles_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "save", lambda state, root="runs": str(tmp_path / "s.json"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    call_count = {"n": 0}

    def fake_complete_json(system, user, max_tokens=1500):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "answer": "Answer 1",
                "factors": [
                    {
                        "name": "Solar Irradiance",
                        "kind": "causal",
                        "description": "Desc A",
                        "confidence": 1.5,  # should clamp to 1.0
                        "importance": -0.2,  # should clamp to 0.0
                        "open_threads": ["Follow up A?"],
                    },
                    {
                        "name": "Grid Storage",
                        "kind": "invalid_kind",  # should normalize to unknown
                        "description": "Desc B",
                        "confidence": "bad",  # should fallback to 0.5
                        "importance": 0.7,
                        "open_threads": None,
                    },
                ],
            }
        raise llm.LLMUnavailable("Simulated failure")

    monkeypatch.setattr(llm, "complete_json", fake_complete_json)

    state = SubjectState(subject="test", goal="g")
    res = engine.run_round(state, batch_size=2)
    assert res == {"selected": 2, "answered": 1, "failed": 1}
    assert len(state.factors) == 2

    fa = next(f for f in state.factors.values() if f.name == "Solar Irradiance")
    fb = next(f for f in state.factors.values() if f.name == "Grid Storage")
    assert fa.confidence == 1.0
    assert fa.importance == 0.0
    assert fb.kind == "unknown"
    assert fb.confidence == 0.5
    assert fb.id in fa.related_factor_ids
    assert fa.id in fb.related_factor_ids
    assert any("LLM error" in entry for entry in state.log)


def test_llm_complete_json_parses_fences_and_handles_errors(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    with patch.object(llm, "complete", return_value="```json\n{\"answer\": \"ok\", \"factors\": []}\n```"):
        out = llm.complete_json("sys", "usr")
        assert out == {"answer": "ok", "factors": []}

    with patch.object(llm, "complete", return_value="Here is the JSON:\n{\"answer\": \"ok\"}\nThanks!"):
        out = llm.complete_json("sys", "usr")
        assert out == {"answer": "ok"}

    with patch.object(llm, "complete", return_value="not json at all"):
        with pytest.raises(llm.LLMUnavailable):
            llm.complete_json("sys", "usr")

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
        with pytest.raises(llm.LLMUnavailable):
            llm.complete("sys", "usr")


def test_cli_end_to_end_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    cli.main(["new", "solar power", "--goal", "understand economics"])
    cli.main(["run", "solar power", "--rounds", "2", "--batch", "4"])

    state = storage.load("solar-power")
    assert state is not None
    assert len(state.questions) == 4  # breaks after 1 round offline

    qid = next(iter(state.questions))
    cli.main(["answer", "solar power", qid, "--text", "PV costs fell", "--factor", "PV cost curve", "--factor-kind", "causal"])
    # Answering again with same factor name should merge, not duplicate
    cli.main(["answer", "solar power", qid, "--text", "PV costs fell sharply", "--factor", "PV cost curve", "--factor-kind", "causal"])

    updated = storage.load("solar-power")
    assert updated.questions[qid].answered_at is not None
    assert len(updated.factors) == 1
    assert len(updated.questions[qid].factors_found) == 1

    # Missing subject exits with code 1
    with pytest.raises(SystemExit) as exc:
        cli.main(["status", "nonexistent"])
    assert exc.value.code == 1


def test_factor_dedup_short_names_do_not_collide():
    state = SubjectState(subject="test", goal="g")
    fa = engine.merge_factor(state, "Factor A", "causal", "d1", 0.5, 0.5, "q1")
    fb = engine.merge_factor(state, "Factor B", "causal", "d2", 0.5, 0.5, "q1")
    assert fa.id != fb.id
    assert len(state.factors) == 2

    # Multi-word token overlap >= 0.75 should merge
    fc = engine.merge_factor(state, "Caffeine habitual dependence", "causal", "d3", 0.5, 0.5, "q1")
    fd = engine.merge_factor(state, "Caffeine habitual dependence!", "causal", "d4", 0.8, 0.7, "q2")
    assert fc.id == fd.id
    assert fc.confidence == 0.8


def test_covered_angles_pending_drain_context_and_synthesis(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "save", lambda state, root="runs": str(tmp_path / "s.json"))

    # Round 0 offline: 3 pending questions, 0 covered_angles
    monkeypatch.setattr(llm, "available", lambda: False)
    state = SubjectState(subject="nuclear fusion", goal="assess timeline")
    res0 = engine.run_round(state, batch_size=3)
    assert res0 == {"selected": 3, "answered": 0, "failed": 0}
    assert len(state.covered_angles) == 0

    # Now enable LLM: round 1 should drain the 3 pending questions + 1 new = 4
    monkeypatch.setattr(llm, "available", lambda: True)
    seen_prompts = []

    def fake_complete_json(system, user, max_tokens=1500):
        seen_prompts.append(user)
        if "Discovered factors:" in user:
            return {
                "synthesis": "Fusion progress is bottlenecked by materials and magnets.",
                "contradictions": ["Private timelines vs ITER schedule"],
            }
        return {
            "answer": "Detailed answer",
            "factors": [
                {
                    "name": "High-temperature superconductors",
                    "kind": "structural",
                    "description": "Enables compact tokamaks",
                    "confidence": 0.8,
                    "importance": 0.9,
                    "open_threads": ["What limits REBCO tape supply?"],
                }
            ],
            "factor_updates": [],
        }

    monkeypatch.setattr(llm, "complete_json", fake_complete_json)
    res1 = engine.run_round(state, batch_size=4, max_workers=2)
    assert res1 == {"selected": 4, "answered": 4, "failed": 0}
    assert len(state.covered_angles) == 4
    assert state.synthesis == "Fusion progress is bottlenecked by materials and magnets."
    assert state.contradictions == ["Private timelines vs ITER schedule"]

    # Round 2: factor_updates can lower confidence, and context includes existing factors/synthesis
    existing_factor_id = next(iter(state.factors))
    seen_prompts.clear()

    def fake_round2(system, user, max_tokens=1500):
        seen_prompts.append(user)
        if "Discovered factors:" in user:
            return {"synthesis": "Updated synthesis", "contradictions": []}
        return {
            "answer": "Skeptical evidence",
            "factors": [],
            "factor_updates": [
                {"id": existing_factor_id, "confidence_delta": -0.3, "reason": "Supply bottleneck"}
            ],
        }

    monkeypatch.setattr(llm, "complete_json", fake_round2)
    res2 = engine.run_round(state, batch_size=6, max_workers=2)
    assert res2["answered"] == 6
    assert any("Known factors so far:" in p for p in seen_prompts)
    assert any("Current working synthesis:" in p for p in seen_prompts)
    assert state.factors[existing_factor_id].confidence < 0.8
    assert len(state.asked_factor_angles) > 0


def test_pluggable_llm_providers(tmp_path, monkeypatch):
    class DummyProvider:
        def available(self) -> bool:
            return True

        def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
            return '{"ok": true}'

    llm.set_provider(DummyProvider())
    try:
        assert llm.available() is True
        assert llm.complete_json("s", "u") == {"ok": True}
    finally:
        llm.set_provider(None)

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("QUEST_PROVIDER", raising=False)
    assert isinstance(llm.get_provider(), llm.OpenAIProvider)

    monkeypatch.setenv("QUEST_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    assert isinstance(llm.get_provider(), llm.GeminiProvider)

    # Persistent XDG config fallback when env vars are unset
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("QUEST_PROVIDER", raising=False)
    cfg_path = str(tmp_path / "quest-config.json")
    monkeypatch.setattr(llm, "CONFIG_PATH", cfg_path)
    llm.save_config({"provider": "openai", "openai_api_key": "sk-saved"})
    assert llm.available() is True
    assert isinstance(llm.get_provider(), llm.OpenAIProvider)


def test_native_desktop_ui_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "CONFIG_PATH", str(tmp_path / "empty-config.json"))
    llm.set_provider(None)

    from PyQt6.QtWidgets import QApplication
    from quest import ui

    app = QApplication.instance() or QApplication([])
    runs_dir = str(tmp_path / "runs")
    os.makedirs(runs_dir, exist_ok=True)
    # Non-subject JSON files like suite-summary.json must not crash UI startup
    with open(os.path.join(runs_dir, "suite-summary.json"), "w") as f:
        json.dump([{"subject": "x"}], f)
    win = ui.QuestWindow(runs_dir=runs_dir)

    slug = win.create_subject("urban rail", "cost drivers")
    assert slug == "urban-rail"
    assert win.subject_list.count() == 1
    assert win.width() >= 960
    assert win.sidebar.minimumWidth() >= 300

    # Click Explore Next in manual mode generates questions and switches to Questions tab
    win.batch_spin.setValue(3)
    win.run_round_clicked()
    assert len(win.current_state.questions) == 3
    assert win.tabs.currentIndex() == 1

    # Simulate streaming AI answer callbacks down the list
    qid = next(iter(win.current_state.questions))
    win._on_question_started(qid)
    assert win.answering_qid == qid
    win._on_question_answered(
        qid,
        "Tunneling costs dominate",
        [{"name": "Tunneling cost", "kind": "constraint", "description": "Deep bore expense", "confidence": 0.8, "importance": 0.9, "open_threads": []}],
        [],
    )
    assert win.answering_qid is None
    assert win.current_state.questions[qid].status == "answered"
    assert len(win.current_state.factors) == 1

    # Overview cards expand/collapse on click
    win.tabs.setCurrentIndex(0)
    card = win.ov_layout.itemAt(0).widget()
    assert isinstance(card, ui.ClickableFactorCard)
    assert card.body_widget.isHidden() is True
    card._on_toggled_test = True
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(10, 10),
        QPointF(10, 10),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    card.mousePressEvent(ev)
    assert card.expanded is True
    assert card.factor_id in win.expanded_factor_ids

    # Exercise Coverage & Graph tab with full node labels
    win.tabs.setCurrentIndex(2)
    win.factor_graph.resize(600, 320)
    win.factor_graph.repaint()
    dlg = ui.SettingsDialog(win, config_path=str(tmp_path / "ui-cfg.json"))
    dlg.provider_combo.setCurrentText("openai")
    dlg.openai_edit.setText("sk-ui-test")
    dlg._save_and_accept()
    assert llm.load_config(str(tmp_path / "ui-cfg.json"))["openai_api_key"] == "sk-ui-test"

    # Delete key shortcut calls delete_subject on selected item
    called = []
    monkeypatch.setattr(win, "delete_subject", lambda s, confirm=True: called.append((s, confirm)) or True)
    win._delete_selected_subject()
    assert called == [(slug, True)]
    monkeypatch.undo()

    # Delete topic updates list and clears workspace when last topic is removed
    assert win.delete_subject(slug, confirm=False) is True
    assert win.subject_list.count() == 0
    assert win.current_state is None
    assert storage.load(slug, root=runs_dir) is None

    app.processEvents()
    win.close()


def test_run_suite_script_offline(tmp_path, monkeypatch):
    from scripts import run_suite

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.set_provider(None)

    runs_dir = str(tmp_path / "runs")
    rc = run_suite.main([
        "--group", "diagnostic",
        "--subject", "bronze-age",
        "--rounds", "2",
        "--batch", "4",
        "--runs-dir", runs_dir,
    ])
    assert rc == 0
    assert (tmp_path / "runs" / "bronze-age-collapse.json").exists()
    assert (tmp_path / "runs" / "suite-summary.md").exists()
    assert (tmp_path / "runs" / "suite-summary.json").exists()



