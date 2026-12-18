"""True native desktop UI for quest built with PyQt6."""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from . import engine, llm, storage, strategies
from .models import VALID_FACTOR_KINDS, Factor, Question, SubjectState

_ICON_PATH = os.path.join(os.path.dirname(__file__), "assets", "quest.svg")

STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0b0f17;
    color: #e5ecf6;
}
QWidget {
    color: #e5ecf6;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
}
QFrame#sidebar {
    background-color: #111827;
    border-right: 1px solid #243047;
}
QFrame#card {
    background-color: #111827;
    border: 1px solid #243047;
    border-radius: 8px;
}
QFrame#summaryCard {
    background-color: #131e33;
    border: 1px solid #2d4268;
    border-radius: 8px;
}
QListWidget {
    background-color: #111827;
    border: none;
    outline: none;
}
QListWidget::item {
    padding: 9px 10px;
    border-radius: 6px;
    margin-bottom: 4px;
}
QListWidget::item:hover {
    background-color: #161f31;
}
QListWidget::item:selected {
    background-color: #1a2740;
    border: 1px solid #3b82f6;
}
QPushButton {
    background-color: #161f31;
    border: 1px solid #243047;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    border-color: #60a5fa;
}
QPushButton#primaryBtn {
    background-color: #3b82f6;
    border-color: #3b82f6;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background-color: #2563eb;
}
QPushButton#primaryBtn:disabled {
    background-color: #1e3a6d;
    border-color: #1e3a6d;
    color: #8b9bb4;
}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {
    background-color: #0b0f17;
    border: 1px solid #243047;
    border-radius: 6px;
    padding: 6px 9px;
    color: #e5ecf6;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #60a5fa;
}
QTabWidget::pane {
    border: 1px solid #243047;
    border-radius: 8px;
    background-color: #0b0f17;
}
QTabBar::tab {
    background-color: #111827;
    border: 1px solid #243047;
    padding: 8px 16px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 4px;
    color: #8b9bb4;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #161f31;
    color: #e5ecf6;
    border-bottom-color: #161f31;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QProgressBar {
    background-color: #111827;
    border: 1px solid #243047;
    border-radius: 4px;
    height: 7px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}
"""


def _human_label(slug: str) -> str:
    return slug.replace("_", " ").strip().title()


def _confidence_label(conf: float) -> tuple[str, str]:
    pct = int(round(conf * 100))
    if conf >= 0.75:
        return f"High ({pct}%)", "#34d399"
    if conf >= 0.45:
        return f"Medium ({pct}%)", "#fbbf24"
    return f"Low ({pct}%)", "#f87171"


def _provider_label() -> tuple[bool, str]:
    try:
        provider = llm.get_provider()
        avail = provider.available()
        name = type(provider).__name__.replace("Provider", "").lower()
    except llm.LLMUnavailable:
        avail = False
        name = "unavailable"
    return avail, (f"AI Ready ({name})" if avail else "Manual Mode · Configure AI")


_KIND_COLORS = {
    "causal": "#3b82f6",
    "structural": "#14b8a6",
    "actor": "#a78bfa",
    "constraint": "#f87171",
    "consequence": "#34d399",
    "analogy": "#f472b6",
    "unknown": "#94a3b8",
}


class RoundWorker(QThread):
    question_started = pyqtSignal(str)
    question_answered = pyqtSignal(str, str, list, list)
    question_failed = pyqtSignal(str, str)
    finished_round = pyqtSignal(dict)
    failed_round = pyqtSignal(str)

    def __init__(self, state: SubjectState, questions: list[Question], runs_dir: str):
        super().__init__()
        self.state = state
        self.questions = questions
        self.runs_dir = runs_dir

    def run(self) -> None:
        answered, failed = 0, 0
        try:
            for q in self.questions:
                self.question_started.emit(q.id)
                ctx = engine._build_context_block(self.state, q)
                try:
                    answer, factors, updates = engine._answer_with_context(
                        self.state.subject, self.state.goal, q, ctx
                    )
                    self.question_answered.emit(q.id, answer, factors, updates)
                    answered += 1
                except llm.LLMUnavailable as exc:
                    self.question_failed.emit(q.id, str(exc))
                    failed += 1
            if answered > 0:
                try:
                    engine.synthesize(self.state)
                except llm.LLMUnavailable:
                    pass
            self.finished_round.emit(
                {"selected": len(self.questions), "answered": answered, "failed": failed}
            )
        except Exception as exc:  # pragma: no cover
            self.failed_round.emit(str(exc))


class NewTopicDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("New Research Topic")
        self.setMinimumWidth(420)
        layout = QFormLayout(self)
        layout.setSpacing(10)

        self.subject_edit = QLineEdit()
        self.subject_edit.setPlaceholderText("e.g. Bronze Age Collapse")
        self.goal_edit = QLineEdit()
        self.goal_edit.setPlaceholderText("What do you want to learn? (optional)")

        layout.addRow("Topic:", self.subject_edit)
        layout.addRow("Goal:", self.goal_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


class SettingsDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, config_path: Optional[str] = None):
        super().__init__(parent)
        self.config_path = config_path
        self.setWindowTitle("AI Provider Setup")
        self.setMinimumWidth(460)
        cfg = llm.load_config(self.config_path)

        layout = QFormLayout(self)
        layout.setSpacing(10)

        hint = QLabel("Optional: add an API key to auto-answer questions. Leave blank for Manual Mode.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8b9bb4; font-size: 12px;")
        layout.addRow(hint)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["auto", "anthropic", "openai", "gemini"])
        cur_prov = str(cfg.get("provider", "auto") or "auto").lower()
        idx = self.provider_combo.findText(cur_prov)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)

        self.anthropic_edit = QLineEdit(str(cfg.get("anthropic_api_key", "")))
        self.anthropic_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.anthropic_edit.setPlaceholderText("sk-ant-...")

        self.openai_edit = QLineEdit(str(cfg.get("openai_api_key", "")))
        self.openai_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.openai_edit.setPlaceholderText("sk-...")

        self.gemini_edit = QLineEdit(str(cfg.get("gemini_api_key", "")))
        self.gemini_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.gemini_edit.setPlaceholderText("AIza...")

        self.model_edit = QLineEdit(str(cfg.get("model", "")))
        self.model_edit.setPlaceholderText("Optional model override")

        self.base_url_edit = QLineEdit(str(cfg.get("openai_base_url", "")))
        self.base_url_edit.setPlaceholderText("Optional (e.g. http://localhost:11434/v1)")

        layout.addRow("Provider:", self.provider_combo)
        layout.addRow("Anthropic Key:", self.anthropic_edit)
        layout.addRow("OpenAI Key:", self.openai_edit)
        layout.addRow("Gemini Key:", self.gemini_edit)
        layout.addRow("Model:", self.model_edit)
        layout.addRow("OpenAI Base URL:", self.base_url_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _save_and_accept(self) -> None:
        cfg = {
            "provider": self.provider_combo.currentText(),
            "anthropic_api_key": self.anthropic_edit.text().strip(),
            "openai_api_key": self.openai_edit.text().strip(),
            "gemini_api_key": self.gemini_edit.text().strip(),
            "model": self.model_edit.text().strip(),
            "openai_base_url": self.base_url_edit.text().strip(),
        }
        llm.save_config(cfg, self.config_path)
        self.accept()


class AnswerDialog(QDialog):
    def __init__(self, question: Question, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Answer Question")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        q_lbl = QLabel(question.text)
        q_lbl.setWordWrap(True)
        q_lbl.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(q_lbl)

        self.answer_edit = QPlainTextEdit()
        self.answer_edit.setPlaceholderText("Write what you found...")
        self.answer_edit.setMinimumHeight(110)
        layout.addWidget(self.answer_edit)

        form = QFormLayout()
        self.factor_edit = QLineEdit()
        self.factor_edit.setPlaceholderText("Key factor or takeaway (optional)")
        self.kind_combo = QComboBox()
        self.kind_combo.addItems(list(VALID_FACTOR_KINDS))
        form.addRow("Key Insight:", self.factor_edit)
        form.addRow("Type:", self.kind_combo)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class FactorGraphWidget(QWidget):
    factor_selected = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(320)
        self.setMouseTracking(True)
        self._factors: list[Factor] = []
        self._positions: dict[str, tuple[float, float, float]] = {}
        self._selected_id: Optional[str] = None

    def set_factors(self, factors: list[Factor], selected_id: Optional[str] = None) -> None:
        self._factors = sorted(factors, key=lambda f: f.importance, reverse=True)[:16]
        self._selected_id = selected_id
        self.update()

    def _compute_positions(self) -> dict[str, tuple[float, float, float]]:
        pos: dict[str, tuple[float, float, float]] = {}
        n = len(self._factors)
        if n == 0:
            return pos
        w = max(320, self.width())
        h = max(240, self.height())
        cx, cy = w / 2.0, h / 2.0 - 8.0
        rx = max(90.0, w * 0.37)
        ry = max(70.0, h * 0.33)
        for idx, f in enumerate(self._factors):
            angle = (2.0 * math.pi * idx) / n - math.pi / 2.0
            r = 8.0 + f.importance * 9.0
            pos[f.id] = (cx + rx * math.cos(angle), cy + ry * math.sin(angle), r)
        return pos

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#111827"))

        if not self._factors:
            painter.setPen(QColor("#8b9bb4"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No insights discovered yet.")
            return

        self._positions = self._compute_positions()
        seen_edges: set[tuple[str, str]] = set()
        for f in self._factors:
            if f.id not in self._positions:
                continue
            x1, y1, _ = self._positions[f.id]
            for other in f.related_factor_ids:
                if other not in self._positions:
                    continue
                edge = (min(f.id, other), max(f.id, other))
                if edge in seen_edges:
                    continue
                seen_edges.add(edge)
                x2, y2, _ = self._positions[other]
                active = (
                    self._selected_id is None
                    or self._selected_id == f.id
                    or self._selected_id == other
                )
                color = QColor("#60a5fa") if active else QColor("#243047")
                color.setAlpha(180 if active else 65)
                painter.setPen(QPen(color, 1.5))
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        for f in self._factors:
            x, y, r = self._positions[f.id]
            is_sel = self._selected_id == f.id
            fill = QColor(_KIND_COLORS.get(f.kind, "#3b82f6"))
            painter.setBrush(fill)
            border_pen = QPen(QColor("#fbbf24"), 3) if is_sel else QPen(QColor("#0b0f17"), 2)
            painter.setPen(border_pen)
            painter.drawEllipse(int(x - r), int(y - r), int(2 * r), int(2 * r))
            painter.setPen(QColor("#e5ecf6") if is_sel else QColor("#cfd9e8"))
            painter.drawText(
                int(x - 90),
                int(y + r + 3),
                180,
                34,
                int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap),
                f.name,
            )

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        px = event.position().x()
        py = event.position().y()
        for f in self._factors:
            if f.id not in self._positions:
                continue
            x, y, r = self._positions[f.id]
            if (px - x) ** 2 + (py - y) ** 2 <= (r + 6) ** 2:
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"{f.name} [{_human_label(f.kind)}]\nConfidence: {int(f.confidence * 100)}% · Importance: {int(f.importance * 100)}%",
                    self,
                )
                return
        QToolTip.hideText()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        px = event.position().x()
        py = event.position().y()
        for fid, (x, y, r) in self._positions.items():
            if (px - x) ** 2 + (py - y) ** 2 <= (r + 6) ** 2:
                next_id = "" if self._selected_id == fid else fid
                self._selected_id = next_id or None
                self.factor_selected.emit(next_id)
                self.update()
                return


class ClickableFactorCard(QFrame):
    toggled = pyqtSignal(str, bool)

    def __init__(self, factor: Factor, state: SubjectState, expanded: bool, highlighted: bool, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.factor_id = factor.id
        self.expanded = expanded
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if highlighted:
            self.setStyleSheet("QFrame#card { border: 1px solid #fbbf24; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        conf_txt, conf_col = _confidence_label(factor.confidence)
        arrow = "▾" if expanded else "▸"
        self.header_lbl = QLabel(
            f"<b>{arrow}  {factor.name}</b> &nbsp; <span style='color:#8b9bb4;'>[{_human_label(factor.kind)}]</span>"
            f" &nbsp; <span style='color:{conf_col};'>Confidence: {conf_txt}</span>"
        )
        self.header_lbl.setWordWrap(True)
        lay.addWidget(self.header_lbl)

        self.body_widget = QWidget()
        body_lay = QVBoxLayout(self.body_widget)
        body_lay.setContentsMargins(14, 2, 0, 2)
        body_lay.setSpacing(4)

        desc = QLabel(factor.description or "No summary recorded yet.")
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #cfd9e8;")
        body_lay.addWidget(desc)

        if factor.related_factor_ids:
            rel_names = [state.factors[rid].name for rid in factor.related_factor_ids if rid in state.factors]
            if rel_names:
                rel = QLabel("Connected to: " + ", ".join(rel_names))
                rel.setWordWrap(True)
                rel.setStyleSheet("color: #60a5fa; font-size: 12px;")
                body_lay.addWidget(rel)

        if factor.open_threads:
            ot = QLabel("Next to explore: " + "  ·  ".join(factor.open_threads))
            ot.setWordWrap(True)
            ot.setStyleSheet("color: #fbbf24; font-size: 12px;")
            body_lay.addWidget(ot)

        self.body_widget.setVisible(expanded)
        lay.addWidget(self.body_widget)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.expanded = not self.expanded
            self.body_widget.setVisible(self.expanded)
            txt = self.header_lbl.text()
            if self.expanded:
                self.header_lbl.setText(txt.replace("▸", "▾", 1))
            else:
                self.header_lbl.setText(txt.replace("▾", "▸", 1))
            self.toggled.emit(self.factor_id, self.expanded)
        super().mousePressEvent(event)


class QuestWindow(QMainWindow):
    def __init__(self, runs_dir: str = "runs"):
        super().__init__()
        self.runs_dir = runs_dir
        self.current_slug: Optional[str] = None
        self.current_state: Optional[SubjectState] = None
        self.selected_factor_id: Optional[str] = None
        self.expanded_factor_ids: set[str] = set()
        self.answering_qid: Optional[str] = None
        self._question_cards: dict[str, QFrame] = {}
        self._worker: Optional[RoundWorker] = None

        self.setWindowTitle("Quest — Research Explorer")
        if os.path.exists(_ICON_PATH):
            self.setWindowIcon(QIcon(_ICON_PATH))
        self.setStyleSheet(STYLESHEET)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(self.splitter)

        # ---- Left Sidebar ----
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setMinimumWidth(300)
        sb_layout = QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(12, 14, 12, 14)
        sb_layout.setSpacing(10)

        title = QLabel("Quest")
        title.setStyleSheet("font-size: 19px; font-weight: 700;")
        sb_layout.addWidget(title)

        self.new_btn = QPushButton("+ New Topic")
        self.new_btn.setObjectName("primaryBtn")
        self.new_btn.clicked.connect(self.open_new_subject_dialog)
        sb_layout.addWidget(self.new_btn)

        self.subject_list = QListWidget()
        self.subject_list.setWordWrap(True)
        self.subject_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.subject_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.subject_list.customContextMenuRequested.connect(self._on_subject_context_menu)
        self.subject_list.itemSelectionChanged.connect(self._on_subject_selected)
        self.delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.subject_list)
        self.delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.delete_shortcut.activated.connect(self._delete_selected_subject)
        sb_layout.addWidget(self.subject_list, 1)

        self.settings_btn = QPushButton()
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        sb_layout.addWidget(self.settings_btn)

        self.splitter.addWidget(self.sidebar)

        # ---- Right Main Area ----
        main = QWidget()
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(20, 18, 20, 18)
        main_layout.setSpacing(12)

        # Top Action Bar
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        self.subject_title = QLabel("Select or create a topic")
        self.subject_title.setStyleSheet("font-size: 21px; font-weight: 700;")
        self.subject_title.setWordWrap(True)
        self.subject_goal = QLabel("")
        self.subject_goal.setStyleSheet("color: #8b9bb4;")
        self.subject_goal.setWordWrap(True)
        title_col.addWidget(self.subject_title)
        title_col.addWidget(self.subject_goal)
        header_row.addLayout(title_col, 1)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 50)
        self.batch_spin.setValue(6)
        self.batch_spin.setToolTip("Number of questions per exploration step")
        self.run_btn = QPushButton("Explore Next")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.clicked.connect(self.run_round_clicked)

        header_row.addWidget(QLabel("Questions:"))
        header_row.addWidget(self.batch_spin)
        header_row.addWidget(self.run_btn)
        main_layout.addLayout(header_row)

        # Single compact progress strip
        prog_row = QHBoxLayout()
        self.progress_lbl = QLabel("No topic selected")
        self.progress_lbl.setStyleSheet("color: #8b9bb4; font-size: 12px;")
        self.progress_lbl.setToolTip(
            "% explored = percentage of the 52 base research angles (across 10 strategies) with at least one answered question"
        )
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setToolTip(self.progress_lbl.toolTip())
        prog_row.addWidget(self.progress_lbl, 1)
        prog_row.addWidget(self.progress_bar)
        main_layout.addLayout(prog_row)

        # 3 Clean Tabs: Overview | Questions | Coverage & Graph
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        # Tab 1: Overview
        ov_tab = QWidget()
        ov_lay = QVBoxLayout(ov_tab)
        ov_lay.setContentsMargins(10, 10, 10, 10)
        self.ov_scroll = QScrollArea()
        self.ov_scroll.setWidgetResizable(True)
        self.ov_container = QWidget()
        self.ov_layout = QVBoxLayout(self.ov_container)
        self.ov_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.ov_layout.setSpacing(10)
        self.ov_scroll.setWidget(self.ov_container)
        ov_lay.addWidget(self.ov_scroll)
        self.tabs.addTab(ov_tab, "Overview")

        # Tab 2: Questions
        q_tab = QWidget()
        q_tab_layout = QVBoxLayout(q_tab)
        q_tab_layout.setContentsMargins(10, 10, 10, 10)
        q_filter_row = QHBoxLayout()
        self.q_status_combo = QComboBox()
        self.q_status_combo.addItems(["all", "pending", "answered"])
        self.q_status_combo.currentTextChanged.connect(self._render_questions)
        self.q_strat_combo = QComboBox()
        self.q_strat_combo.addItem("all strategies")
        self.q_strat_combo.currentTextChanged.connect(self._render_questions)
        self.q_search = QLineEdit()
        self.q_search.setPlaceholderText("Search questions...")
        self.q_search.textChanged.connect(self._render_questions)
        q_filter_row.addWidget(self.q_status_combo)
        q_filter_row.addWidget(self.q_strat_combo)
        q_filter_row.addWidget(self.q_search, 1)
        q_tab_layout.addLayout(q_filter_row)

        self.q_scroll = QScrollArea()
        self.q_scroll.setWidgetResizable(True)
        self.q_container = QWidget()
        self.q_list_layout = QVBoxLayout(self.q_container)
        self.q_list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.q_scroll.setWidget(self.q_container)
        q_tab_layout.addWidget(self.q_scroll, 1)
        self.tabs.addTab(q_tab, "Questions")

        # Tab 3: Coverage & Graph
        cg_tab = QWidget()
        cg_layout = QVBoxLayout(cg_tab)
        cg_layout.setContentsMargins(10, 10, 10, 10)
        cg_splitter = QSplitter(Qt.Orientation.Vertical)

        graph_pane = QWidget()
        gp_lay = QVBoxLayout(graph_pane)
        gp_lay.setContentsMargins(0, 0, 0, 6)
        gp_lay.setSpacing(6)

        kind_legend = QLabel(
            "Insights Graph (click a node to inspect):  "
            + "  ".join(
                f"<span style='color:{col};'>● {_human_label(k)}</span>"
                for k, col in _KIND_COLORS.items()
            )
        )
        kind_legend.setWordWrap(True)
        kind_legend.setStyleSheet("font-size: 11px; color: #8b9bb4;")
        gp_lay.addWidget(kind_legend)

        self.factor_graph = FactorGraphWidget()
        self.factor_graph.factor_selected.connect(self._on_graph_factor_selected)
        gp_lay.addWidget(self.factor_graph, 1)

        self.graph_detail_lbl = QLabel("Click any node above to view its full explanation and connections.")
        self.graph_detail_lbl.setWordWrap(True)
        self.graph_detail_lbl.setStyleSheet(
            "background-color: #111827; border: 1px solid #243047; border-radius: 6px; padding: 8px 10px; color: #cfd9e8;"
        )
        gp_lay.addWidget(self.graph_detail_lbl)
        cg_splitter.addWidget(graph_pane)

        cov_pane = QWidget()
        cp_lay = QVBoxLayout(cov_pane)
        cp_lay.setContentsMargins(0, 6, 0, 0)
        cp_lay.setSpacing(6)
        legend = QLabel(
            "52-Angle Coverage Map:  "
            "<span style='color:#34d399;'>● Explored</span>  &nbsp; "
            "<span style='color:#fbbf24;'>◐ Queued</span>  &nbsp; "
            "<span style='color:#8b9bb4;'>○ Remaining</span>"
        )
        legend.setStyleSheet("font-size: 12px; padding: 2px;")
        cp_lay.addWidget(legend)

        self.m_scroll = QScrollArea()
        self.m_scroll.setWidgetResizable(True)
        self.m_container = QWidget()
        self.m_grid = QGridLayout(self.m_container)
        self.m_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.m_scroll.setWidget(self.m_container)
        cp_lay.addWidget(self.m_scroll, 1)
        cg_splitter.addWidget(cov_pane)
        cg_splitter.setSizes([380, 260])

        cg_layout.addWidget(cg_splitter)
        self.tabs.addTab(cg_tab, "Coverage & Graph")

        self.splitter.addWidget(main)
        self.splitter.setStretchFactor(1, 1)

        self.refresh_subjects()
        self._fit_window_to_topics()

    def _fit_window_to_topics(self) -> None:
        fm = self.subject_list.fontMetrics()
        max_w = 0
        for i in range(self.subject_list.count()):
            text = self.subject_list.item(i).text()
            for line in text.splitlines():
                max_w = max(max_w, fm.horizontalAdvance(line))
        sidebar_w = max(300, min(max_w + 64, 540))
        self.sidebar.setMinimumWidth(min(sidebar_w, 340))
        target_w = sidebar_w + 900
        target_h = 820
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(960, avail.width() - 40))
            target_h = min(target_h, max(680, avail.height() - 40))
        self.resize(target_w, target_h)
        self.splitter.setSizes([sidebar_w, max(600, target_w - sidebar_w)])

    def _update_llm_badge(self) -> None:
        avail, text = _provider_label()
        self.settings_btn.setText(text)
        border = "#34d399" if avail else "#fbbf24"
        self.settings_btn.setStyleSheet(
            f"background-color: #161f31; border: 1px solid {border}; border-radius: 6px; padding: 7px 9px; font-size: 12px; text-align: left;"
        )

    def refresh_subjects(self, select_slug: Optional[str] = None) -> None:
        self._update_llm_badge()
        target = select_slug or self.current_slug
        slugs = storage.list_runs(self.runs_dir)
        self.subject_list.blockSignals(True)
        self.subject_list.clear()
        selected_row = -1
        for idx, slug in enumerate(slugs):
            st = storage.load(slug, root=self.runs_dir)
            if not st:
                continue
            rep = engine.coverage_report(st)
            cov_num, cov_den = (int(x) for x in rep["base_angle_coverage"].split("/"))
            pct = int((cov_num / cov_den) * 100) if cov_den else 0
            item = QListWidgetItem(f"{st.subject}\nRound {rep['round']} · {pct}% explored · {rep['factors_discovered']} insights")
            item.setData(Qt.ItemDataRole.UserRole, slug)
            self.subject_list.addItem(item)
            if slug == target:
                selected_row = idx
        if selected_row == -1 and self.subject_list.count() > 0:
            selected_row = 0
        if selected_row >= 0:
            self.subject_list.setCurrentRow(selected_row)
            self.current_slug = self.subject_list.item(selected_row).data(Qt.ItemDataRole.UserRole)
        else:
            self.current_slug = None
        self.subject_list.blockSignals(False)
        self.load_current_subject()

    def _on_subject_selected(self) -> None:
        items = self.subject_list.selectedItems()
        if not items:
            return
        self.current_slug = items[0].data(Qt.ItemDataRole.UserRole)
        self.selected_factor_id = None
        self.load_current_subject()

    def load_current_subject(self) -> None:
        if not self.current_slug:
            self.current_state = None
            self.run_btn.setEnabled(False)
            self._clear_workspace()
            return
        self.current_state = storage.load(self.current_slug, root=self.runs_dir)
        self.run_btn.setEnabled(self.current_state is not None)
        if self.current_state:
            self._render_all()
        else:
            self._clear_workspace()

    def _clear_workspace(self) -> None:
        self.subject_title.setText("Select or create a topic")
        self.subject_goal.setText("")
        self.progress_bar.setValue(0)
        self.progress_lbl.setText("No topic selected")
        self.tabs.setTabText(0, "Overview")
        self.tabs.setTabText(1, "Questions")
        self._clear_layout(self.ov_layout)
        self._clear_layout(self.q_list_layout)
        self.factor_graph.set_factors([])
        self._clear_layout(self.m_grid)

    def _delete_selected_subject(self) -> None:
        item = self.subject_list.currentItem()
        if not item:
            return
        self.delete_subject(item.data(Qt.ItemDataRole.UserRole), confirm=True)

    def _on_subject_context_menu(self, pos) -> None:
        item = self.subject_list.itemAt(pos)
        if not item:
            return
        slug = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        delete_action = menu.addAction("Delete Topic")
        chosen = menu.exec(self.subject_list.viewport().mapToGlobal(pos))
        if chosen == delete_action:
            self.delete_subject(slug, confirm=True)

    def delete_subject(self, slug: str, confirm: bool = True) -> bool:
        st = storage.load(slug, root=self.runs_dir)
        label = st.subject if st else slug
        if confirm:
            ans = QMessageBox.question(
                self,
                "Delete Topic",
                f"Delete '{label}' and its saved research data?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return False
        removed = storage.delete(slug, root=self.runs_dir)
        if self.current_slug == slug:
            self.current_slug = None
            self.current_state = None
            self.selected_factor_id = None
        self.refresh_subjects()
        return removed

    def _render_all(self) -> None:
        st = self.current_state
        if not st:
            return
        rep = engine.coverage_report(st)
        self.subject_title.setText(st.subject)
        self.subject_goal.setText(st.goal)

        cov_num, cov_den = (int(x) for x in rep["base_angle_coverage"].split("/"))
        pct = int((cov_num / cov_den) * 100) if cov_den else 0
        self.progress_bar.setValue(pct)
        self.progress_lbl.setText(
            f"Round {rep['round']}  ·  {pct}% explored ({rep['base_angle_coverage']})  ·  "
            f"{rep['questions_answered']}/{rep['questions_total']} answered  ·  "
            f"{rep['factors_discovered']} insights  ·  {rep['open_threads_remaining']} open leads"
        )

        self.tabs.setTabText(0, f"Overview ({rep['factors_discovered']})")
        self.tabs.setTabText(1, f"Questions ({rep['questions_pending']} pending)")

        cur_strat = self.q_strat_combo.currentText()
        strats = sorted({q.strategy for q in st.questions.values()})
        self.q_strat_combo.blockSignals(True)
        self.q_strat_combo.clear()
        self.q_strat_combo.addItem("all strategies")
        self.q_strat_combo.addItems(strats)
        idx = self.q_strat_combo.findText(cur_strat)
        self.q_strat_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.q_strat_combo.blockSignals(False)

        self._render_overview()
        self._render_questions()
        self._render_coverage_and_graph()

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _render_overview(self) -> None:
        self._clear_layout(self.ov_layout)
        st = self.current_state
        if not st:
            return

        if st.synthesis or st.contradictions:
            card = QFrame()
            card.setObjectName("summaryCard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(14, 12, 14, 12)
            head = QLabel("WORKING SUMMARY")
            head.setStyleSheet("color: #60a5fa; font-size: 11px; font-weight: 700;")
            lay.addWidget(head)
            if st.synthesis:
                syn = QLabel(st.synthesis)
                syn.setWordWrap(True)
                syn.setStyleSheet("font-size: 14px;")
                lay.addWidget(syn)
            if st.contradictions:
                clbl = QLabel("Open Tensions & Gaps:\n• " + "\n• ".join(st.contradictions))
                clbl.setWordWrap(True)
                clbl.setStyleSheet("color: #fbbf24; margin-top: 6px;")
                lay.addWidget(clbl)
            self.ov_layout.addWidget(card)

        factors = sorted(st.factors.values(), key=lambda f: f.importance, reverse=True)
        if not factors:
            empty = QLabel("No insights yet. Click 'Explore Next' to generate or answer questions.")
            empty.setStyleSheet("color: #8b9bb4; padding: 14px;")
            self.ov_layout.addWidget(empty)
            return

        for f in factors:
            card = ClickableFactorCard(
                f,
                st,
                expanded=(f.id in self.expanded_factor_ids),
                highlighted=(self.selected_factor_id == f.id),
            )
            card.toggled.connect(self._on_factor_card_toggled)
            self.ov_layout.addWidget(card)

    def _on_factor_card_toggled(self, factor_id: str, is_expanded: bool) -> None:
        if is_expanded:
            self.expanded_factor_ids.add(factor_id)
        else:
            self.expanded_factor_ids.discard(factor_id)

    def _render_questions(self) -> None:
        self._clear_layout(self.q_list_layout)
        self._question_cards.clear()
        st = self.current_state
        if not st:
            return
        status_f = self.q_status_combo.currentText()
        strat_f = self.q_strat_combo.currentText()
        needle = self.q_search.text().strip().lower()

        shown = 0
        for q in reversed(list(st.questions.values())):
            if status_f != "all" and q.status != status_f:
                continue
            if strat_f != "all strategies" and q.strategy != strat_f:
                continue
            if needle and needle not in q.text.lower():
                continue
            card = self._build_question_card(q, st)
            self._question_cards[q.id] = card
            self.q_list_layout.addWidget(card)
            shown += 1

        if shown == 0:
            lbl = QLabel("No matching questions. Click 'Explore Next' to generate new questions.")
            lbl.setStyleSheet("color: #8b9bb4; padding: 12px;")
            self.q_list_layout.addWidget(lbl)

    def _build_question_card(self, q: Question, st: SubjectState) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        is_active = self.answering_qid == q.id
        if is_active:
            card.setStyleSheet("QFrame#card { border: 1px solid #60a5fa; background-color: #131e33; }")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        top_row = QHBoxLayout()
        if is_active:
            status_col = "#60a5fa"
            status_txt = "Answering…"
        elif q.status == "answered":
            status_col = "#34d399"
            status_txt = "Answered"
        else:
            status_col = "#fbbf24"
            status_txt = "To Answer"
        meta = QLabel(f"<span style='color:{status_col};'>{status_txt}</span>  ·  {_human_label(q.strategy)} · {_human_label(q.angle)}")
        meta.setStyleSheet("font-size: 12px; color: #8b9bb4;")
        top_row.addWidget(meta, 1)

        if q.status != "answered" and not is_active:
            ans_btn = QPushButton("Answer…")
            ans_btn.setObjectName("primaryBtn")
            ans_btn.clicked.connect(lambda _=False, qq=q: self.open_answer_dialog(qq))
            top_row.addWidget(ans_btn)
        lay.addLayout(top_row)

        q_lbl = QLabel(q.text)
        q_lbl.setWordWrap(True)
        q_lbl.setStyleSheet("font-size: 14px; font-weight: 600;")
        lay.addWidget(q_lbl)

        if q.answer:
            ans_lbl = QLabel(q.answer)
            ans_lbl.setWordWrap(True)
            ans_lbl.setStyleSheet(
                "background-color: #0b0f17; border-left: 3px solid #34d399; padding: 8px; border-radius: 4px;"
            )
            lay.addWidget(ans_lbl)

        if q.factors_found:
            names = [st.factors[fid].name for fid in q.factors_found if fid in st.factors]
            if names:
                f_lbl = QLabel("Insights: " + ", ".join(names))
                f_lbl.setWordWrap(True)
                f_lbl.setStyleSheet("color: #8b9bb4; font-size: 12px;")
                lay.addWidget(f_lbl)
        return card

    def _on_graph_factor_selected(self, factor_id: str) -> None:
        self.selected_factor_id = factor_id or None
        self._update_graph_detail()
        self._render_overview()

    def _update_graph_detail(self) -> None:
        st = self.current_state
        if not st or not self.selected_factor_id or self.selected_factor_id not in st.factors:
            self.graph_detail_lbl.setText("Click any node above to view its full explanation and connections.")
            return
        f = st.factors[self.selected_factor_id]
        conf_txt, _ = _confidence_label(f.confidence)
        rels = [st.factors[rid].name for rid in f.related_factor_ids if rid in st.factors]
        rel_txt = f"  ·  Connected: {', '.join(rels)}" if rels else ""
        self.graph_detail_lbl.setText(
            f"<b>{f.name}</b> [{_human_label(f.kind)} · Confidence: {conf_txt}]{rel_txt}<br>{f.description}"
        )

    def _render_coverage_and_graph(self) -> None:
        st = self.current_state
        if not st:
            return
        self.factor_graph.set_factors(list(st.factors.values()), self.selected_factor_id)
        self._update_graph_detail()
        self._clear_layout(self.m_grid)

        pending_angles = {f"{q.strategy}:{q.angle}" for q in st.questions.values() if q.status == "pending"}
        cols = 2
        for idx, (strat, angles) in enumerate(strategies.ALL_STRATEGIES.items()):
            box = QFrame()
            box.setObjectName("card")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 8, 10, 8)
            explored_count = sum(1 for a in angles if f"{strat}:{a}" in st.covered_angles)
            h = QLabel(f"{_human_label(strat)} ({explored_count}/{len(angles)})")
            h.setStyleSheet("color: #60a5fa; font-weight: 700; font-size: 12px;")
            lay.addWidget(h)
            parts = []
            for angle in angles:
                key = f"{strat}:{angle}"
                label = _human_label(angle)
                if key in st.covered_angles:
                    parts.append(f"<span style='color:#34d399;'>● {label}</span>")
                elif key in pending_angles:
                    parts.append(f"<span style='color:#fbbf24;'>◐ {label}</span>")
                else:
                    parts.append(f"<span style='color:#8b9bb4;'>○ {label}</span>")
            body = QLabel(" &nbsp; ".join(parts))
            body.setWordWrap(True)
            lay.addWidget(body)
            self.m_grid.addWidget(box, idx // cols, idx % cols)

    def open_new_subject_dialog(self) -> None:
        dlg = NewTopicDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            subject = dlg.subject_edit.text().strip()
            if not subject:
                return
            goal = dlg.goal_edit.text().strip() or "understand this subject comprehensively"
            self.create_subject(subject, goal)

    def open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._update_llm_badge()

    def open_answer_dialog(self, question: Question) -> None:
        dlg = AnswerDialog(question, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.save_manual_answer(
                question.id,
                dlg.answer_edit.toPlainText(),
                dlg.factor_edit.text(),
                dlg.kind_combo.currentText(),
            )

    def create_subject(self, subject: str, goal: str) -> str:
        state = storage.load_or_create(subject, goal, root=self.runs_dir)
        storage.save(state, root=self.runs_dir)
        slug = storage.slugify(state.subject)
        self.refresh_subjects(select_slug=slug)
        return slug

    def save_manual_answer(self, qid: str, text: str, factor_name: str = "", factor_kind: str = "unknown") -> None:
        st = self.current_state
        text = text.strip()
        if not st or qid not in st.questions or not text:
            return
        q = st.questions[qid]
        q.answer = text
        q.status = "answered"
        q.answered_at = time.time()
        st.covered_angles.add(f"{q.strategy}:{q.angle}")
        fn = factor_name.strip()
        if fn:
            f = engine.merge_factor(st, fn, factor_kind, text, 0.6, 0.6, q.id)
            if f.id not in q.factors_found:
                q.factors_found.append(f.id)
        storage.save(st, root=self.runs_dir)
        self.refresh_subjects(select_slug=self.current_slug)

    def run_round_clicked(self) -> None:
        st = self.current_state
        if not st or self._worker is not None:
            return
        batch = self.batch_spin.value()

        if not llm.available():
            # Manual mode: generate batch immediately and jump to pending questions
            selected = engine.generate_round(st, batch_size=batch)
            st.round += 1
            storage.save(st, root=self.runs_dir)
            self.refresh_subjects(select_slug=self.current_slug)
            if selected:
                self.q_status_combo.setCurrentText("pending")
                self.tabs.setCurrentIndex(1)
            return

        pending = [q for q in st.questions.values() if q.status == "pending"][:batch]
        remaining = max(0, batch - len(pending))
        newly_selected = engine.generate_round(st, batch_size=remaining) if remaining > 0 else []
        to_answer = pending + newly_selected
        if not to_answer:
            return

        storage.save(st, root=self.runs_dir)
        self.q_status_combo.setCurrentText("all")
        self.tabs.setCurrentIndex(1)
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Answering…")
        self._render_all()

        self._worker = RoundWorker(st, to_answer, self.runs_dir)
        self._worker.question_started.connect(self._on_question_started)
        self._worker.question_answered.connect(self._on_question_answered)
        self._worker.question_failed.connect(self._on_question_failed)
        self._worker.finished_round.connect(self._on_round_done)
        self._worker.failed_round.connect(self._on_round_failed)
        self._worker.start()

    def _on_question_started(self, qid: str) -> None:
        self.answering_qid = qid
        self._render_questions()
        card = self._question_cards.get(qid)
        if card is not None:
            self.q_scroll.ensureWidgetVisible(card)

    def _on_question_answered(self, qid: str, answer: str, factors: list, updates: list) -> None:
        st = self.current_state
        if not st or qid not in st.questions:
            return
        q = st.questions[qid]
        q.answer = answer
        q.status = "answered"
        q.answered_at = time.time()
        st.covered_angles.add(f"{q.strategy}:{q.angle}")
        for fd in factors:
            factor = engine.merge_factor(
                st,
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
        engine._link_cooccurring_factors(st, q.factors_found)
        engine._apply_factor_updates(st, updates)
        storage.save(st, root=self.runs_dir)
        self.answering_qid = None
        self._render_all()

    def _on_question_failed(self, qid: str, err: str) -> None:
        st = self.current_state
        if st and qid in st.questions:
            st.questions[qid].status = "pending"
            st.log.append(f"round {st.round}: LLM error on {qid}: {err}")
        self.answering_qid = None
        self._render_questions()

    def _on_round_done(self, result: dict) -> None:
        st = self.current_state
        self._worker = None
        self.answering_qid = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Explore Next")
        if st:
            st.round += 1
            storage.save(st, root=self.runs_dir)
        self.refresh_subjects(select_slug=self.current_slug)
        if result.get("answered", 0) == 0 and result.get("selected", 0) > 0:
            self.q_status_combo.setCurrentText("pending")
            self.tabs.setCurrentIndex(1)

    def _on_round_failed(self, err: str) -> None:
        self._worker = None
        self.answering_qid = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Explore Next")
        QMessageBox.warning(self, "Exploration Error", err)


def launch(runs_dir: str = "runs") -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = QuestWindow(runs_dir=runs_dir)
    win.show()
    return app.exec()
