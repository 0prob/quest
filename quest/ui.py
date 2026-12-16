"""True native desktop UI for quest built with PyQt6."""
from __future__ import annotations

import math
import sys
import time
from typing import Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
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
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import engine, llm, storage, strategies
from .models import VALID_FACTOR_KINDS, Factor, Question, SubjectState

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
QFrame#card, QFrame#kpiCard {
    background-color: #111827;
    border: 1px solid #243047;
    border-radius: 8px;
}
QFrame#synthesisCard {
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
    padding: 8px 10px;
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
    padding: 5px 8px;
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
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 4px;
    color: #8b9bb4;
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
    background-color: #0b0f17;
    border: 1px solid #243047;
    border-radius: 4px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}
"""


def _provider_label() -> tuple[bool, str]:
    try:
        provider = llm.get_provider()
        avail = provider.available()
        name = type(provider).__name__.replace("Provider", "").lower()
    except llm.LLMUnavailable:
        avail = False
        name = "unavailable"
    return avail, (f"Auto-answer: {name}" if avail else "Offline / Manual mode")


class RoundWorker(QThread):
    finished_round = pyqtSignal(dict)
    failed_round = pyqtSignal(str)

    def __init__(self, state: SubjectState, batch_size: int, runs_dir: str):
        super().__init__()
        self.state = state
        self.batch_size = batch_size
        self.runs_dir = runs_dir

    def run(self) -> None:
        orig_save = storage.save
        if self.runs_dir != "runs":
            storage.save = lambda s, root=self.runs_dir: orig_save(s, root=self.runs_dir)
        try:
            result = engine.run_round(self.state, batch_size=self.batch_size)
            self.finished_round.emit(result)
        except Exception as exc:  # pragma: no cover - defensive guard
            self.failed_round.emit(str(exc))
        finally:
            storage.save = orig_save


class NewSubjectDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("New Research Subject")
        self.setMinimumWidth(400)
        layout = QFormLayout(self)

        self.subject_edit = QLineEdit()
        self.subject_edit.setPlaceholderText("e.g. Bronze Age Collapse")
        self.goal_edit = QLineEdit()
        self.goal_edit.setPlaceholderText("Optional research goal")

        layout.addRow("Subject:", self.subject_edit)
        layout.addRow("Goal:", self.goal_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


class FactorGraphWidget(QWidget):
    factor_selected = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self._factors: list[Factor] = []
        self._positions: dict[str, tuple[float, float, float]] = {}
        self._selected_id: Optional[str] = None

    def set_factors(self, factors: list[Factor], selected_id: Optional[str] = None) -> None:
        self._factors = sorted(factors, key=lambda f: f.importance, reverse=True)[:18]
        self._selected_id = selected_id
        self.update()

    def _compute_positions(self) -> dict[str, tuple[float, float, float]]:
        pos: dict[str, tuple[float, float, float]] = {}
        n = len(self._factors)
        if n == 0:
            return pos
        w = max(200, self.width())
        h = max(180, self.height())
        cx, cy = w / 2.0, h / 2.0
        rx = max(60.0, w * 0.37)
        ry = max(50.0, h * 0.33)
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
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No factors discovered yet.")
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
                color.setAlpha(170 if active else 70)
                painter.setPen(QPen(color, 1.5))
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        for f in self._factors:
            x, y, r = self._positions[f.id]
            is_sel = self._selected_id == f.id
            fill = QColor("#fbbf24") if is_sel else QColor("#3b82f6")
            painter.setBrush(fill)
            painter.setPen(QPen(QColor("#0b0f17"), 2))
            painter.drawEllipse(int(x - r), int(y - r), int(2 * r), int(2 * r))
            painter.setPen(QColor("#cfd9e8"))
            label = f.name[:22] + ("…" if len(f.name) > 22 else "")
            painter.drawText(int(x - 75), int(y + r + 4), 150, 18, Qt.AlignmentFlag.AlignHCenter, label)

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


class QuestWindow(QMainWindow):
    def __init__(self, runs_dir: str = "runs"):
        super().__init__()
        self.runs_dir = runs_dir
        self.current_slug: Optional[str] = None
        self.current_state: Optional[SubjectState] = None
        self.selected_factor_id: Optional[str] = None
        self._worker: Optional[RoundWorker] = None

        self.setWindowTitle("quest — Research Question Engine")
        self.resize(1240, 820)
        self.setStyleSheet(STYLESHEET)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # ---- Left Sidebar ----
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(280)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(12, 14, 12, 14)
        sb_layout.setSpacing(10)

        title = QLabel("quest")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        subtitle = QLabel("native research engine")
        subtitle.setStyleSheet("color: #8b9bb4; font-size: 11px;")
        sb_layout.addWidget(title)
        sb_layout.addWidget(subtitle)

        self.new_btn = QPushButton("+ New Subject")
        self.new_btn.setObjectName("primaryBtn")
        self.new_btn.clicked.connect(self.open_new_subject_dialog)
        sb_layout.addWidget(self.new_btn)

        self.subject_list = QListWidget()
        self.subject_list.itemSelectionChanged.connect(self._on_subject_selected)
        sb_layout.addWidget(self.subject_list, 1)

        self.llm_status_lbl = QLabel()
        self.llm_status_lbl.setStyleSheet(
            "background-color: #161f31; border: 1px solid #243047; border-radius: 6px; padding: 7px 9px; font-size: 12px;"
        )
        sb_layout.addWidget(self.llm_status_lbl)

        splitter.addWidget(sidebar)

        # ---- Right Main Area ----
        main = QWidget()
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(20, 18, 20, 18)
        main_layout.setSpacing(14)

        # Header + Run controls
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        self.subject_title = QLabel("Select or create a subject")
        self.subject_title.setStyleSheet("font-size: 20px; font-weight: 700;")
        self.subject_goal = QLabel("")
        self.subject_goal.setStyleSheet("color: #8b9bb4;")
        self.subject_goal.setWordWrap(True)
        title_col.addWidget(self.subject_title)
        title_col.addWidget(self.subject_goal)
        header_row.addLayout(title_col, 1)

        self.round_badge = QLabel("round 0")
        self.round_badge.setStyleSheet(
            "background-color: #161f31; border: 1px solid #243047; border-radius: 6px; padding: 4px 10px; color: #8b9bb4;"
        )
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 50)
        self.batch_spin.setValue(8)
        self.batch_spin.setToolTip("Questions per round")
        self.run_btn = QPushButton("Run Round")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.clicked.connect(self.run_round_clicked)

        header_row.addWidget(self.round_badge)
        header_row.addWidget(QLabel("Batch:"))
        header_row.addWidget(self.batch_spin)
        header_row.addWidget(self.run_btn)
        main_layout.addLayout(header_row)

        # KPI Row
        kpi_row = QHBoxLayout()
        self.kpi_cov_val, self.kpi_cov_bar = self._make_kpi(kpi_row, "Base Angle Coverage", "0/52", with_bar=True)
        self.kpi_q_val, _ = self._make_kpi(kpi_row, "Questions (Ans / Total)", "0 / 0")
        self.kpi_f_val, _ = self._make_kpi(kpi_row, "Factors (Avg Conf)", "0 (0.0)")
        self.kpi_t_val, _ = self._make_kpi(kpi_row, "Open Threads", "0")
        main_layout.addLayout(kpi_row)

        # Synthesis banner
        self.synthesis_frame = QFrame()
        self.synthesis_frame.setObjectName("synthesisCard")
        syn_layout = QVBoxLayout(self.synthesis_frame)
        syn_layout.setContentsMargins(12, 10, 12, 10)
        syn_head = QLabel("WORKING SYNTHESIS")
        syn_head.setStyleSheet("color: #60a5fa; font-size: 11px; font-weight: 700;")
        self.synthesis_lbl = QLabel()
        self.synthesis_lbl.setWordWrap(True)
        self.contradictions_lbl = QLabel()
        self.contradictions_lbl.setWordWrap(True)
        self.contradictions_lbl.setStyleSheet("color: #fbbf24; margin-top: 4px;")
        syn_layout.addWidget(syn_head)
        syn_layout.addWidget(self.synthesis_lbl)
        syn_layout.addWidget(self.contradictions_lbl)
        self.synthesis_frame.hide()
        main_layout.addWidget(self.synthesis_frame)

        # Tabs
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        # Tab 1: Questions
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

        # Tab 2: Factors & Graph
        f_tab = QWidget()
        f_tab_layout = QVBoxLayout(f_tab)
        f_tab_layout.setContentsMargins(10, 10, 10, 10)
        self.factor_graph = FactorGraphWidget()
        self.factor_graph.factor_selected.connect(self._on_graph_factor_selected)
        f_tab_layout.addWidget(self.factor_graph)

        self.f_scroll = QScrollArea()
        self.f_scroll.setWidgetResizable(True)
        self.f_container = QWidget()
        self.f_list_layout = QVBoxLayout(self.f_container)
        self.f_list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.f_scroll.setWidget(self.f_container)
        f_tab_layout.addWidget(self.f_scroll, 1)
        self.tabs.addTab(f_tab, "Factors & Graph")

        # Tab 3: Angle Matrix
        m_tab = QWidget()
        m_tab_layout = QVBoxLayout(m_tab)
        m_tab_layout.setContentsMargins(10, 10, 10, 10)
        self.m_scroll = QScrollArea()
        self.m_scroll.setWidgetResizable(True)
        self.m_container = QWidget()
        self.m_grid = QGridLayout(self.m_container)
        self.m_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.m_scroll.setWidget(self.m_container)
        m_tab_layout.addWidget(self.m_scroll, 1)
        self.tabs.addTab(m_tab, "Angle Matrix")

        splitter.addWidget(main)
        splitter.setStretchFactor(1, 1)

        self.refresh_subjects()

    def _make_kpi(self, parent_layout: QHBoxLayout, label: str, initial: str, with_bar: bool = False):
        card = QFrame()
        card.setObjectName("kpiCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel(label.upper())
        lbl.setStyleSheet("color: #8b9bb4; font-size: 11px;")
        val = QLabel(initial)
        val.setStyleSheet("font-size: 18px; font-weight: 700;")
        lay.addWidget(lbl)
        lay.addWidget(val)
        bar = None
        if with_bar:
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            lay.addWidget(bar)
        parent_layout.addWidget(card)
        return val, bar

    def _update_llm_badge(self) -> None:
        avail, text = _provider_label()
        dot_color = "#34d399" if avail else "#fbbf24"
        self.llm_status_lbl.setText(f"<span style='color:{dot_color};'>●</span> {text}")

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
            item = QListWidgetItem(
                f"{st.subject}\nr{rep['round']} · cov {rep['base_angle_coverage']} · {rep['factors_discovered']} factors"
            )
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
            return
        self.current_state = storage.load(self.current_slug, root=self.runs_dir)
        self.run_btn.setEnabled(self.current_state is not None)
        if not self.current_state:
            return
        self._render_all()

    def _render_all(self) -> None:
        st = self.current_state
        if not st:
            return
        rep = engine.coverage_report(st)
        self.subject_title.setText(st.subject)
        self.subject_goal.setText(st.goal)
        self.round_badge.setText(f"round {rep['round']}")

        cov_num, cov_den = (int(x) for x in rep["base_angle_coverage"].split("/"))
        pct = int((cov_num / cov_den) * 100) if cov_den else 0
        self.kpi_cov_val.setText(rep["base_angle_coverage"])
        if self.kpi_cov_bar:
            self.kpi_cov_bar.setValue(pct)
        self.kpi_q_val.setText(f"{rep['questions_answered']} / {rep['questions_total']} ({rep['questions_pending']} pending)")
        self.kpi_f_val.setText(f"{rep['factors_discovered']} (conf {rep['avg_factor_confidence']})")
        self.kpi_t_val.setText(str(rep["open_threads_remaining"]))

        if st.synthesis or st.contradictions:
            self.synthesis_lbl.setText(st.synthesis or "No synthesis yet.")
            if st.contradictions:
                self.contradictions_lbl.setText("Contradictions / Gaps:\n• " + "\n• ".join(st.contradictions))
                self.contradictions_lbl.show()
            else:
                self.contradictions_lbl.hide()
            self.synthesis_frame.show()
        else:
            self.synthesis_frame.hide()

        self.tabs.setTabText(0, f"Questions ({rep['questions_total']})")
        self.tabs.setTabText(1, f"Factors & Graph ({rep['factors_discovered']})")

        # Populate strategy filter without resetting selection
        cur_strat = self.q_strat_combo.currentText()
        strats = sorted({q.strategy for q in st.questions.values()})
        self.q_strat_combo.blockSignals(True)
        self.q_strat_combo.clear()
        self.q_strat_combo.addItem("all strategies")
        self.q_strat_combo.addItems(strats)
        idx = self.q_strat_combo.findText(cur_strat)
        self.q_strat_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.q_strat_combo.blockSignals(False)

        self._render_questions()
        self._render_factors()
        self._render_matrix()

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _render_questions(self) -> None:
        self._clear_layout(self.q_list_layout)
        st = self.current_state
        if not st:
            return
        status_f = self.q_status_combo.currentText()
        strat_f = self.q_strat_combo.currentText()
        needle = self.q_search.text().strip().lower()

        questions = list(reversed(list(st.questions.values())))
        shown = 0
        for q in questions:
            if status_f != "all" and q.status != status_f:
                continue
            if strat_f != "all strategies" and q.strategy != strat_f:
                continue
            if needle and needle not in q.text.lower():
                continue
            self.q_list_layout.addWidget(self._build_question_card(q, st))
            shown += 1

        if shown == 0:
            lbl = QLabel("No matching questions. Click 'Run Round' to generate candidates.")
            lbl.setStyleSheet("color: #8b9bb4; padding: 12px;")
            self.q_list_layout.addWidget(lbl)

    def _build_question_card(self, q: Question, st: SubjectState) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        meta = QLabel(
            f"[{q.status}]  {q.strategy}/{q.angle}  ·  score {q.score:.2f}  ·  {q.id}"
        )
        color = "#34d399" if q.status == "answered" else "#fbbf24"
        meta.setStyleSheet(f"color: {color}; font-size: 11px;")
        lay.addWidget(meta)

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
        else:
            ans_edit = QPlainTextEdit()
            ans_edit.setPlaceholderText("Write an answer to feed factors back into the engine...")
            ans_edit.setFixedHeight(64)
            lay.addWidget(ans_edit)

            row = QHBoxLayout()
            factor_edit = QLineEdit()
            factor_edit.setPlaceholderText("Optional factor name")
            kind_combo = QComboBox()
            kind_combo.addItems(list(VALID_FACTOR_KINDS))
            save_btn = QPushButton("Save Answer")
            save_btn.setObjectName("primaryBtn")
            save_btn.clicked.connect(
                lambda _=False, qid=q.id, ae=ans_edit, fe=factor_edit, kc=kind_combo: self.save_manual_answer(
                    qid, ae.toPlainText(), fe.text(), kc.currentText()
                )
            )
            row.addWidget(factor_edit, 1)
            row.addWidget(kind_combo)
            row.addWidget(save_btn)
            lay.addLayout(row)

        if q.factors_found:
            names = [st.factors[fid].name for fid in q.factors_found if fid in st.factors]
            if names:
                f_lbl = QLabel("Factors: " + ", ".join(names))
                f_lbl.setWordWrap(True)
                f_lbl.setStyleSheet("color: #8b9bb4; font-size: 12px;")
                lay.addWidget(f_lbl)
        return card

    def _on_graph_factor_selected(self, factor_id: str) -> None:
        self.selected_factor_id = factor_id or None
        self._render_factors()

    def _render_factors(self) -> None:
        self._clear_layout(self.f_list_layout)
        st = self.current_state
        if not st:
            return
        factors = sorted(st.factors.values(), key=lambda f: f.importance, reverse=True)
        self.factor_graph.set_factors(factors, self.selected_factor_id)

        if not factors:
            lbl = QLabel("No factors discovered yet.")
            lbl.setStyleSheet("color: #8b9bb4; padding: 12px;")
            self.f_list_layout.addWidget(lbl)
            return

        for f in factors:
            card = QFrame()
            card.setObjectName("card")
            if self.selected_factor_id == f.id:
                card.setStyleSheet("QFrame#card { border: 1px solid #fbbf24; }")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(12, 10, 12, 10)
            head = QLabel(f"{f.name}   [{f.kind}]   imp {f.importance:.2f} · conf {f.confidence:.2f}")
            head.setStyleSheet("font-weight: 600;")
            head.setWordWrap(True)
            desc = QLabel(f.description)
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #cfd9e8;")
            lay.addWidget(head)
            lay.addWidget(desc)
            if f.open_threads:
                ot = QLabel("Open threads: " + " | ".join(f.open_threads))
                ot.setWordWrap(True)
                ot.setStyleSheet("color: #fbbf24; font-size: 12px;")
                lay.addWidget(ot)
            if f.related_factor_ids:
                rel_names = [st.factors[rid].name for rid in f.related_factor_ids if rid in st.factors]
                if rel_names:
                    rel = QLabel("Related: " + ", ".join(rel_names))
                    rel.setWordWrap(True)
                    rel.setStyleSheet("color: #60a5fa; font-size: 12px;")
                    lay.addWidget(rel)
            self.f_list_layout.addWidget(card)

    def _render_matrix(self) -> None:
        self._clear_layout(self.m_grid)
        st = self.current_state
        if not st:
            return
        pending_angles = {
            f"{q.strategy}:{q.angle}" for q in st.questions.values() if q.status == "pending"
        }
        cols = 2
        for idx, (strat, angles) in enumerate(strategies.ALL_STRATEGIES.items()):
            box = QFrame()
            box.setObjectName("card")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 8, 10, 8)
            h = QLabel(strat.upper())
            h.setStyleSheet("color: #60a5fa; font-weight: 700; font-size: 12px;")
            lay.addWidget(h)
            parts = []
            for angle in angles:
                key = f"{strat}:{angle}"
                if key in st.covered_angles:
                    parts.append(f"<span style='color:#34d399;'>● {angle}</span>")
                elif key in pending_angles:
                    parts.append(f"<span style='color:#fbbf24;'>◐ {angle}</span>")
                else:
                    parts.append(f"<span style='color:#8b9bb4;'>○ {angle}</span>")
            body = QLabel(" &nbsp; ".join(parts))
            body.setWordWrap(True)
            lay.addWidget(body)
            self.m_grid.addWidget(box, idx // cols, idx % cols)

    def open_new_subject_dialog(self) -> None:
        dlg = NewSubjectDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            subject = dlg.subject_edit.text().strip()
            if not subject:
                return
            goal = dlg.goal_edit.text().strip() or "understand this subject comprehensively"
            self.create_subject(subject, goal)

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
        if not self.current_state or self._worker is not None:
            return
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Running...")
        self._worker = RoundWorker(self.current_state, self.batch_spin.value(), self.runs_dir)
        self._worker.finished_round.connect(self._on_round_done)
        self._worker.failed_round.connect(self._on_round_failed)
        self._worker.start()

    def _on_round_done(self, _result: dict) -> None:
        self._worker = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Run Round")
        self.refresh_subjects(select_slug=self.current_slug)

    def _on_round_failed(self, err: str) -> None:
        self._worker = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Run Round")
        QMessageBox.warning(self, "Round Error", err)


def launch(runs_dir: str = "runs") -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = QuestWindow(runs_dir=runs_dir)
    win.show()
    return app.exec()
