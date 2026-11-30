"""Receiver App: listen on the LAN, save incoming files automatically."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from datetime import datetime

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget)

from ..discovery import Discovery
from ..netutil import describe_link
from ..protocol import TransferError
from ..storage import HistoryStore, Settings
from ..transfer import ReceiverServer, TransferResult
from ..utils import format_bytes, format_duration, format_speed
from . import styles
from .widgets import Card, TransferPanel


class _Decision:
    def __init__(self):
        self.event = threading.Event()
        self.accepted = False


class ReceiverBridge(QObject):
    """Moves callbacks from the receiver thread into the Qt GUI thread."""
    event = Signal(str)
    progress = Signal(object)
    complete = Signal(object)
    text = Signal(str, str)
    incoming = Signal(object, object)

    def ask(self, info: dict) -> bool:
        decision = _Decision()
        self.incoming.emit(info, decision)
        decision.event.wait(90)
        return decision.accepted


class ReceiverPage(QWidget):
    transfer_recorded = Signal()
    listening_changed = Signal(bool)

    def __init__(self, settings: Settings, history: HistoryStore, discovery: Discovery,
                 parent=None):
        super().__init__(parent)
        self.settings, self.history, self.discovery = settings, history, discovery
        self.bridge = ReceiverBridge()
        self.server = ReceiverServer(
            lambda: self.settings["save_dir"],
            auto_accept=bool(settings["auto_accept"]),
            overwrite=bool(settings["overwrite"]),
            auto_extract=bool(settings["auto_extract"]),
            on_event=self.bridge.event.emit,
            on_progress=self.bridge.progress.emit,
            on_incoming=self.bridge.ask,
            on_complete=self.bridge.complete.emit,
            on_text=self.bridge.text.emit)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        # ================= left: status + settings ===========================
        left = QVBoxLayout()
        left.setSpacing(14)
        c1 = Card("Receiver status", "\u2713", styles.GREEN)
        self.state = QLabel()
        self.state.setStyleSheet("font-size:13pt; font-weight:800;")
        c1.body.addWidget(self.state)
        self.ips = QLabel()
        self.ips.setObjectName("Muted")
        self.ips.setWordWrap(True)
        c1.body.addWidget(self.ips)
        self.btn_toggle = QPushButton()
        self.btn_toggle.setObjectName("PrimaryGreen")
        c1.body.addWidget(self.btn_toggle)
        left.addWidget(c1)

        c2 = Card("Save received files to", None)
        row = QHBoxLayout()
        self.folder = QLineEdit(str(settings["save_dir"]))
        self.folder.setReadOnly(True)
        self.btn_browse = QPushButton("Browse ...")
        self.btn_open = QPushButton("Open")
        row.addWidget(self.folder, 1)
        row.addWidget(self.btn_browse)
        row.addWidget(self.btn_open)
        c2.body.addLayout(row)
        self.chk_auto = QCheckBox("Receive && save automatically (no confirmation)")
        self.chk_auto.setChecked(bool(settings["auto_accept"]))
        self.chk_over = QCheckBox("Overwrite files with the same name (otherwise keep both)")
        self.chk_over.setChecked(bool(settings["overwrite"]))
        self.chk_zip = QCheckBox("Auto-extract received ZIP bundles")
        self.chk_zip.setChecked(bool(settings["auto_extract"]))
        self.chk_launch = QCheckBox("Start receiver when LANShare opens")
        self.chk_launch.setChecked(bool(settings["start_receiver_on_launch"]))
        for c in (self.chk_auto, self.chk_over, self.chk_zip, self.chk_launch):
            c2.body.addWidget(c)
        left.addWidget(c2)

        c3 = Card("Received text / data", None)
        self.text_box = QPlainTextEdit()
        self.text_box.setReadOnly(True)
        self.text_box.setPlaceholderText("Text sent from the other PC appears here")
        self.text_box.setMaximumHeight(110)
        self.btn_copy = QPushButton("Copy text")
        c3.body.addWidget(self.text_box)
        c3.body.addWidget(self.btn_copy)
        left.addWidget(c3)
        left.addStretch(1)
        root.addLayout(left, 5)

        # ================= right: live transfer ==============================
        right = QVBoxLayout()
        right.setSpacing(14)
        c4 = Card("Incoming transfer", None, styles.GREEN)
        self.panel = TransferPanel(receive=True)
        self.btn_cancel = QPushButton("Cancel current transfer")
        self.btn_cancel.setObjectName("Danger")
        self.btn_cancel.setEnabled(False)
        c4.body.addWidget(self.panel)
        c4.body.addWidget(self.btn_cancel)
        right.addWidget(c4)
        c5 = Card("Activity log", None)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        c5.body.addWidget(self.log)
        right.addWidget(c5, 1)
        root.addLayout(right, 6)

        # ---- wiring --------------------------------------------------------
        self.btn_toggle.clicked.connect(self.toggle)
        self.btn_browse.clicked.connect(self._browse)
        self.btn_open.clicked.connect(self.open_folder)
        self.btn_copy.clicked.connect(self._copy_text)
        self.btn_cancel.clicked.connect(self._cancel)
        self.chk_auto.toggled.connect(self._options_changed)
        self.chk_over.toggled.connect(self._options_changed)
        self.chk_zip.toggled.connect(self._options_changed)
        self.chk_launch.toggled.connect(self._options_changed)
        self.bridge.event.connect(self._log)
        self.bridge.progress.connect(self._progress)
        self.bridge.complete.connect(self._complete)
        self.bridge.text.connect(self._text)
        self.bridge.incoming.connect(self._incoming)

        self._ip_timer = QTimer(self)
        self._ip_timer.timeout.connect(self._refresh_state)
        self._ip_timer.start(4000)
        self._refresh_state()

    # --------------------------------------------------------------- state
    def _log(self, text: str) -> None:
        self.log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")

    def _refresh_state(self) -> None:
        if self.server.running:
            self.state.setText(f"\u25CF Listening on port {self.server.port}")
            self.state.setStyleSheet(f"font-size:13pt; font-weight:800; color:{styles.GREEN};")
            self.btn_toggle.setText("\u23F9  Stop Receiving")
        else:
            self.state.setText("\u25CF Receiver stopped")
            self.state.setStyleSheet(f"font-size:13pt; font-weight:800; color:{styles.RED};")
            self.btn_toggle.setText("\u25B6  Start Receiving")
        self.ips.setText(f"Visible to other PCs as \u201C{self.settings['device_name']}\u201D.   "
                         f"{describe_link()}")

    def toggle(self) -> None:
        if self.server.running:
            self.discovery.stop_announcing()
            self.server.stop()
            self.listening_changed.emit(False)
        else:
            try:
                self.server.start()
            except TransferError as exc:
                QMessageBox.warning(self, "Cannot start receiver", str(exc))
                return
            self.discovery.start_announcing()
            self.listening_changed.emit(True)
        self._refresh_state()

    def _options_changed(self) -> None:
        self.server.auto_accept = self.chk_auto.isChecked()
        self.server.overwrite = self.chk_over.isChecked()
        self.server.auto_extract = self.chk_zip.isChecked()
        self.settings["auto_accept"] = self.server.auto_accept
        self.settings["overwrite"] = self.server.overwrite
        self.settings["auto_extract"] = self.server.auto_extract
        self.settings["start_receiver_on_launch"] = self.chk_launch.isChecked()

    # -------------------------------------------------------------- folder
    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose where to save received files",
                                                self.folder.text())
        if path:
            self.folder.setText(path)
            self.settings["save_dir"] = path

    def open_folder(self) -> None:
        path = self.folder.text()
        os.makedirs(path, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)                      # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except OSError as exc:
            QMessageBox.information(self, "LANShare", f"Could not open the folder: {exc}")

    # ------------------------------------------------------------ callbacks
    def _progress(self, p) -> None:
        self.btn_cancel.setEnabled(p.phase not in ("done",))
        self.panel.set_progress(p)

    def _complete(self, res: TransferResult) -> None:
        self.btn_cancel.setEnabled(False)
        self.history.add(res)
        self.transfer_recorded.emit()
        if res.ok:
            self.panel.finish(f"Received {format_bytes(res.bytes)} in "
                              f"{format_duration(res.duration)} - {format_speed(res.avg_speed)}",
                              True)
        else:
            self.panel.finish(res.message or "Transfer failed", False)

    def _text(self, text: str, path: str) -> None:
        self.text_box.setPlainText(text)
        self._log(f"Text message received ({len(text)} characters) - also saved to {path}")

    def _copy_text(self) -> None:
        QGuiApplication.clipboard().setText(self.text_box.toPlainText())

    def _incoming(self, info: dict, decision: _Decision) -> None:
        answer = QMessageBox.question(
            self, "Incoming transfer",
            f"{info['sender']} ({info['ip']}) wants to send:\n\n"
            f"{info['summary']}\n{info['files']} file(s), {format_bytes(info['total_bytes'])}\n\n"
            "Accept and save?")
        decision.accepted = answer == QMessageBox.Yes
        decision.event.set()

    def _cancel(self) -> None:
        self.server.cancel_current()

    def shutdown(self) -> None:
        self._ip_timer.stop()
        self.discovery.stop_announcing()
        if self.server.running:
            self.server.stop()
