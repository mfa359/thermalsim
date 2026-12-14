"""Periodic per-window recovery copies, separate from the user's workspace."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QLockFile, QStandardPaths, QTimer
from PySide6.QtWidgets import QMessageBox

from thermalsim.studio.document import Document


def _lock(path):
    lock = QLockFile(str(path) + ".lock")
    lock.setStaleLockTime(0)  # A live Studio window can hold this for hours.
    return lock if lock.tryLock(0) else None


class Recovery:
    def __init__(self, window, directory=None):
        self.window = window
        if directory is None:
            base = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
            directory = Path(base) / "Studio" / "recovery" if base else None
        self.directory = Path(directory) if directory else None
        self.path = self.lock = None
        self.timer = QTimer(window)
        self.timer.setSingleShot(True)
        self.timer.setInterval(30_000)
        self.timer.timeout.connect(self.save)

    def schedule(self):
        # A continuous stream of edits must not postpone the first save.
        if not self.timer.isActive():
            self.timer.start()

    def save(self):
        self.timer.stop()
        if not self.window.isWindowModified():
            return
        try:
            if self.path is None:
                if self.directory is None:
                    raise OSError("No local application data folder")
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / f"recovery-{uuid4().hex}.tstudio"
                self.lock = _lock(path)
                if self.lock is None:
                    raise OSError("Could not lock the recovery file")
                self.path = path
            # Document.save atomically replaces only the recovery copy.
            self.window.current_document().save(self.path)
        except Exception as error:
            self.window.statusBar().showMessage(f"Recovery save failed. Save your work manually. {error}")
            self.schedule()

    def _remove(self, path):
        try:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".partial").unlink(missing_ok=True)
        except OSError as error:
            self.window.statusBar().showMessage(f"Could not remove the recovery copy. {error}")

    def clear(self):
        """Called only after a successful save, document switch or accepted close."""
        self.timer.stop()
        if self.path is not None:
            self._remove(self.path)
            self.lock.unlock()
            self.path = self.lock = None

    def restore(self):
        """Offer abandoned copies newest first. Keep a restored copy until saved or discarded."""
        if not self.directory or self.window.isWindowModified():
            return False
        candidates = []
        for path in self.directory.glob("recovery-*.tstudio"):
            try:
                candidates.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue  # Another window saved and removed its copy.
        buttons = QMessageBox.StandardButton
        for timestamp, path in sorted(candidates, reverse=True):
            lock = _lock(path)
            if lock is None:
                continue
            try:
                if not path.is_file():
                    continue
                when = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
                answer = QMessageBox.question(
                    self.window, "Recover unsaved work",
                    f"Restore the workspace from {when} as an untitled copy?\n\n"
                    "Discard deletes this recovery copy. Cancel keeps it for the next launch.",
                    buttons.Yes | buttons.Discard | buttons.Cancel, buttons.Yes)
                if answer == buttons.Discard:
                    self._remove(path)
                    continue
                if answer != buttons.Yes:
                    return False
                self.window.load_document(Document.load(path))
                self.window.setWindowModified(True)
                self.path, self.lock = path, lock
                self.window.statusBar().showMessage("Recovered unsaved work. Use Save As to keep it.")
                return True
            except Exception as error:
                QMessageBox.warning(self.window, "Recovery failed", f"Kept the copy at {path}.\n{error}")
            finally:
                if self.lock is not lock:
                    lock.unlock()
        return False
