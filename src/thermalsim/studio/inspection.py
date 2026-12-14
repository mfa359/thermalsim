"""Read-only mesh and contact diagnostics for the Studio desktop."""
from __future__ import annotations

from PySide6 import QtCore as C, QtWidgets as W

from thermalsim import interfaces


def _label():
    label = W.QLabel()
    label.setWordWrap(True)
    label.setTextFormat(C.Qt.TextFormat.PlainText)
    label.setObjectName("hint")
    return label


def _table(headers):
    table = W.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.setSortingEnabled(False)
    return table


class Number(W.QTableWidgetItem):
    def __init__(self, value):
        super().__init__(f"{value:.5g}" if isinstance(value, float) else str(value))
        self.value = value
        self.setToolTip(str(value))
        self.setTextAlignment(C.Qt.AlignmentFlag.AlignRight | C.Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        return self.value < other.value


def _export(parent, name, write):
    path, _ = W.QFileDialog.getSaveFileName(parent, "Save report", name, "CSV (*.csv)")
    if path:
        try:
            write(path)
        except OSError as error:
            W.QMessageBox.warning(parent, "Export failed", str(error))


class MeshPanel(W.QWidget):
    """The mesh is disposable. The last solved field belongs to a different view."""
    selected = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.report = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.stats = _label()
        layout.addWidget(self.stats)
        self.table = _table(["Part", "Cells", "Vol. error"])
        self.table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self.details)
        self.table.setColumnWidth(1, 68)
        self.table.setColumnWidth(2, 85)
        layout.addWidget(self.table, 2)
        self.part = _label()
        layout.addWidget(self.part)
        self.notes = W.QPlainTextEdit()
        self.notes.setReadOnly(True)
        layout.addWidget(self.notes, 1)
        actions = W.QHBoxLayout()
        view = W.QPushButton("Full report…")
        view.clicked.connect(self.show_report)
        export = W.QPushButton("Mesh CSV")
        export.clicked.connect(lambda: _export(self, "mesh.csv", self.report.export_csv))
        actions.addWidget(view)
        actions.addWidget(export)
        layout.addLayout(actions)

    def display(self, report, case):
        self.report = report
        self.stats.setText(case + "\n" + "\n".join(report.summary().splitlines()[:5]))
        self.table.setRowCount(0)
        self.part.clear()
        self.table.setRowCount(len(report.objects))
        for i, item in enumerate(report.objects):
            error = f"{item.error_pct:+.2f}%" if item.error_pct is not None else "—"
            for j, entry in enumerate([W.QTableWidgetItem(item.name), Number(item.cells), W.QTableWidgetItem(error)]):
                entry.setToolTip(item.name + (" · " + item.note if item.note else ""))
                self.table.setItem(i, j, entry)
        self.notes.setPlainText("\n\n".join(report.warnings) or "No mesh warnings. Compare results on finer grids to assess accuracy.")

    def details(self):
        i = self.table.currentRow()
        if self.report is None or not 0 <= i < len(self.report.objects):
            return
        row = self.report.objects[i]
        self.part.setText(f"{row.name}   ·   {row.material}\n"
                          f"X, Y, Z slices    {row.nx} × {row.ny} × {row.nz}\n"
                          f"{row.occupied_mm3:.6g} mm³ occupied   ·   {row.mapped_w:.5g} W\n{row.note}".rstrip())
        self.selected.emit(row.name)

    def show_report(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Mesh quality")
        text = W.QPlainTextEdit()
        text.setReadOnly(True)
        text.setStyleSheet("font-family: Consolas")
        text.setLineWrapMode(W.QPlainTextEdit.LineWrapMode.NoWrap)
        text.setPlainText(self.report.summary())
        W.QVBoxLayout(dialog).addWidget(text)
        dialog.resize(860, 525)
        dialog.exec()


class ContactDialog(W.QDialog):
    """Filter and compare pairs on the last solved Cartesian field."""
    def __init__(self, parent, project, case):
        super().__init__(parent)
        self.setWindowTitle("Thermal contacts")
        self.resize(1000, 530)
        self.rows = interfaces.contacts(project)
        self.pair = None
        layout = W.QVBoxLayout(self)
        title = _label()
        title.setText(f"Last solved case    ·    {case['label']}    ·    {case['status']}    ·    "
                      f"{len(self.rows)} solid contacts\n"
                      "Positive heat flows from A to B. Values include direct conduction only.")
        layout.addWidget(title)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Filter by part name")
        layout.addWidget(self.search)
        self.table = _table(["Part A", "Part B", "Axis", "Area mm²", "Heat W", "Flux W/cm²", "ΔT K", "Contact ΔT K"])
        self.table.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            for j, value in enumerate((row.a, row.b, row.axis, row.area_mm2, row.heat_w, row.flux_w_cm2,
                                       row.delta_k, row.contact_drop_k)):
                item = W.QTableWidgetItem(value) if isinstance(value, str) else Number(value)
                item.setData(C.Qt.ItemDataRole.UserRole, i)
                self.table.setItem(i, j, item)
        # Allow room for the sort indicator and the stylesheet padding in Fusion.
        for j, width in enumerate((60, 99, 91, 110, 96, 130), start=2):
            heading = self.table.horizontalHeaderItem(j).text()
            self.table.setColumnWidth(j, max(width, self.table.fontMetrics().horizontalAdvance(heading) + 36))
        for j in (0, 1):
            self.table.horizontalHeader().setSectionResizeMode(j, W.QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.sortItems(4, C.Qt.SortOrder.DescendingOrder)
        layout.addWidget(self.table)
        self.info = _label()
        layout.addWidget(self.info)
        note = _label()
        note.setText("ΔT averages the difference between adjacent cell centres. Contact ΔT isolates the drop "
                     "from explicit contact resistance. A transient study shows its final step.")
        layout.addWidget(note)
        buttons = W.QHBoxLayout()
        self.locate = W.QPushButton("Show interface in 3D")
        self.locate.clicked.connect(self.show_pair)
        self.export = W.QPushButton("Save visible rows…")
        self.export.clicked.connect(lambda: _export(self, "contacts.csv", lambda path: interfaces.export_csv(self.visible(), path)))
        close = W.QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(self.locate)
        buttons.addWidget(self.export)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.search.textChanged.connect(self.filter_rows)
        self.table.itemSelectionChanged.connect(self.details)
        self.filter_rows("")

    def row(self, i):
        return self.rows[self.table.item(i, 0).data(C.Qt.ItemDataRole.UserRole)]

    def visible(self):
        return [self.row(i) for i in range(len(self.rows)) if not self.table.isRowHidden(i)]

    def filter_rows(self, text):
        text = text.casefold().strip()
        first = None
        for i in range(len(self.rows)):
            row = self.row(i)
            show = text in row.a.casefold() or text in row.b.casefold()
            self.table.setRowHidden(i, not show)
            if show and first is None:
                first = i
        self.table.clearSelection()
        if first is not None:
            self.table.selectRow(first)
        self.export.setEnabled(first is not None)
        self.details()

    def details(self):
        selected = self.table.selectedItems()
        self.locate.setEnabled(bool(selected))
        if selected:
            row = self.row(selected[0].row())
            a, b = (row.a, row.b) if row.heat_w >= 0 else (row.b, row.a)
            self.info.setText(f"{a}  →  {b}     ·     {abs(row.heat_w):.5g} W across {row.area_mm2:.5g} mm²")
        else:
            self.info.setText("No matching solid contacts.")

    def show_pair(self):
        row = self.row(self.table.selectedItems()[0].row())
        self.pair = row
        self.accept()
